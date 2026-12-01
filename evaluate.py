import math
import random
import re

from ImportData import TextDataLoader
from ngram_trainer import TrigramTrainer
from predictor import WordPredictor


def split_segments(input_path="enronsent/enronsent00", train_ratio=0.8, val_ratio=0.1, seed=42):
    """
    Loads Enron segments and splits them reproducibly into train, validation,
    and test sets without leaking test segments into training or tuning.
    """
    loader = TextDataLoader()
    segments = loader.process_segments(input_path)

    shuffled = list(segments)
    rng = random.Random(seed)
    rng.shuffle(shuffled)

    n = len(shuffled)
    train_end = int(n * train_ratio)
    val_end = train_end + int(n * val_ratio)

    train_segments = shuffled[:train_end]
    val_segments = shuffled[train_end:val_end]
    test_segments = shuffled[val_end:]
    return train_segments, val_segments, test_segments


def compute_entropy_and_perplexity(
    model, segments, method="interpolation", order="trigram", laplace_k=1.0
):
    """
    Computes cross-entropy (bits/token) and perplexity (2**entropy) on held-out
    segments, resetting context at every segment boundary.
    """
    total_log2_prob = 0.0
    total_tokens = 0

    for segment in segments:
        prev_prev = ""
        prev = ""
        for token in segment:
            p = model.token_probability(
                prev_prev,
                prev,
                token,
                method=method,
                order=order,
                laplace_k=laplace_k,
            )
            p = max(p, 1e-12)
            total_log2_prob += math.log2(p)
            total_tokens += 1

            prev_prev = prev
            prev = token

    entropy = -total_log2_prob / total_tokens
    perplexity = 2 ** entropy
    return entropy, perplexity


def compute_next_word_accuracy(
    model,
    segments,
    method="interpolation",
    order="trigram",
    laplace_k=1.0,
    max_samples=1500,
):
    """
    Evaluates Top-1, Top-3, and Top-5 next-word prediction accuracy on word
    tokens in held-out segments.
    """
    top1_hits = 0
    top3_hits = 0
    top5_hits = 0
    evaluated = 0

    for segment in segments:
        history = []
        for token in segment:
            is_word = bool(re.fullmatch(r"[\w'-]+", token))
            if is_word and len(history) >= 1:
                prompt = " ".join(history) + " "
                _, preds = model.predict_next_words(
                    prompt,
                    top_k=5,
                    method=method,
                    order=order,
                    laplace_k=laplace_k,
                    words_only=True,
                )
                pred_words = [item["word"] for item in preds]
                if token in pred_words[:1]:
                    top1_hits += 1
                if token in pred_words[:3]:
                    top3_hits += 1
                if token in pred_words[:5]:
                    top5_hits += 1

                evaluated += 1
                if evaluated >= max_samples:
                    return (
                        top1_hits / evaluated,
                        top3_hits / evaluated,
                        top5_hits / evaluated,
                        evaluated,
                    )
            history.append(token)

    if evaluated == 0:
        return 0.0, 0.0, 0.0, 0

    return (
        top1_hits / evaluated,
        top3_hits / evaluated,
        top5_hits / evaluated,
        evaluated,
    )


def compute_prefix_autofill_metrics(
    model,
    segments,
    method="interpolation",
    order="trigram",
    laplace_k=1.0,
    max_samples=500,
):
    """
    Evaluates prefix-autofill Top-1/Top-5 accuracy after 1, 2, and 3 typed
    characters, as well as percentage of keystrokes saved when accepting Top-1.
    """
    hits = {1: [0, 0], 2: [0, 0], 3: [0, 0]}  # prefix_len -> [top1, top5]
    total_chars = 0
    typed_chars = 0
    evaluated = 0

    for segment in segments:
        history = []
        for token in segment:
            is_word = bool(re.fullmatch(r"[\w'-]+", token))
            if is_word and len(token) >= 4 and len(history) >= 1:
                prefix_base = " ".join(history) + " "

                for plen in (1, 2, 3):
                    _, preds = model.predict_next_words(
                        prefix_base + token[:plen],
                        top_k=5,
                        method=method,
                        order=order,
                        laplace_k=laplace_k,
                        words_only=True,
                    )
                    pred_words = [item["word"] for item in preds]
                    if token in pred_words[:1]:
                        hits[plen][0] += 1
                    if token in pred_words[:5]:
                        hits[plen][1] += 1

                # Keystroke savings: smallest prefix (1..len) where token is Top-1
                chars_needed = len(token)
                for plen in range(1, len(token)):
                    _, preds = model.predict_next_words(
                        prefix_base + token[:plen],
                        top_k=1,
                        method=method,
                        order=order,
                        laplace_k=laplace_k,
                        words_only=True,
                    )
                    if preds and preds[0]["word"] == token:
                        chars_needed = plen
                        break

                total_chars += len(token)
                typed_chars += chars_needed
                evaluated += 1
                if evaluated >= max_samples:
                    break

            history.append(token)
        if evaluated >= max_samples:
            break

    keystroke_savings = (
        (total_chars - typed_chars) / total_chars if total_chars > 0 else 0.0
    )
    summary = {
        plen: (hits[plen][0] / evaluated, hits[plen][1] / evaluated)
        for plen in (1, 2, 3)
    }
    return summary, keystroke_savings, evaluated


def tune_on_validation(model, val_segments):
    """
    Finds the best interpolation weights and Laplace smoothing parameter k
    using ONLY the validation set.
    """
    lambda_grid = [
        (0.70, 0.20, 0.10),
        (0.65, 0.25, 0.10),
        (0.55, 0.35, 0.10),
        (0.50, 0.35, 0.15),
        (0.40, 0.40, 0.20),
        (0.30, 0.45, 0.25),
        (0.20, 0.50, 0.30),
    ]

    best_lambdas = None
    best_interp_ppl = float("inf")

    print("=== Validation Tuning: Linear Interpolation Weights ===")
    for l3, l2, l1 in lambda_grid:
        model.lambda_trigram = l3
        model.lambda_bigram = l2
        model.lambda_unigram = l1
        entropy, ppl = compute_entropy_and_perplexity(
            model, val_segments, method="interpolation"
        )
        print(f"lambdas=({l3:.2f}, {l2:.2f}, {l1:.2f}) -> Entropy={entropy:.3f}, Perplexity={ppl:.2f}")
        if ppl < best_interp_ppl:
            best_interp_ppl = ppl
            best_lambdas = (l3, l2, l1)

    k_grid = [1.0, 0.1, 0.01, 0.001]
    best_k = None
    best_lap_ppl = float("inf")

    print("\n=== Validation Tuning: Laplace / Add-k Smoothing (Trigram) ===")
    for k in k_grid:
        entropy, ppl = compute_entropy_and_perplexity(
            model, val_segments, method="laplace", order="trigram", laplace_k=k
        )
        print(f"k={k:<6} -> Entropy={entropy:.3f}, Perplexity={ppl:.2f}")
        if ppl < best_lap_ppl:
            best_lap_ppl = ppl
            best_k = k

    return best_lambdas, best_k


def run_evaluation(input_path="enronsent/enronsent00"):
    train_segments, val_segments, test_segments = split_segments(input_path)
    print(
        f"Dataset split ({input_path}): "
        f"train={len(train_segments)} segments ({sum(len(s) for s in train_segments)} tokens), "
        f"val={len(val_segments)} segments ({sum(len(s) for s in val_segments)} tokens), "
        f"test={len(test_segments)} segments ({sum(len(s) for s in test_segments)} tokens)\n"
    )

    trainer = TrigramTrainer()
    trainer.process_segments(train_segments)

    model = WordPredictor()
    model.load_from_trainer(trainer)

    best_lambdas, best_k = tune_on_validation(model, val_segments)
    print(f"\nSelected best validation lambdas: {best_lambdas}")
    print(f"Selected best validation Laplace k: {best_k}\n")

    configs = [
        ("Unigram Baseline", "interpolation", "unigram", (0.0, 0.0, 1.0), 1.0),
        ("Bigram + Unigram", "interpolation", "bigram", (0.0, 0.85, 0.15), 1.0),
        ("Trigram Interp (Best)", "interpolation", "trigram", best_lambdas, 1.0),
        ("Laplace Trigram (k=1)", "laplace", "trigram", best_lambdas, 1.0),
        (f"Add-k Trigram (k={best_k})", "laplace", "trigram", best_lambdas, best_k),
    ]

    print("=== Final Test Set Comparison ===")
    print(
        f"{'Model':<25} {'Entropy':>8} {'Perplexity':>11} "
        f"{'Top-1':>8} {'Top-3':>8} {'Top-5':>8}"
    )
    print("-" * 74)

    for name, method, order, (l3, l2, l1), k in configs:
        model.lambda_trigram = l3
        model.lambda_bigram = l2
        model.lambda_unigram = l1

        entropy, ppl = compute_entropy_and_perplexity(
            model, test_segments, method=method, order=order, laplace_k=k
        )
        t1, t3, t5, _ = compute_next_word_accuracy(
            model, test_segments, method=method, order=order, laplace_k=k
        )
        print(
            f"{name:<25} {entropy:>8.3f} {ppl:>11.2f} "
            f"{t1*100:>7.1f}% {t3*100:>7.1f}% {t5*100:>7.1f}%"
        )

    print("\n=== Prefix-Autofill Evaluation on Test Set (words >= 4 chars) ===")
    print(
        f"{'Model':<25} {'1ch T1/T5':>14} {'2ch T1/T5':>14} "
        f"{'3ch T1/T5':>14} {'Saved':>8}"
    )
    print("-" * 80)

    for name, method, order, (l3, l2, l1), k in configs[1:]:
        model.lambda_trigram = l3
        model.lambda_bigram = l2
        model.lambda_unigram = l1

        summary, savings, _ = compute_prefix_autofill_metrics(
            model, test_segments, method=method, order=order, laplace_k=k
        )
        c1 = f"{summary[1][0]*100:4.1f}%/{summary[1][1]*100:4.1f}%"
        c2 = f"{summary[2][0]*100:4.1f}%/{summary[2][1]*100:4.1f}%"
        c3 = f"{summary[3][0]*100:4.1f}%/{summary[3][1]*100:4.1f}%"
        print(f"{name:<25} {c1:>14} {c2:>14} {c3:>14} {savings*100:>7.1f}%")


if __name__ == "__main__":
    run_evaluation()
