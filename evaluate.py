"""Utvärderar samma ordförslag som visas i GUI:t."""

import argparse
from functools import lru_cache
from pathlib import Path
import random
import re
from tempfile import TemporaryDirectory

from ImportData import ENRON_FILES, TextDataLoader
from ngram_trainer import TrigramTrainer
from predictor import INTERPOLATION_WEIGHTS, load_predictor
from Spelling_corrector import SpellingPredictor


VALIDATION_FILES = ["enronsent/enronsent05"]
TEST_FILES = [f"enronsent/enronsent{i:02d}" for i in (7, 8, 9)]
PREFIX_LENGTHS = (1, 2, 3)
SEED = 42
UNIGRAM_WEIGHTS = (0.0, 0.0, 1.0)
VALIDATION_WEIGHTS = (
    INTERPOLATION_WEIGHTS,
    (0.75, 0.20, 0.05),
    (0.60, 0.30, 0.10),
    (0.40, 0.40, 0.20),
    (0.30, 0.50, 0.20),
    (0.20, 0.45, 0.35),
    (0.10, 0.45, 0.45),
    (0.00, 0.65, 0.35),
    UNIGRAM_WEIGHTS,
)
KEYBOARD_ROWS = ("qwertyuiop", "asdfghjkl", "zxcvbnm")
ERROR_TYPES = ("substitution", "deletion", "insertion", "transposition")
WORD_PATTERN = re.compile(r"[a-zA-Z]+(?:['-][a-zA-Z]+)*")

# Handgjorda exempel för en separat kontroll.
MANUAL_TYPOS = (
    ("please let me ", "know", "knwo"),
    ("see you ", "tomorrow", "tomorow"),
    ("thank you for ", "coming", "comming"),
    ("we can discuss the ", "project", "prohect"),
    ("please fill out the ", "form", "from"),
    ("please close ", "the", "teh"),
)


def is_word(token):
    """Kontrollerar om en token är ett ord."""
    return bool(WORD_PATTERN.fullmatch(token))


def make_prompt(history):
    """Skapar den tidigare kontext som skickas till prediktorn."""
    return " ".join(history) + " " if history else ""


def load_split(include_test=True):
    loader = TextDataLoader()
    train = loader.process_segments(ENRON_FILES)
    seen = {tuple(segment) for segment in train}

    def held_out(files):
        unique = []
        discarded = 0
        for segment in loader.process_segments(files):
            key = tuple(segment)
            if key in seen:
                discarded += 1
                continue
            seen.add(key)
            unique.append(segment)
        return unique, discarded

    validation, validation_discarded = held_out(VALIDATION_FILES)
    test = []
    splits = [("Träning", train, 0), ("Validering", validation, validation_discarded)]
    if include_test:
        test, test_discarded = held_out(TEST_FILES)
        splits.append(("Test", test, test_discarded))

    print("Segment och tokens efter uppdelning:")
    for name, split, discarded in splits:
        print(
            f"  {name:<11} {len(split):>6} segment, "
            f"{sum(map(len, split)):>8} tokens, {discarded} dubbletter borttagna"
        )
    return train, validation, test


def build_model(train):
    trainer = TrigramTrainer()
    trainer.process_segments(train)
    with TemporaryDirectory() as directory:
        path = Path(directory) / "ngram_model.txt"
        trainer.save_model(path)
        return load_predictor(path)


def sample_words(segments, count, seed, *, typo_words=False):
    """Slumpar ordpositioner med upp till två föregående tokens som kontext."""
    rng = random.Random(seed)
    sample = []
    eligible = 0
    for segment in segments:
        for i, target in enumerate(segment):
            if not is_word(target):
                continue
            if typo_words and (len(target) < 5 or not target.isalpha()):
                continue
            eligible += 1
            slot = eligible - 1 if eligible <= count else rng.randrange(eligible)
            if slot >= count:
                continue
            prompt = make_prompt(segment[max(0, i - 2):i])
            case = (prompt, target)
            if len(sample) < count:
                sample.append(case)
            else:
                sample[slot] = case
    if len(sample) != count:
        raise ValueError(f"Förväntade {count} testfall, hittade {len(sample)}.")
    rng.shuffle(sample)
    return sample


def nearby_key(letter, rng):
    row = next(row for row in KEYBOARD_ROWS if letter in row)
    index = row.index(letter)
    neighbours = row[max(0, index - 1):index] + row[index + 1:index + 2]
    return rng.choice(neighbours)


def make_typo(word, kind, rng):
    """Inför ett stavfel på en slumpad position."""
    if kind == "transposition":
        positions = [i for i in range(len(word) - 1) if word[i] != word[i + 1]]
        if not positions:
            return None
        i = rng.choice(positions)
        return word[:i] + word[i + 1] + word[i] + word[i + 2:]

    if kind == "insertion":
        i = rng.randrange(len(word) + 1)
        neighbour = word[max(0, i - 1)]
        return word[:i] + nearby_key(neighbour, rng) + word[i:]

    i = rng.randrange(len(word))
    replacement = nearby_key(word[i], rng) if kind == "substitution" else ""
    return word[:i] + replacement + word[i + 1:]


def spelling_cases(segments, count, seed):
    if count % len(ERROR_TYPES):
        raise ValueError("Antalet stavfel måste vara delbart med antalet feltyper.")
    sample = sample_words(segments, count * 2, seed, typo_words=True)
    rng = random.Random(seed)
    cases = {kind: [] for kind in ERROR_TYPES}
    generated = 0
    for prompt, word in sample:
        kind = ERROR_TYPES[generated % len(ERROR_TYPES)]
        typo = make_typo(word, kind, rng)
        if typo is None:
            continue
        cases[kind].append((prompt, word, typo))
        generated += 1
        if generated == count:
            return cases
    raise ValueError("För få ord för ett balanserat stavningstest.")


def percent(numerator, denominator):
    return 100 * numerator / denominator if denominator else 0.0


def format_hits(top1_hits, top5_hits, evaluated):
    return (
        f"{percent(top1_hits, evaluated):>5.1f}%/"
        f"{percent(top5_hits, evaluated):>5.1f}% (n={evaluated})"
    )


def evaluate_next_word(cases, predictions_by_case):
    """Mäter Top-1 och Top-5 innan någon bokstav i målorden har skrivits."""
    top1_hits = 0
    top5_hits = 0
    evaluated = 0

    for (_, target), predictions in zip(cases, predictions_by_case):
        predicted_words = [item["word"] for item in predictions]
        if target in predicted_words[:1]:
            top1_hits += 1
        if target in predicted_words[:5]:
            top5_hits += 1
        evaluated += 1

    return top1_hits, top5_hits, evaluated


def evaluate_prefix_autofill(predict, apply_suggestion, cases, next_word_predictions):
    """Mäter prefixträffar, sparade inmatningar och felaktiga rättningsförslag."""
    hits = {
        length: {"top1": 0, "top5": 0, "evaluated": 0}
        for length in PREFIX_LENGTHS
    }
    total_inputs = 0
    typed_inputs = 0
    wrong_corrections = 0

    for index, ((context, target), initial_predictions) in enumerate(
        zip(cases, next_word_predictions), start=1
    ):
        completed_text = context + target + " "
        inputs_needed = len(target) + 1
        wrong_correction = False
        for prefix_length in range(len(target) + 1):
            prefix = target[:prefix_length]
            prompt = context + prefix
            predictions = initial_predictions if prefix_length == 0 else predict(prompt)
            predicted_words = [item["word"] for item in predictions]

            if prefix_length in hits and prefix_length < len(target):
                if target in predicted_words[:1]:
                    hits[prefix_length]["top1"] += 1
                if target in predicted_words[:5]:
                    hits[prefix_length]["top5"] += 1
                hits[prefix_length]["evaluated"] += 1

            if any(
                "edit_distance" in item and item["word"] != target
                for item in predictions
            ):
                wrong_correction = True

            # Ett klick infogar ordet och mellanslaget. Spara första möjliga klick.
            if (
                prefix_length + 1 < inputs_needed
                and target in predicted_words[:5]
                and apply_suggestion(prompt, target) == completed_text
            ):
                inputs_needed = prefix_length + 1

        total_inputs += len(target) + 1
        typed_inputs += inputs_needed
        if wrong_correction:
            wrong_corrections += 1
        if index % 200 == 0 and index < len(cases):
            print(f"  Prefix klara för {index}/{len(cases)} ord", flush=True)

    return hits, total_inputs - typed_inputs, total_inputs, wrong_corrections


def evaluate_typos(predict, cases):
    """Mäter träffar när hela den felstavade formen har skrivits."""
    top1_hits = 0
    top5_hits = 0
    evaluated = 0
    corrections = 0

    for context, target, typo in cases:
        predictions = predict(context + typo)
        predicted_words = [item["word"] for item in predictions]
        if target in predicted_words[:1]:
            top1_hits += 1
        if target in predicted_words[:5]:
            top5_hits += 1
        if any("edit_distance" in item for item in predictions):
            corrections += 1
        evaluated += 1

    return top1_hits, top5_hits, evaluated, corrections


def make_methods(model):
    spelling_model = SpellingPredictor(model)

    @lru_cache(maxsize=2048)
    def unigram_for_prefix(prefix):
        return model.predict_next_words(prefix, weights=UNIGRAM_WEIGHTS)

    def unigram_predict(prompt):
        prefix, _, _ = model.extract_context(prompt)
        return unigram_for_prefix(prefix)

    # Båda n-gramvarianterna får samma inmatningar i evalueringen.
    @lru_cache(maxsize=16384)
    def ngram_predict(prompt):
        return model.predict_next_words(prompt)

    def spelling_predict(prompt):
        return spelling_model.complete_predictions(prompt, ngram_predict(prompt))

    return {
        "Unigram": unigram_predict,
        "N-gram": ngram_predict,
        "N-gram + rättning": spelling_predict,
    }


def report(name, segments, clean_count, typo_count, seed, model, methods):
    clean = sample_words(segments, clean_count, seed)
    typos = spelling_cases(segments, typo_count, seed + 1)
    all_typos = [case for cases in typos.values() for case in cases]
    clean_oov = sum(word not in model.index for _, word in clean)
    typo_oov = sum(word not in model.index for _, word, _ in all_typos)
    known_typos = sum(typo in model.index for _, _, typo in all_typos)
    print(f"\n=== {name} ===")
    print(f"Ord utanför vokabulären: {clean_oov}/{clean_count} i vanlig text, "
          f"{typo_oov}/{typo_count} bland stavfelsfacit.")
    print(f"Stavfelsformer i modellens vokabulär: {known_typos}/{typo_count}.")
    for method, predict in methods.items():
        print(f"\n{method}", flush=True)
        next_word_predictions = []
        print(f"  Räknar nästa-ord-förslag för {clean_count} ord", flush=True)
        for index, (context, _) in enumerate(clean, start=1):
            next_word_predictions.append(predict(context))
            if index % 200 == 0 and index < clean_count:
                print(f"  Nästa-ord-förslag klara för {index}/{clean_count} ord", flush=True)
        next_word_hits = evaluate_next_word(clean, next_word_predictions)
        print(f"  Räknar prefixförslag för {clean_count} ord", flush=True)
        prefix_results, saved_inputs, total_inputs, wrong_corrections = evaluate_prefix_autofill(
            predict, model.apply_suggestion, clean, next_word_predictions
        )

        print(f"  Nästa ord Top-1/Top-5: {format_hits(*next_word_hits)}")
        for length, hits in prefix_results.items():
            score = format_hits(hits["top1"], hits["top5"], hits["evaluated"])
            print(f"  Prefix {length} Top-1/Top-5: {score}")
        print(f"  Sparade inmatningar: {saved_inputs}/{total_inputs} "
              f"({percent(saved_inputs, total_inputs):.1f}%)")
        print(f"  Felaktiga rättningsförslag vid vanlig inskrivning: "
              f"{wrong_corrections}/{clean_count} ord")

        typo_results = {}
        total_top1 = 0
        total_top5 = 0
        total_evaluated = 0
        total_corrections = 0
        print(f"  Testar {typo_count} stavfel", flush=True)
        for kind, cases in typos.items():
            top1, top5, evaluated, corrections = evaluate_typos(predict, cases)
            typo_results[kind] = format_hits(top1, top5, evaluated)
            total_top1 += top1
            total_top5 += top5
            total_evaluated += evaluated
            total_corrections += corrections

        score = format_hits(total_top1, total_top5, total_evaluated)
        print(f"  Alla stavfel Top-1/Top-5: {score}, "
              f"rättningsförslag på {total_corrections}/{total_evaluated}")
        for kind, score in typo_results.items():
            print(f"    {kind:<14} {score}")


def compare_weights():
    """Jämför vikter på samma ord från valideringsfilen."""
    train, validation, _ = load_split(include_test=False)
    model = build_model(train)
    cases = sample_words(validation, 1000, SEED)
    prefix_cases = [(context + word[0], word) for context, word in cases if len(word) > 1]

    print("\nVikter i ordningen trigram, bigram, unigram")
    print(f"{'Vikter':<22} {'Nästa ord Top-5':>19} {'Prefix 1 Top-5':>19}", flush=True)
    for weights in VALIDATION_WEIGHTS:
        results = []
        for inputs in (cases, prefix_cases):
            predictions = {}
            hits = 0
            for prompt, word in inputs:
                if prompt not in predictions:
                    suggestions = model.predict_next_words(prompt, weights=weights)
                    predictions[prompt] = [item["word"] for item in suggestions]
                if word in predictions[prompt]:
                    hits += 1
            results.append(f"{percent(hits, len(inputs)):.1f}% ({hits}/{len(inputs)})")

        weights_text = " / ".join(f"{weight:.2f}" for weight in weights)
        print(f"{weights_text:<22} {results[0]:>19} {results[1]:>19}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--compare-weights",
        action="store_true",
        help="Jämför interpolationsvikter på valideringsdatan.",
    )
    if parser.parse_args().compare_weights:
        compare_weights()
        return

    train, validation, test = load_split()
    model = build_model(train)
    methods = make_methods(model)
    report("Validering", validation, 200, 160, SEED, model, methods)
    report("Test", test, 1000, 600, SEED + 10, model, methods)
    print("\n=== Handgjorda stavexempel ===")
    for method, predict in methods.items():
        top1, top5, evaluated, corrections = evaluate_typos(predict, MANUAL_TYPOS)
        score = format_hits(top1, top5, evaluated)
        print(f"{method:<20} {score}, rättningsförslag på {corrections}/{evaluated}")
    for context, target, typo in MANUAL_TYPOS:
        suggestions = methods["N-gram + rättning"](context + typo)
        print(f"  {context + typo!r} → {target!r}: {[item['word'] for item in suggestions]}")


if __name__ == "__main__":
    main()
