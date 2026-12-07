import argparse
from functools import lru_cache
from pathlib import Path
import random
from tempfile import TemporaryDirectory

from ngram_trainer import ENRON_FILES, NgramTrainer, load_segments
from predictor import INTERPOLATION_WEIGHTS, load_predictor
from Spelling_corrector import SpellingPredictor


VALIDATION_FILES = ["enronsent/enronsent05"]
TEST_FILES = [
    "enronsent/enronsent07",
    "enronsent/enronsent08",
    "enronsent/enronsent09",
]
SEED = 42

# Vikterna anges i ordningen trigram, bigram, unigram.
UNIGRAM_WEIGHTS = (0.0, 0.0, 1.0)
VALIDATION_WEIGHTS = [
    INTERPOLATION_WEIGHTS,
    (0.75, 0.20, 0.05),
    (0.60, 0.30, 0.10),
    (0.40, 0.40, 0.20),
    (0.30, 0.50, 0.20),
    (0.20, 0.45, 0.35),
    (0.10, 0.45, 0.45),
    (0.00, 0.65, 0.35),
    UNIGRAM_WEIGHTS,
]

KEYBOARD_ROWS = ["qwertyuiop", "asdfghjkl", "zxcvbnm"]
ERROR_TYPES = ["substitution", "deletion", "insertion", "transposition"]
MANUAL_TYPOS = [
    ("please let me ", "know", "knwo"),
    ("see you ", "tomorrow", "tomorow"),
    ("thank you for ", "coming", "comming"),
    ("we can discuss the ", "project", "prohect"),
    ("please fill out the ", "form", "from"),
    ("please close ", "the", "teh"),
]


def load_unique_segments(filenames, seen):
    """Hoppar över segment som redan har lästs in."""
    segments = []
    for segment in load_segments(filenames):
        key = tuple(segment)
        if key not in seen:
            segments.append(segment)
            seen.add(key)
    return segments


def load_split(include_test=True):
    train = load_segments(ENRON_FILES)
    seen = {tuple(segment) for segment in train}
    validation = load_unique_segments(VALIDATION_FILES, seen)
    test = load_unique_segments(TEST_FILES, seen) if include_test else []
    return train, validation, test


def build_model(train_segments):
    trainer = NgramTrainer()
    trainer.process_segments(train_segments)

    with TemporaryDirectory() as directory:
        model_file = Path(directory) / "ngram_model.txt"
        trainer.save_model(model_file)
        return load_predictor(model_file)


def sample_words(segments, count, seed, typo_words=False):
    """Väljer ord och sparar upp till två föregående token som kontext."""
    rng = random.Random(seed)
    sample = []
    seen_words = 0

    for segment in segments:
        for i, word in enumerate(segment):
            # Inläsaren ger oss ord och skiljetecken.
            if not word[0].isalpha():
                continue
            if typo_words and (len(word) < 5 or not word.isalpha()):
                continue

            context = " ".join(segment[max(0, i - 2):i])
            if context:
                context += " "

            # Fyll först urvalet. Låt sedan varje nytt ord få en chans
            # att ersätta ett ord som redan finns i urvalet.
            seen_words += 1
            if len(sample) < count:
                sample.append((context, word))
            else:
                position = rng.randrange(seen_words)
                if position < count:
                    sample[position] = (context, word)

    if len(sample) < count:
        raise ValueError(f"För få ord. Ville ha {count}, fick {len(sample)}.")
    rng.shuffle(sample)
    return sample


def nearby_key(letter, rng):
    for row in KEYBOARD_ROWS:
        if letter in row:
            position = row.index(letter)
            neighbours = row[max(0, position - 1):position] + row[position + 1:position + 2]
            return rng.choice(neighbours)


def make_typo(word, error_type, rng):
    if error_type == "transposition":
        positions = [i for i in range(len(word) - 1) if word[i] != word[i + 1]]
        if not positions:
            return None
        i = rng.choice(positions)
        return word[:i] + word[i + 1] + word[i] + word[i + 2:]

    if error_type == "insertion":
        i = rng.randrange(len(word) + 1)
        neighbour = word[max(0, i - 1)]
        return word[:i] + nearby_key(neighbour, rng) + word[i:]

    i = rng.randrange(len(word))
    replacement = ""
    if error_type == "substitution":
        replacement = nearby_key(word[i], rng)
    return word[:i] + replacement + word[i + 1:]


def spelling_cases(segments, count, seed):
    if count % len(ERROR_TYPES) != 0:
        raise ValueError("Antalet stavfel måste vara delbart med antalet feltyper.")

    candidates = sample_words(segments, count * 2, seed, typo_words=True)
    rng = random.Random(seed)
    cases = {error_type: [] for error_type in ERROR_TYPES}
    generated = 0

    for context, word in candidates:
        error_type = ERROR_TYPES[generated % len(ERROR_TYPES)]
        typo = make_typo(word, error_type, rng)
        if typo is None:
            continue
        cases[error_type].append((context, word, typo))
        generated += 1
        if generated == count:
            return cases

    raise ValueError("För få ord för att skapa stavfelstestet.")


def make_methods(model):
    spelling_model = SpellingPredictor(model)

    @lru_cache(maxsize=2048)
    def unigram_for_prefix(prefix):
        return model.predict_next_words(prefix, weights=UNIGRAM_WEIGHTS)

    def unigram_predict(prompt):
        prefix, _, _ = model.extract_context(prompt)
        return unigram_for_prefix(prefix)

    # Återanvänd grundförslag när samma text testas med stavningsrättning.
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


def evaluate_typing(predict, apply_suggestion, cases):
    """Mäter nästa ord, prefixträffar och sparade inmatningar."""
    # Längd 0 mäter nästa ord. Längd 1–3 mäter prefixkomplettering.
    hits = {length: {"top1": 0, "top5": 0, "count": 0} for length in range(4)}
    total_inputs = 0
    used_inputs = 0
    wrong_corrections = 0

    for i, (context, word) in enumerate(cases, start=1):
        inputs_needed = len(word) + 1  # Hela ordet och mellanslaget.
        wrong_correction = False
        completed_text = context + word + " "

        for length in range(len(word) + 1):
            prompt = context + word[:length]
            predictions = predict(prompt)
            words = [item["word"] for item in predictions]

            if length in hits and length < len(word):
                if word in words[:1]:
                    hits[length]["top1"] += 1
                if word in words[:5]:
                    hits[length]["top5"] += 1
                hits[length]["count"] += 1

            for item in predictions:
                if "edit_distance" in item and item["word"] != word:
                    wrong_correction = True

            if (
                word in words[:5]
                and length + 1 < inputs_needed
                and apply_suggestion(prompt, word) == completed_text
            ):
                inputs_needed = length + 1  # Skriv prefixet och klicka en gång.

        total_inputs += len(word) + 1
        used_inputs += inputs_needed
        if wrong_correction:
            wrong_corrections += 1

        if i % 200 == 0:
            print(f"  Klart med {i}/{len(cases)} ord", flush=True)

    return hits, total_inputs - used_inputs, total_inputs, wrong_corrections


def evaluate_typos(predict, cases):
    top1 = 0
    top5 = 0
    corrections = 0

    for context, correct_word, typo in cases:
        predictions = predict(context + typo)
        words = [item["word"] for item in predictions]
        if correct_word in words[:1]:
            top1 += 1
        if correct_word in words[:5]:
            top5 += 1
        if any("edit_distance" in item for item in predictions):
            corrections += 1

    return top1, top5, len(cases), corrections


def percent(hits, count):
    if count == 0:
        return 0.0
    return 100 * hits / count


def format_hits(top1, top5, count):
    return f"{percent(top1, count):.1f}% / {percent(top5, count):.1f}% (n={count})"


def report(name, segments, clean_count, typo_count, seed, model, methods):
    clean_cases = sample_words(segments, clean_count, seed)
    typo_cases = spelling_cases(segments, typo_count, seed + 1)

    print(f"\n=== {name} ===")
    outside_vocabulary = sum(word not in model.index for _, word in clean_cases)
    print(f"Ord utanför vokabulären i vanlig text: {outside_vocabulary}/{clean_count}")

    for method, predict in methods.items():
        print(f"\n{method}", flush=True)
        hits, saved, total, wrong = evaluate_typing(
            predict, model.apply_suggestion, clean_cases
        )
        for length, values in hits.items():
            label = "Nästa ord" if length == 0 else f"Prefix {length}"
            print(f"  {label} Top-1/Top-5: "
                  f"{format_hits(values['top1'], values['top5'], values['count'])}")
        print(f"  Sparade inmatningar: {saved}/{total} ({percent(saved, total):.1f}%)")
        print(f"  Ord med felaktiga rättningsförslag: {wrong}/{clean_count}")

        print(f"  Testar {typo_count} stavfel", flush=True)
        top1_total = top5_total = corrections_total = 0
        for error_type, cases in typo_cases.items():
            top1, top5, count, corrections = evaluate_typos(predict, cases)
            print(f"    {error_type:<14} {format_hits(top1, top5, count)}")
            top1_total += top1
            top5_total += top5
            corrections_total += corrections
        print(f"  Alla stavfel Top-1/Top-5: "
              f"{format_hits(top1_total, top5_total, typo_count)}")
        print(f"  Rättningsförslag på {corrections_total}/{typo_count} stavfel")


def compare_weights(model, validation):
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--compare-weights", action="store_true")
    args = parser.parse_args()

    train, validation, test = load_split(include_test=not args.compare_weights)
    model = build_model(train)

    if args.compare_weights:
        compare_weights(model, validation)
        return

    methods = make_methods(model)
    report("Validering", validation, 200, 160, SEED, model, methods)
    report("Test", test, 1000, 600, SEED + 10, model, methods)

    print("\n=== Handgjorda stavexempel ===")
    for method, predict in methods.items():
        top1, top5, count, _ = evaluate_typos(predict, MANUAL_TYPOS)
        print(f"{method:<20} {format_hits(top1, top5, count)}")

    for context, correct_word, typo in MANUAL_TYPOS:
        suggestions = methods["N-gram + rättning"](context + typo)
        words = [item["word"] for item in suggestions]
        print(f"{context + typo!r} → {correct_word!r}: {words}")


if __name__ == "__main__":
    main()
