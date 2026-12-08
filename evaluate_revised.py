import re

from ngram_trainer import load_segments
from predictor import load_predictor


TYPO_FILE = "enronsent06_10000_typos.txt"
CLEAN_FILE = "enronsent06_10000_clean.txt"

MAX_NEXT_WORD_SAMPLES = 300
MAX_PREFIX_SAMPLES = 50

WORD_PATTERN = re.compile(r"[a-zA-Z]+(?:['-][a-zA-Z]+)*")


def is_word(token):
    """True om token är ett ord och inte skiljetecken."""
    return bool(WORD_PATTERN.fullmatch(token))


def make_prompt(history):
    """Skapar texten som prediktorn får som kontext."""
    return " ".join(history) + " "


def evaluate_next_word(model, typo_segments, clean_segments):
    """Mäter Top-1 och Top-5 på felstavade positioner."""
    top1_hits = 0
    top5_hits = 0
    evaluated = 0

    for typo_segment, clean_segment in zip(typo_segments, clean_segments):
        history = []

        for typo_token, clean_token in zip(typo_segment, clean_segment):
            if (
                typo_token != clean_token
                and is_word(typo_token)
                and is_word(clean_token)
                and history
            ):
                predictions = model.predict_next_words(
                    make_prompt(history),
                    top_k=5,
                )

                predicted_words = [
                    item["word"] for item in predictions
                ]

                if clean_token in predicted_words[:1]:
                    top1_hits += 1

                if clean_token in predicted_words[:5]:
                    top5_hits += 1

                evaluated += 1

                if evaluated >= MAX_NEXT_WORD_SAMPLES:
                    break

            # Baseline får den felstavade texten som kontext.
            history.append(typo_token)

        if evaluated >= MAX_NEXT_WORD_SAMPLES:
            break

    if evaluated == 0:
        return 0.0, 0.0, 0

    return (
        top1_hits / evaluated,
        top5_hits / evaluated,
        evaluated,
    )


def evaluate_prefix_autofill(model, typo_segments, clean_segments):
    """Mäter prefix-autofill, teckenbesparing och diagnostik."""

    prefix_lengths = (1, 2, 3, 4, 5)

    hits = {
        length: {"top1": 0, "top5": 0}
        for length in prefix_lengths
    }

    # Diagnostik för att undersöka varför baseline får missar.
    prefix_diagnostics = {
        length: {
            "gold_matches_prefix": 0,
            "gold_in_top5": 0,
            "empty": 0,
        }
        for length in prefix_lengths
    }

    total_characters = 0
    typed_characters = 0
    evaluated = 0

    for typo_segment, clean_segment in zip(typo_segments, clean_segments):
        history = []

        for typo_token, clean_token in zip(typo_segment, clean_segment):
            is_changed_word = (
                typo_token != clean_token
                and is_word(typo_token)
                and is_word(clean_token)
                and len(typo_token) > 5
                and len(clean_token) > 5
            )

            if is_changed_word and history:
                prompt_base = make_prompt(history)

                # Spara Top-1-resultatet för varje prefix.
                top1_predictions = {}

                for prefix_length in prefix_lengths:
                    prefix = typo_token[:prefix_length]
                    prompt = prompt_base + prefix

                    predictions = model.predict_next_words(
                        prompt,
                        top_k=5,
                    )

                    predicted_words = [
                        item["word"] for item in predictions
                    ]

                    # Vanlig Top-1- och Top-5-utvärdering.
                    if clean_token in predicted_words[:1]:
                        hits[prefix_length]["top1"] += 1

                    if clean_token in predicted_words[:5]:
                        hits[prefix_length]["top5"] += 1

                    # Diagnostik 1:
                    # Börjar det rättstavade ordet med det felstavade prefixet?
                    if clean_token.startswith(prefix):
                        prefix_diagnostics[prefix_length][
                            "gold_matches_prefix"
                        ] += 1

                    # Diagnostik 2:
                    # Finns det rättstavade ordet bland modellens Top-5?
                    if clean_token in predicted_words[:5]:
                        prefix_diagnostics[prefix_length][
                            "gold_in_top5"
                        ] += 1

                    # Diagnostik 3:
                    # Gav modellen inga förslag alls?
                    if not predicted_words:
                        prefix_diagnostics[prefix_length]["empty"] += 1

                    top1_predictions[prefix_length] = (
                        predicted_words[0] if predicted_words else None
                    )

                # Teckenbesparing:
                # sök bland prefixlängderna 1–5.
                # Om ingen Top-1-träff finns räknas hela ordet.
                characters_needed = len(clean_token)

                for prefix_length in prefix_lengths:
                    if top1_predictions[prefix_length] == clean_token:
                        characters_needed = prefix_length
                        break

                total_characters += len(clean_token)
                typed_characters += characters_needed
                evaluated += 1

                if evaluated >= MAX_PREFIX_SAMPLES:
                    break

            history.append(typo_token)

        if evaluated >= MAX_PREFIX_SAMPLES:
            break

    if evaluated == 0:
        results = {
            length: (0.0, 0.0)
            for length in prefix_lengths
        }
        keystroke_savings = 0.0

    else:
        results = {
            length: (
                hits[length]["top1"] / evaluated,
                hits[length]["top5"] / evaluated,
            )
            for length in prefix_lengths
        }

        keystroke_savings = (
            (total_characters - typed_characters) / total_characters
            if total_characters
            else 0.0
        )

    # Skriv ut diagnostiken.
    print("\nDiagnostik för prefix-autofill:")
    print(f"Antal utvärderade ord: {evaluated}")

    for length in prefix_lengths:
        d = prefix_diagnostics[length]

        print(
            f"{length} bokstav(er): "
            f"facit matchar prefixet: "
            f"{d['gold_matches_prefix']}/{evaluated}, "
            f"facit i Top-5: "
            f"{d['gold_in_top5']}/{evaluated}, "
            f"tom kandidatlista: "
            f"{d['empty']}/{evaluated}"
        )

    return results, keystroke_savings, evaluated


def main():
    typo_segments = load_segments([TYPO_FILE])
    clean_segments = load_segments([CLEAN_FILE])

    if len(typo_segments) != len(clean_segments):
        raise ValueError(
            "Stavfelsfilen och facit har olika antal segment."
        )

    for i, (typo_segment, clean_segment) in enumerate(
        zip(typo_segments, clean_segments)
    ):
        if len(typo_segment) != len(clean_segment):
            raise ValueError(
                f"Segment {i} har olika antal ord i stavfelsfilen "
                "och facit."
            )

    model = load_predictor()

    print("=== Baseline: ordprediktor utan stavningskontroll ===")
    print(f"Indata: {TYPO_FILE}")
    print(f"Facit:  {CLEAN_FILE}")
    print(f"Testsegment: {len(typo_segments)}")

    top1, top5, next_word_count = evaluate_next_word(
        model,
        typo_segments,
        clean_segments,
    )

    print("\nPrediktion av korrekt ord vid stavfel")
    print(f"Utvärderade ord: {next_word_count}")
    print(f"Top-1 accuracy: {top1 * 100:.2f}%")
    print(f"Top-5 accuracy: {top5 * 100:.2f}%")

    prefix_results, savings, prefix_count = evaluate_prefix_autofill(
        model,
        typo_segments,
        clean_segments,
    )

    print("\nPrefix-autofill på felstavade ord")
    print(f"Utvärderade ord: {prefix_count}")
    print(f"{'Prefixlängd':<15}{'Top-1':>10}{'Top-5':>10}")

    for prefix_length in (1, 2, 3, 4, 5):
        top1_prefix, top5_prefix = prefix_results[prefix_length]

        print(
            f"{prefix_length} bokstav(er):"
            f"{top1_prefix * 100:>9.2f}%"
            f"{top5_prefix * 100:>10.2f}%"
        )

    print(
        f"\nUppskattade sparade tecken med Top-1: "
        f"{savings * 100:.2f}%"
    )


if __name__ == "__main__":
    main()
