import re

from ngram_trainer import load_segments
from Spelling_corrector import load_spelling_predictor


# Testinput med avsiktliga stavfel och motsvarande korrekta facit.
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


def load_aligned_segments():
    """
    Läser input- och facitfilerna och kontrollerar att segmenten
    och tokenpositionerna stämmer överens.
    """
    typo_segments = load_segments([TYPO_FILE])
    clean_segments = load_segments([CLEAN_FILE])

    if len(typo_segments) != len(clean_segments):
        raise ValueError(
            "Inputfilen och facitfilen har olika antal segment. "
            "Kontrollera att filerna motsvarar varandra."
        )

    for segment_index, (typo_segment, clean_segment) in enumerate(
        zip(typo_segments, clean_segments)
    ):
        if len(typo_segment) != len(clean_segment):
            raise ValueError(
                f"Segment {segment_index} har olika antal tokens "
                f"i inputfilen och facitfilen."
            )

    return typo_segments, clean_segments


def evaluate_next_word(model, typo_segments, clean_segments):
    """
    Mäter nästa-ord-prediktion direkt efter ett felstavat ord.

    Input:
        Kontext från inputfilen, inklusive stavfelet.

    Facit:
        Nästa ord från den korrekta filen.
    """
    top1_hits = 0
    top5_hits = 0
    evaluated = 0

    for typo_segment, clean_segment in zip(
        typo_segments,
        clean_segments
    ):
        for i in range(1, len(typo_segment)):
            previous_typo = typo_segment[i - 1]
            previous_clean = clean_segment[i - 1]
            correct_target = clean_segment[i]

            # Testa bara ord direkt efter ett ord som skiljer sig
            # mellan inputfilen och facitfilen.
            previous_word_has_typo = (
                previous_typo.lower() != previous_clean.lower()
                and is_word(previous_typo)
                and is_word(previous_clean)
            )

            if not previous_word_has_typo or not is_word(correct_target):
                continue

            # Modellen får den felstavade kontexten.
            history = typo_segment[:i]
            prompt = make_prompt(history)

            predictions = model.predict_next_words(
                prompt,
                top_k=5,
            )

            predicted_words = [
                item["word"].lower()
                for item in predictions
            ]

            target = correct_target.lower()

            if predicted_words[:1] and target in predicted_words[:1]:
                top1_hits += 1

            if target in predicted_words[:5]:
                top5_hits += 1

            evaluated += 1

            if evaluated >= MAX_NEXT_WORD_SAMPLES:
                break

        if evaluated >= MAX_NEXT_WORD_SAMPLES:
            break

    if evaluated == 0:
        return 0.0, 0.0, 0

    return top1_hits / evaluated, top5_hits / evaluated, evaluated


def evaluate_prefix_autofill(model, typo_segments, clean_segments):
    """
    Mäter prefix-autofill för ord som har ett avsiktligt stavfel.

    Modellen får korrekt tidigare kontext och det felstavade prefixet.
    Facit är det korrekta ordet från facitfilen.

    Teckenbesparingen beräknas från samma fem prediktioner som används
    för Top-1 och Top-5, utan extra anrop till modellen.
    """
    prefix_lengths = (1, 2, 3, 4, 5)

    hits = {
        length: {"top1": 0, "top5": 0}
        for length in prefix_lengths
    }

    total_characters = 0
    typed_characters = 0
    evaluated = 0

    for typo_segment, clean_segment in zip(
        typo_segments,
        clean_segments
    ):
        for i, (typo_token, clean_token) in enumerate(
            zip(typo_segment, clean_segment)
        ):
            # Endast ord som faktiskt skiljer sig mellan filerna.
            if typo_token.lower() == clean_token.lower():
                continue

            if not is_word(typo_token) or not is_word(clean_token):
                continue

            # Samma ordposition ska finnas i båda filerna.
            if len(typo_token) != len(clean_token):
                continue

            if len(clean_token) <= 5:
                continue

            # Tidigare kontext hålls korrekt för att isolera testet
            # av stavfelet i det aktuella ordets prefix.
            prompt_base = make_prompt(clean_segment[:i])
            target = clean_token.lower()

            # Om rätt ord inte hittas i Top-1 inom fem bokstäver
            # räknar vi med att hela ordet behöver skrivas.
            characters_needed = len(clean_token)

            for prefix_length in prefix_lengths:
                prompt = prompt_base + typo_token[:prefix_length]

                predictions = model.predict_next_words(
                    prompt,
                    top_k=5,
                )

                predicted_words = [
                    item["word"].lower()
                    for item in predictions
                ]

                if predicted_words and predicted_words[0] == target:
                    hits[prefix_length]["top1"] += 1

                    # Första prefixlängden där Top-1 är rätt.
                    if characters_needed == len(clean_token):
                        characters_needed = prefix_length

                if target in predicted_words[:5]:
                    hits[prefix_length]["top5"] += 1

            total_characters += len(clean_token)
            typed_characters += characters_needed
            evaluated += 1

            if evaluated >= MAX_PREFIX_SAMPLES:
                break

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

    return results, keystroke_savings, evaluated


def main():
    typo_segments, clean_segments = load_aligned_segments()

    model = load_spelling_predictor()

    print("=== Ordprediktor med stavningskorrigering ===")
    print(f"Inputfil: {TYPO_FILE}")
    print(f"Facitfil: {CLEAN_FILE}")
    print(f"Testsegment: {len(typo_segments)}")

    top1, top5, next_word_count = evaluate_next_word(
        model,
        typo_segments,
        clean_segments,
    )

    print("\nNästa-ord-prediktion efter felstavat ord")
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
