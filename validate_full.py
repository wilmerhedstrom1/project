"""Jämför interpolationsvikter på enronsent05. Resultatet skrivs i terminalen."""
from collections import Counter, defaultdict

from evaluate_full import EvaluationModel, Scores, arguments, corpus, rank, words

# Varje rad innehåller vikterna för trigram, bigram och unigram i den ordningen.
WEIGHT_SETS = [
    (0.40, 0.40, 0.20),
    # Närliggande värden runt utfallet från den tidigare valideringen.
    (0.40, 0.35, 0.25),
    (0.40, 0.45, 0.15),
    (0.35, 0.40, 0.25),
    (0.35, 0.45, 0.20),
    (0.45, 0.40, 0.15),
    (0.45, 0.35, 0.20),
    (0.45, 0.30, 0.25),
    (0.50, 0.30, 0.20),
    (0.50, 0.35, 0.15),
    (0.50, 0.40, 0.10),
    (0.55, 0.30, 0.15),
    (0.55, 0.35, 0.10),
    (0.60, 0.25, 0.15),
    (0.65, 0.25, 0.10),
    (0.70, 0.20, 0.10),
    (0.75, 0.20, 0.05),
    (0.60, 0.30, 0.10),
    (0.30, 0.50, 0.20),
    (0.33, 0.33, 0.34),
    (1.00, 0.00, 0.00),
    (0.00, 1.00, 0.00),
    (0.00, 0.00, 1.00),
]


def tune_interpolation(model, segments):
    # Samma kontext ger samma lista. Räkna varje ordposition med sin frekvens.
    contexts = defaultdict(Counter)
    for a, b, target in words(segments):
        contexts[b, a][target] += 1
    scores = {w: Scores() for w in WEIGHT_SETS}
    for i, ((b, a), targets) in enumerate(sorted(contexts.items()), 1):
        for w in WEIGHT_SETS:
            guesses = model.normal(a,b,"",w)
            for target, n in targets.items():
                scores[w].add(rank(guesses,target), n)
        if i % 5000 == 0:
            print(f"Interpolation: {i}/{len(contexts)} kontexter", flush=True)
    return scores


def main():
    segments = corpus("05", arguments().segments)
    print(f"Validering på {len(segments)} segment", flush=True)
    scores = tune_interpolation(EvaluationModel(), segments)
    # Vid delad förstaplats väljs den första kombinationen i listan.
    best = max(scores, key=lambda w: scores[w].result()["mrr5"])
    result = scores[best].result()
    print(f"Bäst på {result['n']} ord av {len(scores)} testade kombinationer")
    print(f"MRR@5 {result['mrr5']:.4f}   Top-1 {result['top1']:.2%}   Top-5 {result['top5']:.2%}")
    print("Kopiera raden till evaluate_full.py (trigram, bigram, unigram):")
    print(f"INTERPOLATION_WEIGHTS = {best}")


if __name__ == "__main__":
    main()
