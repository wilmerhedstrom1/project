"""Sluttest på enronsent06. Resultat i terminalen. Två diagram sparas automatiskt."""
import argparse
import os
import sys
import random
import string
from time import monotonic
from collections import Counter, defaultdict
from functools import lru_cache
from heapq import nlargest
from pathlib import Path

from ngram_trainer import TOKEN_PATTERN, load_segments
from predictor import PUNCTUATION, load_predictor
from Spelling_corrector import SpellingPredictor

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "output" / "full"


# Klistra in raden från validate_full.py här (trigram, bigram, unigram).
INTERPOLATION_WEIGHTS = (0.40, 0.40, 0.20)
SPELLING_WEIGHT = 0.50  # Resten av slutpoängen kommer från kontexten.
MIN_PREFIX = 4


def arguments(allow_plots=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--segments", type=int, help="Snabbkontroll på de första N segmenten")
    if allow_plots:
        parser.add_argument("--plots", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.segments is not None and args.segments < 1:
        parser.error("--segments måste vara positivt")
    return args


def directory(limit):
    path = OUTPUT if limit is None else OUTPUT / f"demo_{limit}"
    path.mkdir(parents=True, exist_ok=True)
    return path


def corpus(number, limit):
    segments = load_segments([str(ROOT / "enronsent" / f"enronsent{number}")])
    return segments[:limit] if limit else segments


def words(segments):
    for segment in segments:
        for i, word in enumerate(segment):
            if word[0].isalpha():
                yield (segment[i-2] if i >= 2 else "", segment[i-1] if i else "", word)


def rank(suggestions, target):
    return suggestions.index(target) + 1 if target in suggestions else 0


class Scores:
    def __init__(self):
        self.counts = Counter()

    def add(self, position, count=1):
        self.counts[position] += count

    def result(self):
        n = self.counts.total() if hasattr(self.counts, "total") else sum(self.counts.values())
        return dict(n=n, top1=self.counts[1] / max(n, 1),
                    top5=(n-self.counts[0]) / max(n, 1),
                    mrr5=sum(count/r for r, count in self.counts.items() if r) / max(n, 1))


class EvaluationModel:
    """Exakt topp fem utan att gå igenom hela ordlistan vid varje bokstav."""
    def __init__(self):
        self.model = load_predictor(str(ROOT / "ngram_model.txt"))
        self.spelling = SpellingPredictor(self.model)
        self.names = {i: w for w, i in self.model.index.items() if w not in PUNCTUATION}
        self.uni = {w: self.model.unigram_count[i] / self.model.total_words
                    for i, w in self.names.items()}
        self.common = defaultdict(list)
        for word in sorted(self.uni, key=lambda w: (self.uni[w], w), reverse=True):
            for length in range(len(word)+1):
                prefix = word[:length]
                if len(self.common[prefix]) < 5:
                    self.common[prefix].append(word)
        self.near = lru_cache(maxsize=60000)(self.spelling._find_candidates)

    @lru_cache(maxsize=24000)
    def bigram_best(self, prev, prefix, weights):
        # Bara ord med ett känt bigram kan gå om de fem vanligaste orden.
        options = set(self.common.get(prefix, ()))
        bigrams = self.model.bigram_prob.get(self.model.index.get(prev), {})
        if weights[1]:
            options.update(self.names[i] for i in bigrams
                           if i in self.names and self.names[i].startswith(prefix))
        return nlargest(5, options, key=lambda w: (
            weights[1]*bigrams.get(self.model.index[w], 0) + weights[2]*self.uni[w],
            self.uni[w], w))

    @lru_cache(maxsize=32000)
    def normal(self, a, b, prefix, weights):
        options = set(self.bigram_best(b, prefix, weights))
        # Samma princip för trigram. Alla övriga behåller sin tidigare ordning.
        if weights[0]:
            context = (self.model.index.get(a), self.model.index.get(b))
            for i in self.model.trigram_prob.get(context, {}):
                if i in self.names and self.names[i].startswith(prefix):
                    options.add(self.names[i])
        return nlargest(5, options, key=lambda w: (
            self.model.interpolation_score(a, b, w, weights), self.uni[w], w))

    @lru_cache(maxsize=16000)
    def correction_parts(self, a, b, prefix, weights):
        candidates = self.near(prefix)
        scores = [self.model.interpolation_score(a, b, w, weights) for w, _ in candidates]
        best = max(scores, default=0)
        return [(w, 1-distance/len(prefix), score/best if best else 0)
                for (w, distance), score in zip(candidates, scores)]

    def corrections(self, parts, weight):
        return [w for _, _, w in nlargest(5, (
            (weight*s + (1-weight)*c, self.uni[w], w) for w, s, c in parts))]


def prompts(a, b, typed):
    # Vid ett avslutande bindestreck/apostrof tolkar GUI:t prefixet som tomt.
    if typed.isalpha():
        return a, b, typed
    tokens = TOKEN_PATTERN.findall(" ".join((a, b, typed)))
    prefix = tokens.pop() if tokens and typed[-1].isalpha() else ""
    return (tokens[-2] if len(tokens) >= 2 else "", tokens[-1] if tokens else "", prefix)


def typo(word, rng):
    """Ett slumpat fel per ord. Originalet sparas alltid som facit."""
    positions = [i for i, ch in enumerate(word) if ch.isalpha()]
    i = rng.choice(positions)
    kind = rng.choice(("byte", "insättning", "borttagning"))
    letter = rng.choice(string.ascii_lowercase.replace(word[i], ""))
    replacement = {"byte": letter, "insättning": letter+word[i], "borttagning": ""}[kind]
    return word[:i]+replacement+word[i+1:], kind


def prefixes(word, typed, damaged):
    # Bara tillfällen före ordslutet. Vid upprepade bokstäver kan ett fel
    # bli synligt senare än den redigerade positionen.
    for k in range(1, len(typed)):
        prefix = typed[:k]
        if not damaged or not word.startswith(prefix):
            yield k, prefix


def chart(path, title, series):
    """Visa träffsäkerhet och underlag för varje prefixlängd."""
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator, PercentFormatter

    if not any(series.values()):
        return
    fig = Figure(figsize=(9, 6), layout="constrained")
    accuracy, counts = fig.subplots(2, 1, sharex=True, height_ratios=(3, 1))
    for name, rows in series.items():
        lengths = [row["length"] for row in rows]
        accuracy.plot(lengths, [row["top5"] for row in rows], marker=".", label=name)

    # De två modellerna testas på samma ord, så en serie räcker för antalet.
    rows = next(rows for rows in series.values() if rows)
    counts.bar([row["length"] for row in rows], [row["n"] for row in rows])
    counts.set(xlabel="Antal inskrivna tecken", ylabel="Testfall")
    counts.xaxis.set_major_locator(MaxNLocator(integer=True))
    accuracy.set(title=title, ylabel="Träffsäkerhet (Top-5)", ylim=(0, 1.03))
    accuracy.yaxis.set_major_formatter(PercentFormatter(1))
    accuracy.grid(axis="y", alpha=0.25)
    accuracy.legend()
    fig.savefig(path)


def main():
    args = arguments(allow_plots=True)
    limit = args.segments
    try:
        import matplotlib
    except ModuleNotFoundError:
        # Projektets virtuella miljö innehåller Matplotlib även om python3 saknar det.
        python = ROOT / ".venv" / "bin" / "python"
        if python.is_file() and Path(sys.prefix) != ROOT / ".venv":
            os.execv(str(python), [str(python), str(Path(__file__).resolve()), *sys.argv[1:]])
        raise SystemExit("Installera Matplotlib med python -m pip install matplotlib i projektets virtuella miljö.")
    weights = INTERPOLATION_WEIGHTS
    threshold, weight = MIN_PREFIX, SPELLING_WEIGHT
    print("Laddar n-grammodellen och bygger ordlistan …", flush=True)
    model = EvaluationModel()
    segments = corpus("06", limit)
    word_count = sum(1 for _ in words(segments))
    print(f"Startar test A, B och C på {word_count} ord i enronsent06.", flush=True)
    start = last_update = monotonic()
    rng = random.Random(606)
    metrics = defaultdict(Scores)
    first_hits = Counter()
    types = defaultdict(Scores)
    total = oov = 0
    for a, b, target in words(segments):
        total += 1
        oov += target not in model.uni
        metrics["A", "N-gram", 0].add(rank(model.normal(a,b,"",weights), target))
        wrong, kind = typo(target, rng)
        for test, typed in (("B", target), ("C", wrong)):
            first = {}
            eligible = False
            for k, prefix in prefixes(target, typed, test == "C"):
                eligible = True
                h, j, p = prompts(a,b,prefix)
                normal = model.normal(h,j,p,weights)
                corrected = normal
                if not normal and len(p) >= threshold:
                    corrected = model.corrections(model.correction_parts(h,j,p,weights), weight)
                for version, suggestions in (("N-gram",normal), ("Med rättning",corrected)):
                    pos = rank(suggestions, target)
                    metrics[test,version,k].add(pos)
                    if test == "C":
                        types[kind,version].add(pos)
                    if pos:
                        first.setdefault(version, k)
            for version in ("N-gram","Med rättning"):
                outcome = first.get(version, "aldrig" if eligible else "inget mätbart prefix")
                first_hits[test,version,outcome] += 1
        now = monotonic()
        if now - last_update >= 10 or total == word_count:
            remaining = (now - start) * (word_count - total) / total
            print(f"{total}/{word_count} ord ({total/word_count:.1%}), "
                  f"cirka {remaining/60:.1f} minuter kvar.", flush=True)
            last_update = now
    rows = [dict(test=t, model=v, length=k, **score.result())
            for (t,v,k),score in sorted(metrics.items())]
    print(f"Enron06: {len(segments)} segment, {total} ord, {oov} utanför vokabulären")
    print("Test  Modell         Tecken    Antal    Top-1    Top-5    MRR@5")
    for r in rows:
        print(f"{r['test']:4}  {r['model']:12} {r['length']:6} {r['n']:8} "
              f"{r['top1']:8.1%} {r['top5']:8.1%} {r['mrr5']:8.4f}")
    for test in ("B", "C"):
        for version in ("N-gram", "Med rättning"):
            hits = {k: n for (t,v,k),n in first_hits.items() if (t,v)==(test,version)}
            found = sum(n for k,n in hits.items() if isinstance(k,int))
            lengths = sum(k*n for k,n in hits.items() if isinstance(k,int))
            mean = f"{lengths/found:.2f}" if found else "–"
            print(f"{test} {version}: första Top-5-träff efter i snitt {mean} tecken "
                  f"bland {found} träffade ord, {hits.get('aldrig',0)} aldrig, "
                  f"{hits.get('inget mätbart prefix',0)} utan mätbart prefix.")
    for (kind, version), score in sorted(types.items()):
        r = score.result()
        print(f"{kind}, {version}: Top-5 {r['top5']:.1%} på {r['n']} prefix")
    out = directory(limit)
    chart(out/"original.svg", "Top-5 vid vanlig inskrivning", {"N-gram":[r for r in rows if r["test"] in ("A","B") and r["model"]=="N-gram"]})
    chart(out/"typos.svg", "Top-5 efter synligt skrivfel", {v:[r for r in rows if r["test"]=="C" and r["model"]==v] for v in ("N-gram","Med rättning")})
    print(f"Diagram i {out}")


if __name__ == "__main__":
    main()
