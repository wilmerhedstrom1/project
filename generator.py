from collections import defaultdict
import math
import random
import re


class Generator:
    """
    Loads a unigram/bigram/trigram language model and supports two probability
    methods:
      1. 'interpolation': linear interpolation of trigram, bigram, and unigram
      2. 'laplace': Laplace / Add-k smoothing (unigram, bigram, or trigram)
    """

    def __init__(self):
        self.index = {}
        self.word = {}
        self.unigram_count = {}
        self.bigram_count = defaultdict(dict)
        self.bigram_prob = defaultdict(dict)
        self.trigram_count = defaultdict(dict)
        self.trigram_prob = defaultdict(dict)

        self.unique_words = 0
        self.total_words = 0
        self.top_unigram_words = []
        self.words_by_first_char = defaultdict(list)

        # Default method settings
        self.method = "interpolation"
        self.order = "trigram"
        self.laplace_k = 1.0

        # Linear interpolation weights (lambda_trigram + lambda_bigram + lambda_unigram = 1.0)
        self.lambda_trigram = 0.65
        self.lambda_bigram = 0.25
        self.lambda_unigram = 0.10
        self.lambda_unknown = 0.000001

        self.token_pattern = re.compile(r"[\w'-]+|[\".,!?;]")

    def _rebuild_unigram_ranking(self):
        """Caches vocabulary sorted by frequency and grouped by first char."""
        sorted_ids = sorted(
            self.unigram_count.keys(),
            key=lambda wid: self.unigram_count[wid],
            reverse=True,
        )
        self.top_unigram_words = [self.word[wid] for wid in sorted_ids]
        self.words_by_first_char = defaultdict(list)
        for word in self.top_unigram_words:
            if word and word not in '.,!?;:"':
                self.words_by_first_char[word[0]].append(word)

    def load_from_trainer(self, trainer):
        """
        Loads counts and probabilities directly from a BigramTrainer or
        TrigramTrainer instance in memory (useful for fast evaluation).
        """
        self.index = dict(trainer.index)
        self.word = dict(trainer.word)
        self.unigram_count = dict(trainer.unigram_count)
        self.unique_words = trainer.unique_words
        self.total_words = trainer.total_words

        self.bigram_count = defaultdict(dict)
        self.bigram_prob = defaultdict(dict)
        for i, next_counts in trainer.bigram_count.items():
            denom = self.unigram_count[i]
            for j, cnt in next_counts.items():
                self.bigram_count[i][j] = cnt
                self.bigram_prob[i][j] = cnt / denom

        self.trigram_count = defaultdict(dict)
        self.trigram_prob = defaultdict(dict)
        if hasattr(trainer, "trigram_count"):
            for key, next_counts in trainer.trigram_count.items():
                i1, i2 = key
                denom = self.bigram_count[i1][i2]
                for i3, cnt in next_counts.items():
                    self.trigram_count[key][i3] = cnt
                    self.trigram_prob[key][i3] = cnt / denom

        self._rebuild_unigram_ranking()

    def read_model(self, filename):
        """
        Reads a bigram or trigram language model file into memory.
        """
        try:
            self.index = {}
            self.word = {}
            self.unigram_count = {}
            self.bigram_count = defaultdict(dict)
            self.bigram_prob = defaultdict(dict)
            self.trigram_count = defaultdict(dict)
            self.trigram_prob = defaultdict(dict)

            with open(filename, "r", encoding="utf-8") as f:
                self.unique_words, self.total_words = map(
                    int, f.readline().strip().split(" ")
                )

                for _ in range(self.unique_words):
                    index_str, word, frequency_str = f.readline().strip().split(" ")
                    index = int(index_str)
                    self.index[word] = index
                    self.word[index] = word
                    self.unigram_count[index] = int(frequency_str)

                # Bigrams
                while True:
                    line = f.readline().strip()
                    if not line or line == "-1":
                        break
                    i, j, logprob = line.split()
                    i1, i2 = int(i), int(j)
                    prob = math.exp(float(logprob))
                    self.bigram_prob[i1][i2] = prob
                    self.bigram_count[i1][i2] = round(prob * self.unigram_count[i1])

                # Trigrams (if present)
                while True:
                    line = f.readline()
                    if not line:
                        break
                    line = line.strip()
                    if not line or line == "-1":
                        continue
                    i1, i2, i3, logprob = line.split()
                    k1, k2, k3 = int(i1), int(i2), int(i3)
                    prob = math.exp(float(logprob))
                    self.trigram_prob[(k1, k2)][k3] = prob
                    self.trigram_count[(k1, k2)][k3] = round(
                        prob * self.bigram_count[k1][k2]
                    )

            self._rebuild_unigram_ranking()
            return True
        except OSError:
            print(f"Couldn't find language model file: {filename}")
            return False

    def get_unigram_probability(self, word):
        """Returns P(word) = count(word) / total_words."""
        if word not in self.index or self.total_words == 0:
            return 0.0
        return self.unigram_count[self.index[word]] / self.total_words

    def get_bigram_probability(self, prev_word, word):
        """Returns raw MLE P(word | prev_word)."""
        if prev_word not in self.index or word not in self.index:
            return 0.0
        return self.bigram_prob.get(self.index[prev_word], {}).get(
            self.index[word], 0.0
        )

    def get_trigram_probability(self, prev_prev_word, prev_word, word):
        """Returns raw MLE P(word | prev_prev_word, prev_word)."""
        if (
            prev_prev_word not in self.index
            or prev_word not in self.index
            or word not in self.index
        ):
            return 0.0
        key = (self.index[prev_prev_word], self.index[prev_word])
        return self.trigram_prob.get(key, {}).get(self.index[word], 0.0)

    def get_interpolation_components(self, prev_prev_word, prev_word, word):
        """
        Computes properly normalized probabilities over V + <UNK>:
          - If prev_word has no seen bigrams, bigram backs off to unigram.
          - If (prev_prev_word, prev_word) has no seen trigrams, trigram backs off to bigram.
        This ensures sum(P(w) for w in V) + P(<UNK>) == 1.0 for every context.
        """
        if word not in self.index:
            return self.lambda_unknown, 0.0, 0.0, 0.0

        w_id = self.index[word]
        p_uni = self.unigram_count[w_id] / self.total_words

        if prev_word in self.index and self.bigram_prob.get(self.index[prev_word]):
            p_bi = self.bigram_prob[self.index[prev_word]].get(w_id, 0.0)
        else:
            p_bi = p_uni

        if (
            prev_prev_word in self.index
            and prev_word in self.index
            and self.trigram_prob.get((self.index[prev_prev_word], self.index[prev_word]))
        ):
            key = (self.index[prev_prev_word], self.index[prev_word])
            p_tri = self.trigram_prob[key].get(w_id, 0.0)
        else:
            p_tri = p_bi

        combined = (1.0 - self.lambda_unknown) * (
            self.lambda_trigram * p_tri
            + self.lambda_bigram * p_bi
            + self.lambda_unigram * p_uni
        )
        return combined, p_tri, p_bi, p_uni

    def get_laplace_probability(self, prev_prev_word, prev_word, word, order=None, k=None):
        """
        Computes Laplace / Add-k smoothed probability over V + <UNK>:
          P(w | h) = (count(h, w) + k) / (count(h) + k * (V + 1))
        """
        active_order = order or self.order
        smooth_k = self.laplace_k if k is None else k
        vocab_plus_unk = self.unique_words + 1
        w_id = self.index.get(word, -1)

        if active_order == "unigram":
            c_w = self.unigram_count.get(w_id, 0) if w_id != -1 else 0
            return (c_w + smooth_k) / (self.total_words + smooth_k * vocab_plus_unk)

        if active_order == "bigram":
            if prev_word in self.index:
                p1 = self.index[prev_word]
                c_prev = self.unigram_count[p1]
                c_pair = self.bigram_count[p1].get(w_id, 0) if w_id != -1 else 0
            else:
                c_prev = 0
                c_pair = 0
            return (c_pair + smooth_k) / (c_prev + smooth_k * vocab_plus_unk)

        # Trigram Laplace
        if prev_prev_word in self.index and prev_word in self.index:
            p1 = self.index[prev_prev_word]
            p2 = self.index[prev_word]
            c_bi = self.bigram_count[p1].get(p2, 0)
            c_tri = (
                self.trigram_count.get((p1, p2), {}).get(w_id, 0)
                if w_id != -1
                else 0
            )
        else:
            c_bi = 0
            c_tri = 0
        return (c_tri + smooth_k) / (c_bi + smooth_k * vocab_plus_unk)

    def token_probability(
        self,
        prev_prev_word,
        prev_word,
        word,
        method=None,
        order=None,
        laplace_k=None,
    ):
        """
        Returns P(word | prev_prev_word, prev_word) using either 'interpolation'
        or 'laplace'.
        """
        active_method = method or self.method
        if active_method == "laplace":
            return self.get_laplace_probability(
                prev_prev_word, prev_word, word, order=order, k=laplace_k
            )
        combined, _, _, _ = self.get_interpolation_components(
            prev_prev_word, prev_word, word
        )
        return combined

    def _extract_context(self, text_so_far):
        """
        Extracts:
          - prefix: unfinished word being typed (or '' after space/punctuation)
          - prev1: previous word
          - prev2: previous two words (prev_prev, prev)
        """
        lowered = text_so_far.lower()
        tokens = self.token_pattern.findall(lowered)
        prefix = ""

        if lowered and tokens:
            last_char = lowered[-1]
            if (last_char.isalnum() or last_char in ("'", "-")) and re.fullmatch(
                r"[\w'-]+", tokens[-1]
            ):
                prefix = tokens[-1]
                tokens = tokens[:-1]

        prev1 = tokens[-1] if len(tokens) >= 1 else ""
        prev2 = (tokens[-2], tokens[-1]) if len(tokens) >= 2 else ("", prev1)
        return prefix, prev1, prev2

    def predict_next_words(
        self,
        text_so_far,
        top_k=5,
        method=None,
        order=None,
        laplace_k=None,
        words_only=False,
    ):
        """
        Predicts top_k next words (or prefix completions) using either linear
        interpolation or Laplace smoothing.
        """
        active_method = method or self.method
        active_order = order or self.order
        prefix, prev1, prev2 = self._extract_context(text_so_far)
        prev_prev, _ = prev2

        if prefix:
            candidate_words = [
                w
                for w in self.words_by_first_char.get(prefix[0], [])
                if w.startswith(prefix)
            ]
        else:
            candidate_set = set(self.top_unigram_words[: top_k + 10])
            if prev1 in self.index:
                for next_id in self.bigram_prob.get(self.index[prev1], {}):
                    candidate_set.add(self.word[next_id])
            if prev_prev in self.index and prev1 in self.index:
                for next_id in self.trigram_prob.get(
                    (self.index[prev_prev], self.index[prev1]), {}
                ):
                    candidate_set.add(self.word[next_id])
            candidate_words = list(candidate_set)

        if words_only:
            candidate_words = [w for w in candidate_words if w not in '.,!?;:"']

        candidates = []
        for word in candidate_words:
            p_tri = self.get_trigram_probability(prev_prev, prev1, word)
            p_bi = self.get_bigram_probability(prev1, word)
            p_uni = self.get_unigram_probability(word)

            if active_method == "laplace":
                p_combined = self.get_laplace_probability(
                    prev_prev, prev1, word, order=active_order, k=laplace_k
                )
            else:
                p_combined, _, _, _ = self.get_interpolation_components(
                    prev_prev, prev1, word
                )

            candidates.append(
                {
                    "word": word,
                    "combined": p_combined,
                    "trigram": p_tri,
                    "bigram": p_bi,
                    "unigram": p_uni,
                }
            )

        if prefix and candidates:
            total_mass = sum(item["combined"] for item in candidates)
            if total_mass > 0:
                for item in candidates:
                    item["combined"] = item["combined"] / total_mass

        candidates.sort(
            key=lambda item: (item["combined"], item["unigram"]), reverse=True
        )
        return (prefix, prev1, prev2), candidates[:top_k]

    def generate(self, w, n=12):
        """
        Generates n tokens starting with w using trigram/bigram probabilities.
        """
        if self.unique_words == 0:
            return ""

        start_word = w.lower()
        if start_word not in self.index:
            current_index = random.randint(0, self.unique_words - 1)
        else:
            current_index = self.index[start_word]

        prev_index = -1
        generated_words = []

        for _ in range(n):
            generated_words.append(self.word[current_index])

            next_words = (
                self.trigram_prob.get((prev_index, current_index), {})
                if prev_index != -1
                else {}
            )
            if not next_words:
                next_words = self.bigram_prob.get(current_index, {})

            if not next_words:
                next_index = random.randint(0, self.unique_words - 1)
            else:
                next_index = random.choices(
                    list(next_words.keys()),
                    weights=list(next_words.values()),
                    k=1,
                )[0]

            prev_index = current_index
            current_index = next_index

        return " ".join(generated_words)
