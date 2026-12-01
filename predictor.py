from collections import defaultdict
import math
import re


class WordPredictor:
    """
    Backend for next-word prediction and prefix autofill.
    Change `self.prob_fn` in __init__ (or pass it to `predict_next_words`)
    to switch between `self.interpolation_probability` and
    `self.laplace_probability`.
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

        # Hardcoded weights & smoothing (change here to test different setups)
        self.lambda_trigram = 0.50
        self.lambda_bigram = 0.35
        self.lambda_unigram = 0.15
        self.lambda_unknown = 0.000001
        self.laplace_k = 1.0

        # Choose default scoring method: interpolation_probability or laplace_probability
        self.prob_fn = self.interpolation_probability

        self.token_pattern = re.compile(r"[a-zA-Z]+(?:['-][a-zA-Z]+)*|[\".,!?;]")

    def read_model(self, filename="ngram_model.txt"):
        """Reads the trained n-gram model file into memory."""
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
                if line == "-1":
                    break
                i, j, logprob = line.split()
                i1, i2 = int(i), int(j)
                prob = math.exp(float(logprob))
                self.bigram_prob[i1][i2] = prob
                self.bigram_count[i1][i2] = round(prob * self.unigram_count[i1])

            # Trigrams
            while True:
                line = f.readline().strip()
                if not line or line == "-1":
                    break
                i1, i2, i3, logprob = line.split()
                k1, k2, k3 = int(i1), int(i2), int(i3)
                prob = math.exp(float(logprob))
                self.trigram_prob[(k1, k2)][k3] = prob
                self.trigram_count[(k1, k2)][k3] = round(
                    prob * self.bigram_count[k1][k2]
                )

        sorted_ids = sorted(
            self.unigram_count.keys(),
            key=lambda wid: self.unigram_count[wid],
            reverse=True,
        )
        self.top_unigram_words = [self.word[wid] for wid in sorted_ids]
        return True

    def interpolation_probability(self, prev_prev_word, prev_word, word):
        """
        Linear interpolation of trigram, bigram, and unigram probabilities
        with backoff for unseen contexts.
        """
        if word not in self.index:
            return self.lambda_unknown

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

        return (1.0 - self.lambda_unknown) * (
            self.lambda_trigram * p_tri
            + self.lambda_bigram * p_bi
            + self.lambda_unigram * p_uni
        )

    def laplace_probability(self, prev_prev_word, prev_word, word):
        """
        Laplace / Add-k smoothed trigram probability:
          P(w | w1, w2) = (count(w1, w2, w) + k) / (count(w1, w2) + k * (V + 1))
        """
        vocab_plus_unk = self.unique_words + 1
        w_id = self.index.get(word, -1)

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

        return (c_tri + self.laplace_k) / (c_bi + self.laplace_k * vocab_plus_unk)

    def _extract_context(self, text_so_far):
        """
        Extracts (prefix, prev1, prev2) from the user's current text.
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

    def predict_next_words(self, text_so_far, top_k=5, prob_fn=None):
        """
        Returns the top_k word suggestions for the GUI.
        """
        score_fn = prob_fn or self.prob_fn
        prefix, prev1, prev2 = self._extract_context(text_so_far)
        prev_prev, _ = prev2

        if prefix:
            candidate_words = [
                w
                for w in self.index
                if w not in '.,!?;:"' and w.startswith(prefix)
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

        candidates = []
        for word in candidate_words:
            score = score_fn(prev_prev, prev1, word)
            uni = self.unigram_count[self.index[word]] / self.total_words
            candidates.append({"word": word, "combined": score, "unigram": uni})

        if prefix and candidates:
            total_mass = sum(item["combined"] for item in candidates)
            if total_mass > 0:
                for item in candidates:
                    item["combined"] = item["combined"] / total_mass

        candidates.sort(
            key=lambda item: (item["combined"], item["unigram"]), reverse=True
        )
        return (prefix, prev1, prev2), candidates[:top_k]

    def apply_suggestion(self, current_text, word):
        """
        Inserts the chosen suggestion into current_text (replacing any
        unfinished prefix) and returns the updated text.
        """
        prefix, _, _ = self._extract_context(current_text)
        if prefix:
            return current_text[: len(current_text) - len(prefix)] + word + " "

        if (
            current_text
            and word not in '.,!?;:"'
            and not current_text.endswith((" ", "\n"))
        ):
            return current_text + " " + word + " "
        return current_text + word + " "


def load_predictor(model_file="ngram_model.txt"):
    """Loads and returns a ready-to-use WordPredictor for the GUI."""
    predictor = WordPredictor()
    predictor.read_model(model_file)
    return predictor
