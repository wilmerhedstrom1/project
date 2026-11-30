from collections import defaultdict
import math
from pathlib import Path
import random
import re
import tempfile
import unittest

from ImportData import TextDataLoader
from ngram_trainer import BigramTrainer, TrigramTrainer, train_model


class Generator:
    """
    Loads a unigram/bigram/trigram language model and predicts next words
    or word completions using linear interpolation.
    """

    def __init__(self):
        self.index = {}
        self.word = {}
        self.unigram_count = {}
        self.bigram_prob = defaultdict(dict)
        self.trigram_prob = defaultdict(dict)

        self.unique_words = 0
        self.total_words = 0

        # Linear interpolation weights (sum = 1.0)
        self.lambda_trigram = 0.65
        self.lambda_bigram = 0.25
        self.lambda_unknown = 0.000001
        self.lambda_unigram = 0.10 - self.lambda_unknown

        self.token_pattern = re.compile(r"[\w'-]+|[\".,!?;]")

    def read_model(self, filename):
        """
        Reads a bigram or trigram language model file.
        """
        try:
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
                    self.bigram_prob[int(i)][int(j)] = math.exp(float(logprob))

                # Trigrams (if present)
                while True:
                    line = f.readline()
                    if not line:
                        break
                    line = line.strip()
                    if not line or line == "-1":
                        continue
                    i1, i2, i3, logprob = line.split()
                    self.trigram_prob[(int(i1), int(i2))][int(i3)] = math.exp(
                        float(logprob)
                    )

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
        """Returns P(word | prev_word)."""
        if prev_word not in self.index or word not in self.index:
            return 0.0
        return self.bigram_prob.get(self.index[prev_word], {}).get(
            self.index[word], 0.0
        )

    def get_trigram_probability(self, prev_prev_word, prev_word, word):
        """Returns P(word | prev_prev_word, prev_word)."""
        if (
            prev_prev_word not in self.index
            or prev_word not in self.index
            or word not in self.index
        ):
            return 0.0
        key = (self.index[prev_prev_word], self.index[prev_word])
        return self.trigram_prob.get(key, {}).get(self.index[word], 0.0)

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

    def predict_next_words(self, text_so_far, top_k=5):
        """
        Predicts top_k next words (or prefix completions) using linear
        interpolation of trigram, bigram, and unigram probabilities.
        """
        prefix, prev1, prev2 = self._extract_context(text_so_far)
        prev_prev, _ = prev2

        candidates = []
        for word in self.index:
            if prefix:
                if word in '.,!?;:"' or not word.startswith(prefix):
                    continue

            p_tri = self.get_trigram_probability(prev_prev, prev1, word)
            p_bi = self.get_bigram_probability(prev1, word)
            p_uni = self.get_unigram_probability(word)

            p_combined = (
                self.lambda_trigram * p_tri
                + self.lambda_bigram * p_bi
                + self.lambda_unigram * p_uni
                + self.lambda_unknown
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

        # Renormalize when completing a prefix so probabilities update live
        if prefix and candidates:
            total_mass = sum(item["combined"] for item in candidates)
            if total_mass > 0:
                for item in candidates:
                    item["combined"] = item["combined"] / total_mass

        candidates.sort(key=lambda item: item["combined"], reverse=True)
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


def print_predictions(model, text_so_far, top_k=5):
    """Prints a clean probability table in the terminal."""
    (prefix, prev1, prev2), predictions = model.predict_next_words(
        text_so_far, top_k=top_k
    )
    print(f"\nInput: {repr(text_so_far)}")
    print(f"Context -> prefix={repr(prefix)}, prev1={repr(prev1)}, prev2={prev2}")
    print(f"{'Word':<14} {'Combined':>10} {'Trigram':>10} {'Bigram':>10} {'Unigram':>10}")
    print("-" * 58)
    for item in predictions:
        print(
            f"{item['word']:<14} {item['combined']:>10.5f} "
            f"{item['trigram']:>10.5f} {item['bigram']:>10.5f} "
            f"{item['unigram']:>10.5f}"
        )


def run_terminal_tester(
    model_file="ngram_model.txt",
    training_file="SMSSpamCollection",
):
    """Runs a quick demo and interactive terminal prompt."""
    model = Generator()
    if not Path(model_file).exists() and Path(training_file).exists():
        train_model(training_file, model_file)

    if not model.read_model(model_file):
        return

    print("=== Trigram + Bigram + Unigram Demo ===")
    print_predictions(model, "i want ")
    print_predictions(model, "i want t")
    print_predictions(model, "i want to")

    print("\n=== Interactive Terminal Tester ===")
    print("Type text (trailing space = next word, no space = autofill).")
    print("Commands:  /gen <word>   /quit")

    while True:
        try:
            user_input = input("\n> ")
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if user_input.strip() == "/quit":
            break
        if user_input.startswith("/gen "):
            print("Generated:", model.generate(user_input[5:].strip(), n=12))
            continue

        print_predictions(model, user_input)


class LanguageModelTests(unittest.TestCase):
    def test_importer_and_bigram_roundtrip(self):
        loader = TextDataLoader()
        tokens = loader.tokenize("Are you coming? Are you sure!")
        trainer = BigramTrainer()
        trainer.process_tokens(tokens)

        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = Path(tmpdir) / "bigram.txt"
            trainer.save_model(str(model_path))

            model = Generator()
            self.assertTrue(model.read_model(str(model_path)))
            self.assertAlmostEqual(model.get_bigram_probability("are", "you"), 1.0)
            self.assertAlmostEqual(model.get_bigram_probability("you", "coming"), 0.5)

    def test_trigram_and_prefix_autofill(self):
        loader = TextDataLoader()
        tokens = loader.tokenize(
            "I want food now. I want coffee now. I want food please."
        )
        trainer = TrigramTrainer()
        trainer.process_tokens(tokens)

        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = Path(tmpdir) / "trigram.txt"
            trainer.save_model(str(model_path))

            model = Generator()
            self.assertTrue(model.read_model(str(model_path)))
            self.assertAlmostEqual(
                model.get_trigram_probability("i", "want", "food"), 2 / 3
            )

            (_, prev1, prev2), preds = model.predict_next_words("i want ", top_k=3)
            self.assertEqual(prev1, "want")
            self.assertEqual(prev2, ("i", "want"))
            self.assertEqual(preds[0]["word"], "food")

            (prefix, _, _), preds = model.predict_next_words("i want c", top_k=3)
            self.assertEqual(prefix, "c")
            self.assertEqual(preds[0]["word"], "coffee")
            self.assertAlmostEqual(preds[0]["combined"], 1.0)

    def test_sms_collection_strips_ham_and_spam_tags(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            sms_path = Path(tmpdir) / "SMSSpamCollection"
            sms_path.write_text(
                "ham\tHey there friend!\nspam\tWin a free prize now!\n",
                encoding="utf-8",
            )

            loader = TextDataLoader()
            all_tokens = loader.process_sms_file(str(sms_path))
            self.assertNotIn("ham", all_tokens)
            self.assertNotIn("spam", all_tokens)
            self.assertEqual(
                all_tokens,
                ["hey", "there", "friend", "!", "win", "a", "free", "prize", "now", "!"],
            )


if __name__ == "__main__":
    run_terminal_tester()
