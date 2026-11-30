from collections import defaultdict
import math
from pathlib import Path
import re

from ImportData import TextDataLoader


class BigramTrainer:
    """
    Constructs a unigram and bigram language model from a corpus.
    """

    def __init__(self):
        # Mapping from words to integer IDs and back
        self.index = {}
        self.word = {}

        # Unigram and bigram frequency counts
        self.unigram_count = defaultdict(int)
        self.bigram_count = defaultdict(lambda: defaultdict(int))

        # ID of the previous word (-1 means start of text / no previous word)
        self.last_index = -1

        # Vocabulary size (V) and total token count (N)
        self.unique_words = 0
        self.total_words = 0

    def process_files(self, filename):
        """
        Reads a raw text file, splits it into tokens, and updates counts.
        """
        with open(filename, "r", encoding="utf-8") as f:
            text = f.read().lower()

        self.tokens = re.findall(r"[\w'-]+|[\".,!?;]", text)
        for token in self.tokens:
            self.process_token(token)

    def process_tokens(self, tokens):
        """
        Trains the model on a sequence of tokens (e.g., from TextDataLoader).
        """
        for token in tokens:
            self.process_token(token)

    def process_token(self, token):
        """
        Processes one word in the training corpus and updates unigram and
        bigram counts.

        :param token: The current word to be processed.
        """
        if token not in self.index:
            self.index[token] = self.unique_words
            self.word[self.unique_words] = token
            self.unique_words += 1

        i = self.index[token]
        self.unigram_count[i] += 1

        if self.last_index != -1:
            self.bigram_count[self.last_index][i] += 1

        self.last_index = i
        self.total_words += 1

    def stats(self):
        """
        Creates a list of rows representing the trained language model.
        """
        rows_to_print = [f"{self.unique_words} {self.total_words}"]

        for i in range(self.unique_words):
            rows_to_print.append(f"{i} {self.word[i]} {self.unigram_count[i]}")

        for i in self.bigram_count:
            for j in self.bigram_count[i]:
                # P(word_j | word_i) = count(word_i, word_j) / count(word_i)
                log_prob = math.log(self.bigram_count[i][j]) - math.log(
                    self.unigram_count[i]
                )
                rows_to_print.append(f"{i} {j} {log_prob:.15f}")

        rows_to_print.append("-1")
        return rows_to_print

    def save_model(self, destination):
        """
        Writes the language model stats to a text file.
        """
        with open(destination, "w", encoding="utf-8") as f:
            for row in self.stats():
                f.write(row + "\n")


class TrigramTrainer(BigramTrainer):
    """
    Extends BigramTrainer to also record trigram counts and log-probabilities.
    """

    def __init__(self):
        super().__init__()
        self.last_last_index = -1
        self.trigram_count = defaultdict(lambda: defaultdict(int))

    def process_token(self, token):
        prev_prev = self.last_last_index
        prev = self.last_index

        super().process_token(token)

        i = self.index[token]
        if prev_prev != -1 and prev != -1:
            self.trigram_count[(prev_prev, prev)][i] += 1

        self.last_last_index = prev

    def stats(self):
        rows_to_print = super().stats()

        for (i1, i2) in self.trigram_count:
            bigram_total = self.bigram_count[i1][i2]
            for i3 in self.trigram_count[(i1, i2)]:
                # P(w3 | w1, w2) = count(w1, w2, w3) / count(w1, w2)
                log_prob = math.log(self.trigram_count[(i1, i2)][i3]) - math.log(
                    bigram_total
                )
                rows_to_print.append(f"{i1} {i2} {i3} {log_prob:.15f}")

        rows_to_print.append("-1")
        return rows_to_print


def train_model(
    input_file="SMSSpamCollection",
    output_file="ngram_model.txt",
    keep_label=None,
):
    """
    Loads tokens with TextDataLoader, trains TrigramTrainer (unigram, bigram,
    and trigram), and saves the model.
    """
    loader = TextDataLoader()
    if Path(input_file).name == "SMSSpamCollection":
        tokens = loader.process_sms_file(input_file, keep_label=keep_label)
    else:
        tokens = loader.process_files(input_file)

    trainer = TrigramTrainer()
    trainer.process_tokens(tokens)
    trainer.save_model(output_file)

    print(
        f"Trained on {trainer.total_words} tokens "
        f"({trainer.unique_words} unique tokens, "
        f"{len(trainer.trigram_count)} trigram contexts)."
    )
    print(f"Saved language model to '{Path(output_file)}'.")
    return trainer


if __name__ == "__main__":
    train_model()
