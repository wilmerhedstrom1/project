from collections import defaultdict
import codecs
import math
import re


ENRON_FILES = [f"enronsent/enronsent{i:02d}" for i in range(5)]
TOKEN_PATTERN = re.compile(r"[a-zA-Z]+(?:['-][a-zA-Z]+)*|[\".,!?;]")


def load_segments(filenames):
    """Läser en lista med filnamn och delar upp texten vid blankrader."""
    segments = []

    for filename in filenames:
        with codecs.open(filename, "r", "utf-8", errors="ignore") as file:
            text = file.read().lower()

        for block in re.split(r"\n\s*\n", text):
            tokens = TOKEN_PATTERN.findall(block)
            if tokens:
                segments.append(tokens)

    return segments


class NgramTrainer:
    """Räknar unigram, bigram och trigram."""

    def __init__(self):
        # Samma struktur för ord-ID och frekvenser som i labbens BigramTrainer.py.
        self.index = {}
        self.word = {}
        self.unigram_count = defaultdict(int)
        self.bigram_count = defaultdict(lambda: defaultdict(int))
        self.trigram_count = defaultdict(lambda: defaultdict(int))
        self.last_index = -1
        self.last_last_index = -1
        self.unique_words = 0
        self.total_words = 0

    def reset_context(self):
        self.last_index = -1
        self.last_last_index = -1

    def process_files(self, filenames):
        segments = load_segments(filenames)
        self.process_segments(segments)
        return len(segments)

    def process_segments(self, segments):
        for segment in segments:
            self.reset_context()
            for token in segment:
                self.process_token(token)

    def process_token(self, token):
        if token not in self.index:
            self.index[token] = self.unique_words
            self.word[self.unique_words] = token
            self.unique_words += 1

        i = self.index[token]
        self.unigram_count[i] += 1

        if self.last_index != -1:
            self.bigram_count[self.last_index][i] += 1

        # Projektets utbyggnad för trigram.
        if self.last_last_index != -1 and self.last_index != -1:
            context = (self.last_last_index, self.last_index)
            self.trigram_count[context][i] += 1

        self.last_last_index = self.last_index
        self.last_index = i
        self.total_words += 1

    def stats(self):
        rows_to_print = [f"{self.unique_words} {self.total_words}"]

        for i in range(self.unique_words):
            rows_to_print.append(f"{i} {self.word[i]} {self.unigram_count[i]}")

        for i in self.bigram_count:
            for j in self.bigram_count[i]:
                log_prob = math.log(self.bigram_count[i][j]) - math.log(
                    self.unigram_count[i]
                )
                rows_to_print.append(f"{i} {j} {log_prob:.15f}")

        rows_to_print.append("-1")

        for i, j in self.trigram_count:
            bigram_total = self.bigram_count[i][j]
            for k in self.trigram_count[(i, j)]:
                log_prob = math.log(self.trigram_count[(i, j)][k]) - math.log(
                    bigram_total
                )
                rows_to_print.append(f"{i} {j} {k} {log_prob:.15f}")

        rows_to_print.append("-1")
        return rows_to_print

    def save_model(self, destination="ngram_model.txt"):
        with open(destination, "w", encoding="utf-8") as file:
            for row in self.stats():
                file.write(row + "\n")


def train_model(input_files=ENRON_FILES, output_file="ngram_model.txt"):
    trainer = NgramTrainer()
    segment_count = trainer.process_files(input_files)
    trainer.save_model(output_file)

    print(
        f"Trained on {segment_count} segments, {trainer.total_words} tokens "
        f"({trainer.unique_words} unique tokens, "
        f"{len(trainer.trigram_count)} trigram contexts)."
    )
    print(f"Saved language model to '{output_file}'.")
    return trainer


if __name__ == "__main__":
    train_model()
