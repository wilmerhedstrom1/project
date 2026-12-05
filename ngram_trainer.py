from collections import defaultdict
import math

from ImportData import ENRON_FILES, TextDataLoader
import codecs


class BigramTrainer:
    """
    Constructs a unigram and bigram language model from a corpus.
    """

    def __init__(self):

        # från labb
        self.index = {}
        self.word = {}
        self.unigram_count = defaultdict(int)
        self.bigram_count = defaultdict(lambda: defaultdict(int))
        self.last_index = -1
        self.unique_words = 0
        self.total_words = 0

    def reset_context(self):
        """Resets previous-word history at message boundaries."""
        self.last_index = -1

    def process_files(self, filename="enronsent/enronsent00"):
        """Reads an Enron file and trains on its segments."""
        loader = TextDataLoader()
        self.process_segments(loader.process_segments([filename]))

    def process_segments(self, segments):
        """Trains on separate segments, resetting context between each."""
        for segment in segments:
            self.reset_context()
            for token in segment:
                self.process_token(token)

    def process_token(self, token):
        """Updates unigram and bigram counts for one token."""
        # från labb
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
        """Builds the list of rows representing the language model."""
        # från labb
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
        return rows_to_print

    def save_model(self, destination="ngram_model.txt"):
        """Skriver språkmodellen till fil med codecs.open precis som i BigramTrainer.py."""
        with codecs.open(destination, "w", "utf-8") as f:
            for row in self.stats():
                f.write(row + "\n")


class TrigramTrainer(BigramTrainer):
    """
    Extends BigramTrainer to also record trigram counts and log-probabilities.
    """

    def __init__(self):
        super().__init__() # ärver från bigramtrainer
        self.last_last_index = -1
        self.trigram_count = defaultdict(lambda: defaultdict(int))

    def reset_context(self):
        """Resets previous two-word history at message boundaries."""
        super().reset_context()
        self.last_last_index = -1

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
                log_prob = math.log(self.trigram_count[(i1, i2)][i3]) - math.log(
                    bigram_total
                )
                rows_to_print.append(f"{i1} {i2} {i3} {log_prob:.15f}")

        rows_to_print.append("-1")
        return rows_to_print


def train_model(input_files=ENRON_FILES, output_file="ngram_model.txt"):
    """Loads segments, trains TrigramTrainer, and saves the model."""
    loader = TextDataLoader()
    segments = loader.process_segments(input_files)

    trainer = TrigramTrainer()
    trainer.process_segments(segments)
    trainer.save_model(output_file)

    print(
        f"Trained on {len(segments)} segments, {trainer.total_words} tokens "
        f"({trainer.unique_words} unique tokens, "
        f"{len(trainer.trigram_count)} trigram contexts)."
    )
    print(f"Saved language model to '{output_file}'.")
    return trainer


if __name__ == "__main__":
    train_model()
