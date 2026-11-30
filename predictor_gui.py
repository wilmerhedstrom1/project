from collections import defaultdict
import math
from pathlib import Path
import random
import re
import sys
import tkinter as tk
from tkinter import ttk, messagebox

from bigram_trainer import train_model


class WordPrediction:
    """Stores a predicted word and its unigram, bigram, and combined probabilities."""

    def __init__(self, word, combined_prob, bigram_prob, unigram_prob, used_bigram):
        self.word = word
        self.combined_prob = combined_prob
        self.bigram_prob = bigram_prob
        self.unigram_prob = unigram_prob
        self.used_bigram = used_bigram


class Generator:
    """
    Loads a trained bigram/unigram language model and uses its probabilities
    for next-word prediction and text generation.
    """

    def __init__(self):
        # Mapping from words to integer IDs and back
        self.index = {}
        self.word = {}

        # Unigram counts and bigram probabilities: bigram_prob[prev_id][next_id]
        self.unigram_count = {}
        self.bigram_prob = defaultdict(dict)

        # Vocabulary size (V) and total token count (N)
        self.unique_words = 0
        self.total_words = 0

        # Interpolation weights (same formula as BigramTester)
        self.lambda3 = 0.000001
        self.lambda2 = 0.01 - self.lambda3
        self.lambda1 = 0.99

    def read_model(self, filename):
        """
        Reads the contents of the language model file into the data structures.

        :param filename: Path to the language model file.
        :return: True if the file was loaded successfully, False otherwise.
        """
        try:
            with open(filename, "r", encoding="utf-8") as f:
                header = f.readline().strip().split(" ")
                self.unique_words, self.total_words = map(int, header)

                # Read unigram entries: <id> <word> <count>
                for _ in range(self.unique_words):
                    index_str, word, frequency_str = f.readline().strip().split(" ")
                    index = int(index_str)
                    frequency = int(frequency_str)

                    self.index[word] = index
                    self.word[index] = word
                    self.unigram_count[index] = frequency

                # Read bigram entries: <prev_id> <next_id> <log_prob> until "-1"
                while True:
                    line = f.readline().strip()
                    if not line or line == "-1":
                        break

                    i_str, j_str, logprob_str = line.split()
                    i = int(i_str)
                    j = int(j_str)
                    self.bigram_prob[i][j] = math.exp(float(logprob_str))

            return True
        except OSError:
            print(f"Couldn't find bigram probabilities file: {filename}")
            return False

    def get_unigram_probability(self, word):
        """Returns P(word) = count(word) / total_words."""
        if word not in self.index or self.total_words == 0:
            return 0.0
        i = self.index[word]
        return self.unigram_count[i] / self.total_words

    def get_bigram_probability(self, prev_word, word):
        """Returns P(word | prev_word) if that bigram was seen during training."""
        if prev_word not in self.index or word not in self.index:
            return 0.0
        prev_i = self.index[prev_word]
        next_i = self.index[word]
        return self.bigram_prob.get(prev_i, {}).get(next_i, 0.0)

    def compute_probability(self, prev_word, word):
        """
        Combines bigram, unigram, and unknown-word smoothing probabilities:
        P = lambda1 * P(word | prev_word) + lambda2 * P(word) + lambda3
        """
        p_bigram = self.get_bigram_probability(prev_word, word)
        p_unigram = self.get_unigram_probability(word)
        return self.lambda1 * p_bigram + self.lambda2 * p_unigram + self.lambda3

    def _extract_context_word(self, text_so_far):
        """
        Finds the last token in the user's input using the same regex as the
        trainer. Returns '' when the input is empty.
        """
        tokens = re.findall(r"[\w'-]+|[\".,!?;]", text_so_far.lower())
        if not tokens:
            return ""
        return tokens[-1]

    def predict_next_words(self, text_so_far, top_k=5):
        """
        Returns the context token used and the top_k most likely next tokens,
        ranked using both bigram and unigram probabilities.
        """
        if self.unique_words == 0:
            return "", []

        prev_word = self._extract_context_word(text_so_far)
        predictions = []

        for word in self.index:
            p_bigram = self.get_bigram_probability(prev_word, word)
            p_unigram = self.get_unigram_probability(word)
            p_combined = self.lambda1 * p_bigram + self.lambda2 * p_unigram + self.lambda3

            predictions.append(
                WordPrediction(
                    word=word,
                    combined_prob=p_combined,
                    bigram_prob=p_bigram,
                    unigram_prob=p_unigram,
                    used_bigram=p_bigram > 0.0,
                )
            )

        predictions.sort(key=lambda item: item.combined_prob, reverse=True)
        return prev_word, predictions[:top_k]

    def generate(self, w, n=12):
        """
        Generates n tokens starting with w, sampling from the bigram distribution
        (or falling back to a random known token when no bigram exists).
        """
        if self.unique_words == 0:
            return ""

        start_word = w.lower()
        if start_word not in self.index:
            current_index = random.randint(0, self.unique_words - 1)
        else:
            current_index = self.index[start_word]

        generated_words = []

        for _ in range(n):
            generated_words.append(self.word[current_index])

            next_words = self.bigram_prob.get(current_index, {})
            if not next_words:
                current_index = random.randint(0, self.unique_words - 1)
            else:
                word_ids = list(next_words.keys())
                weights = list(next_words.values())
                current_index = random.choices(word_ids, weights=weights, k=1)[0]

        return " ".join(generated_words)


def launch_predictor_gui(
    model_file="bigram_model.txt",
    training_file="SMSSpamCollection",
):
    """
    Opens a Tkinter window where the user can type text and get live
    next-word suggestions powered by bigram and unigram probabilities.
    """
    model = Generator()

    if not Path(model_file).exists() and Path(training_file).exists():
        train_model(training_file, model_file)

    if not model.read_model(model_file):
        messagebox.showerror(
            "Model Error",
            f"Could not load '{model_file}'. Run bigram_trainer.py first.",
        )
        return

    if sys.platform == "darwin" and tk.TkVersion < 8.6:
        print(
            "Warning: System Python uses Tk 8.5, which often renders a blank "
            "window on modern macOS.\n"
            "Install Tk for Homebrew Python with: brew install python-tk@3.13\n"
            "Then run: python3 predictor_gui.py"
        )

    root = tk.Tk()
    root.title("Bigram & Unigram Word Predictor")
    root.geometry("680x460")
    root.configure(padx=16, pady=16)

    # Header and model info
    ttk.Label(
        root,
        text="Next-Word Predictor (Bigram + Unigram Model)",
        font=("Helvetica", 15, "bold"),
    ).pack(anchor="w")

    ttk.Label(
        root,
        text=(
            f"Vocabulary: {model.unique_words} unique words | "
            f"Corpus size: {model.total_words} tokens | "
            f"Weights: λ₁={model.lambda1:.2f} (bigram), λ₂={model.lambda2:.4f} (unigram)"
        ),
    ).pack(anchor="w", pady=(2, 12))

    # User input area
    ttk.Label(root, text="Type a message below:", font=("Helvetica", 11, "bold")).pack(
        anchor="w"
    )
    text_box = tk.Text(root, height=4, font=("Helvetica", 12), wrap="word")
    text_box.pack(fill="x", pady=(4, 10))

    # Context indicator
    context_var = tk.StringVar(value="Conditioning on previous token: (none)")
    ttk.Label(root, textvariable=context_var, font=("Helvetica", 10, "italic")).pack(
        anchor="w", pady=(0, 6)
    )

    # Suggestion buttons row
    suggestions_frame = ttk.Frame(root)
    suggestions_frame.pack(fill="x", pady=(0, 12))

    suggestion_buttons = []
    for _ in range(5):
        btn = ttk.Button(suggestions_frame, text="...")
        btn.pack(side="left", padx=(0, 8))
        suggestion_buttons.append(btn)

    # Probability breakdown table
    ttk.Label(
        root,
        text="Top 5 Probability Breakdown:",
        font=("Helvetica", 11, "bold"),
    ).pack(anchor="w")

    columns = ("word", "combined", "bigram", "unigram", "method")
    tree = ttk.Treeview(root, columns=columns, show="headings", height=6)
    tree.heading("word", text="Word")
    tree.heading("combined", text="Combined P")
    tree.heading("bigram", text="Bigram P(w|prev)")
    tree.heading("unigram", text="Unigram P(w)")
    tree.heading("method", text="Source")

    tree.column("word", width=110, anchor="w")
    tree.column("combined", width=115, anchor="e")
    tree.column("bigram", width=125, anchor="e")
    tree.column("unigram", width=115, anchor="e")
    tree.column("method", width=150, anchor="center")
    tree.pack(fill="both", expand=True, pady=(4, 10))

    def insert_predicted_word(word):
        current_text = text_box.get("1.0", "end-1c")
        is_punctuation = word in '.,!?;:"'
        if current_text and not is_punctuation and not current_text.endswith((" ", "\n")):
            text_box.insert("end", " ")
        text_box.insert("end", word + " ")
        text_box.focus_set()
        update_predictions()

    def update_predictions(_event=None):
        current_text = text_box.get("1.0", "end-1c")
        prev_word, predictions = model.predict_next_words(current_text, top_k=5)
        label = f"'{prev_word}'" if prev_word else "(none — using unigram)"
        context_var.set(f"Conditioning on previous token: {label}")

        for row_id in tree.get_children():
            tree.delete(row_id)

        for idx, btn in enumerate(suggestion_buttons):
            if idx < len(predictions):
                pred = predictions[idx]
                btn.configure(
                    text=pred.word,
                    state="normal",
                    command=lambda w=pred.word: insert_predicted_word(w),
                )
                source = "Bigram + Unigram" if pred.used_bigram else "Unigram fallback"
                tree.insert(
                    "",
                    "end",
                    values=(
                        pred.word,
                        f"{pred.combined_prob:.5f}",
                        f"{pred.bigram_prob:.5f}",
                        f"{pred.unigram_prob:.5f}",
                        source,
                    ),
                )
            else:
                btn.configure(text="-", state="disabled")

    def generate_sample():
        current_text = text_box.get("1.0", "end-1c")
        start_word = model._extract_context_word(current_text)
        generated = model.generate(start_word, n=10)
        if generated:
            if current_text and not current_text.endswith((" ", "\n")):
                text_box.insert("end", " ")
            text_box.insert("end", generated)
            update_predictions()

    def clear_text():
        text_box.delete("1.0", "end")
        update_predictions()

    # Action buttons
    actions_frame = ttk.Frame(root)
    actions_frame.pack(fill="x")
    ttk.Button(
        actions_frame, text="Generate 10 Words", command=generate_sample
    ).pack(side="left", padx=(0, 8))
    ttk.Button(actions_frame, text="Clear", command=clear_text).pack(side="left")

    text_box.bind("<KeyRelease>", update_predictions)
    update_predictions()
    root.mainloop()


if __name__ == "__main__":
    launch_predictor_gui()
