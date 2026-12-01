from pathlib import Path
import sys
import tkinter as tk
from tkinter import ttk, messagebox

from ngram_trainer import train_model
from generator import Generator


def launch_gui(model_file="ngram_model.txt", training_file="enronsent/enronsent00"):
    """
    Opens a simple Tkinter window with a text box and live-updating
    word suggestions as the user types.
    """
    model = Generator()
    # Use the best weights found on validation data
    model.lambda_trigram = 0.50
    model.lambda_bigram = 0.35
    model.lambda_unigram = 0.15

    if not Path(model_file).exists() and Path(training_file).exists():
        train_model(training_file, model_file)

    if not model.read_model(model_file):
        messagebox.showerror(
            "Model Error",
            f"Could not load '{model_file}'. Run ngram_trainer.py first.",
        )
        return

    if sys.platform == "darwin" and tk.TkVersion < 8.6:
        print(
            "Warning: System Python uses Tk 8.5, which renders a blank window on modern macOS.\n"
            "Run instead with: /opt/homebrew/bin/python3.13 gui.py"
        )

    root = tk.Tk()
    root.title("Next-Word & Autofill Predictor")
    root.geometry("560x260")
    root.configure(padx=16, pady=16)

    ttk.Label(root, text="Type here:", font=("Helvetica", 12, "bold")).pack(anchor="w")

    text_box = tk.Text(root, height=5, font=("Helvetica", 13), wrap="word")
    text_box.pack(fill="both", expand=True, pady=(6, 12))

    ttk.Label(root, text="Suggestions:", font=("Helvetica", 11, "bold")).pack(
        anchor="w"
    )

    buttons_frame = ttk.Frame(root)
    buttons_frame.pack(fill="x", pady=(6, 0))

    suggestion_buttons = []
    for _ in range(5):
        btn = ttk.Button(buttons_frame, text="-")
        btn.pack(side="left", padx=(0, 8))
        suggestion_buttons.append(btn)

    active_prefix = {"value": ""}

    def select_word(word):
        prefix = active_prefix["value"]
        if prefix:
            text_box.delete(f"end-{len(prefix) + 1}c", "end-1c")
        else:
            current = text_box.get("1.0", "end-1c")
            is_punctuation = word in '.,!?;:"'
            if current and not is_punctuation and not current.endswith((" ", "\n")):
                text_box.insert("end", " ")

        text_box.insert("end", word + " ")
        text_box.focus_set()
        update_suggestions()

    def update_suggestions(_event=None):
        current = text_box.get("1.0", "end-1c")
        (prefix, _, _), predictions = model.predict_next_words(current, top_k=5)
        active_prefix["value"] = prefix

        for idx, btn in enumerate(suggestion_buttons):
            if idx < len(predictions):
                pred = predictions[idx]
                word = pred["word"]
                prob_pct = pred["combined"] * 100
                btn.configure(
                    text=f"{word} ({prob_pct:.1f}%)",
                    state="normal",
                    command=lambda w=word: select_word(w),
                )
            else:
                btn.configure(text="-", state="disabled")

    text_box.bind("<KeyRelease>", update_suggestions)
    text_box.focus_set()
    update_suggestions()
    root.mainloop()


if __name__ == "__main__":
    launch_gui()
