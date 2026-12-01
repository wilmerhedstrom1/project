import tkinter as tk
from tkinter import ttk

from predictor import load_predictor


def launch_gui():
    """
    Pure Tkinter frontend: displays a text field and 5 live-updating
    suggestion buttons powered by predictor.py.
    """
    predictor = load_predictor("ngram_model.txt")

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

    def select_word(word):
        current = text_box.get("1.0", "end-1c")
        updated = predictor.apply_suggestion(current, word)
        text_box.delete("1.0", "end")
        text_box.insert("1.0", updated)
        text_box.focus_set()
        update_suggestions()

    def update_suggestions(_event=None):
        current = text_box.get("1.0", "end-1c")
        _, predictions = predictor.predict_next_words(current, top_k=5)

        for idx, btn in enumerate(suggestion_buttons):
            if idx < len(predictions):
                word = predictions[idx]["word"]
                prob_pct = predictions[idx]["combined"] * 100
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
