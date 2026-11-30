from pathlib import Path
import re


class TextDataLoader:
    """
    Loads raw text from text files or folders (e.g. enronsent) and tokenizes it
    identically to BigramTrainer and BigramTester.
    """

    def __init__(self):
        # Match words (including apostrophes/hyphens) and punctuation tokens
        self.token_pattern = re.compile(r"[\w'-]+|[\".,!?;]")
        self.tokens = []

    def load_from_txt(self, filename):
        """Reads a text file as lowercase UTF-8 text."""
        with open(filename, "r", encoding="utf-8", errors="ignore") as f:
            return f.read().lower()

    def tokenize(self, text):
        """Splits text into word and punctuation tokens."""
        return self.token_pattern.findall(text.lower())

    def process_files(self, path): # ändra denna att bara fungera för enron filerna sen
        """
        Reads a single file or all files in a folder and stores/returns its
        tokens.
        """
        path_obj = Path(path)
        if path_obj.is_dir():
            file_paths = sorted(
                [p for p in path_obj.iterdir() if p.is_file() and not p.name.startswith(".")]
            )
            all_text_parts = []
            for file_path in file_paths:
                all_text_parts.append(self.load_from_txt(str(file_path)))
            text = "\n".join(all_text_parts)
        else:
            text = self.load_from_txt(str(path_obj))

        self.tokens = self.tokenize(text)
        return self.tokens


if __name__ == "__main__":
    loader = TextDataLoader()
    tokens = loader.process_files("enronsent/enronsent00")

    print(f"Loaded tokens: {len(tokens)}")
    print(f"First 20 tokens: {tokens[:20]}")
