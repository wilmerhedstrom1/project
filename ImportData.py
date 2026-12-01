from pathlib import Path
import re


class TextDataLoader:
    """
    Loads raw text from Enron Sent files (e.g. 'enronsent/enronsent00' or the
    'enronsent' directory) and tokenizes text into word and punctuation tokens.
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

    def _resolve_enron_files(self, path):
        """
        Returns a sorted list of Enron corpus files from a file path or folder.
        Skips README.txt and hidden files like .DS_Store when given a folder.
        """
        path_obj = Path(path)
        if path_obj.is_dir():
            return sorted(
                [
                    p
                    for p in path_obj.iterdir()
                    if p.is_file() and p.name.startswith("enronsent")
                ]
            )
        return [path_obj]

    def process_files(self, path):
        """
        Reads an Enron file (or all enronsent* files in a folder) and returns
        a flat list of tokens.
        """
        file_paths = self._resolve_enron_files(path)
        all_tokens = []
        for file_path in file_paths:
            text = self.load_from_txt(str(file_path))
            all_tokens.extend(self.tokenize(text))

        self.tokens = all_tokens
        return self.tokens

    def process_segments(self, path):
        """
        Reads Enron file(s) and splits them into separate message/paragraph
        token lists on blank lines so boundaries between messages stay clean.
        """
        file_paths = self._resolve_enron_files(path)
        segments = []

        for file_path in file_paths:
            text = self.load_from_txt(str(file_path))
            raw_blocks = re.split(r"\n\s*\n", text)
            for block in raw_blocks:
                block_tokens = self.tokenize(block)
                if block_tokens:
                    segments.append(block_tokens)

        return segments


if __name__ == "__main__":
    loader = TextDataLoader()
    segments = loader.process_segments("enronsent/enronsent00")

    print(f"Loaded segments: {len(segments)}")
    print(f"Total tokens: {sum(len(s) for s in segments)}")
    print(f"First segment tokens: {segments[0][:20]}")
