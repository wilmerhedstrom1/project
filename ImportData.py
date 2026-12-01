import re

# Change range(5) to range(45) to read all enronsent00..enronsent44 files
ENRON_FILES = [f"enronsent/enronsent{i:02d}" for i in range(5)]


class TextDataLoader:
    """
    Loads raw text from Enron files and splits it into tokens/segments
    without tokenizing numbers.
    """

    def __init__(self):
        # Letters only (with optional internal ' or -) and punctuation; no digits
        self.token_pattern = re.compile(r"[a-zA-Z]+(?:['-][a-zA-Z]+)*|[\".,!?;]")

    def load_from_txt(self, filename="enronsent/enronsent00"):
        """Reads an Enron text file as lowercase UTF-8 text."""
        with open(filename, "r", encoding="utf-8", errors="ignore") as f:
            return f.read().lower()

    def tokenize(self, text):
        """Splits text into word and punctuation tokens (no numbers)."""
        return self.token_pattern.findall(text.lower())

    def process_segments(self, filenames=ENRON_FILES):
        """
        Reads one file or a list of Enron files and splits each into separate
        message/paragraph token lists on blank lines.
        """
        if isinstance(filenames, str):
            filenames = [filenames]

        segments = []
        for filename in filenames:
            text = self.load_from_txt(filename)
            for block in re.split(r"\n\s*\n", text):
                block_tokens = self.tokenize(block)
                if block_tokens:
                    segments.append(block_tokens)
        return segments


if __name__ == "__main__":
    loader = TextDataLoader()
    segments = loader.process_segments()

    print(f"Loaded files: {len(ENRON_FILES)}")
    print(f"Loaded segments: {len(segments)}")
    print(f"First segment tokens: {segments[0][:20]}")
