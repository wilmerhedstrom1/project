import re


class TextDataLoader:
    """
    Loads raw text from a .txt file (or SMSSpamCollection) and tokenizes it
    the same way as BigramTrainer and BigramTester.
    """

    def __init__(self):
        # Match words (including apostrophes/hyphens) and punctuation tokens
        self.token_pattern = re.compile(r"[\w'-]+|[\".,!?;]")
        self.tokens = []

    def load_from_txt(self, filename):
        """Reads a .txt file as lowercase UTF-8 text."""
        with open(filename, "r", encoding="utf-8") as f:
            return f.read().lower()

    def load_sms_collection(self, filename, keep_label=None):
        """
        Reads an SMSSpamCollection file where each line has '<label>\\t<message>'.
        Strips the 'ham'/'spam' tags so they are not included in the text.
        Optionally set keep_label='ham' to only keep non-spam messages.
        """
        messages = []
        with open(filename, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or "\t" not in line:
                    continue

                label, message = line.split("\t", 1)
                if keep_label and label != keep_label:
                    continue
                messages.append(message.lower())

        return "\n".join(messages)

    def tokenize(self, text):
        """Splits text into word and punctuation tokens."""
        return self.token_pattern.findall(text.lower())

    def process_files(self, filename):
        """Reads a .txt file and stores/returns its list of tokens."""
        text = self.load_from_txt(filename)
        self.tokens = self.tokenize(text)
        return self.tokens

    def process_sms_file(self, filename, keep_label=None):
        """Reads SMSSpamCollection without the ham/spam tags and tokenizes it."""
        text = self.load_sms_collection(filename, keep_label=keep_label)
        self.tokens = self.tokenize(text)
        return self.tokens


if __name__ == "__main__":
    loader = TextDataLoader()
    tokens = loader.process_sms_file("SMSSpamCollection")

    print(f"Loaded tokens: {len(tokens)}")
    print(f"First 20 tokens: {tokens[:20]}")
