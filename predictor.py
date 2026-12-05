from collections import defaultdict
import codecs
import math
import re


MODEL_FILE = "ngram_model.txt"
PUNCTUATION = '.,!?;:"'
# Vikter för trigram, bigram och unigram
INTERPOLATION_WEIGHTS = (0.50, 0.35, 0.15)


class WordPredictor:
    """
    Backend for next-word prediction and prefix autofill.
    """

    def __init__(self):
        # källa från föreläsning
        self.index = {}
        self.unigram_count = {}
        self.bigram_prob = defaultdict(dict)
        self.trigram_prob = defaultdict(dict)

        self.unique_words = 0
        self.total_words = 0

        # ai hjälp med regex filtret
        self.token_pattern = re.compile(r"[a-zA-Z]+(?:['-][a-zA-Z]+)*|[\".,!?;]")

    def read_model(self, filename=MODEL_FILE):
        """Reads the trained n-gram model file into memory."""
        try:
            with codecs.open(filename, 'r', 'utf-8') as f:
                # Första raden, unique_words och total_word likt i labben
                self.unique_words, self.total_words = map(int, f.readline().strip().split(' '))

                # unigram
                for _ in range(self.unique_words):
                    index, word, frequency = f.readline().strip().split(' ')
                    index = int(index)
                    frequency = int(frequency)

                    self.index[word] = index
                    self.unigram_count[index] = frequency
                # bigram
                while True:
                    rad = f.readline().strip()
                    if not rad or rad == "-1":
                        break
                    i, j, logprob = rad.split()
                    i = int(i)
                    j = int(j)
                    prob = math.exp(float(logprob))

                    self.bigram_prob[i][j] = prob

                # Tillagt data för trigram
                while True:
                    rad = f.readline().strip()
                    if not rad or rad == "-1":
                        break
                    i, j, k, logprob = rad.split()
                    i = int(i)
                    j = int(j)
                    k = int(k)
                    prob = math.exp(float(logprob))

                    self.trigram_prob[(i, j)][k] = prob

                return True

        except IOError:
            return False

    def interpolation_score(self, prev_prev_word, prev_word, word, weights=INTERPOLATION_WEIGHTS):
        """
        Linjär interpolation av trigram, bigram och unigram:
          poäng = lambda_tri * P(w|w1,w2) + lambda_bi * P(w|w2) + lambda_uni * P(w)

        Bygger direkt på linjärinterpolationen i compute_entropy_cumulatively()
        från BigramTester.py, men utökad med ett steg extra för trigram.
        """

        # base values
        p_unigram = 0.0
        p_bigram = 0.0
        p_trigram = 0.0

        # från labb + trigram
        # Bara kända ord i self.index kan ha unigram-, bigram- och trigramsannolikheter (som i BigramTester.py)
        if word in self.index:
            i = self.index[word]
            p_unigram = self.unigram_count[i] / self.total_words

            # Bigram kräver att föregående ord också finns i modellen (samma uppslagning som i BigramTester.py)
            if prev_word in self.index:
                prev_index = self.index[prev_word]
                if prev_index in self.bigram_prob:
                    next_words_bi = self.bigram_prob[prev_index]
                    if i in next_words_bi:
                        p_bigram = next_words_bi[i]

                # Trigram (utökning av samma mönster): kräver att båda föregående orden finns
                if prev_prev_word in self.index:
                    prev_prev_index = self.index[prev_prev_word]
                    pair = (prev_prev_index, prev_index)
                    if pair in self.trigram_prob:
                        next_words_tri = self.trigram_prob[pair]
                        if i in next_words_tri:
                            p_trigram = next_words_tri[i]

        lambda_tri, lambda_bi, lambda_uni = weights
        score = (
            lambda_tri * p_trigram
            + lambda_bi * p_bigram
            + lambda_uni * p_unigram
        )
        return score


    def extract_context(self, text_so_far):
        """Extracts (prefix, prev1, prev2) from what the user has typed."""
        lowered = text_so_far.lower()
        tokens = self.token_pattern.findall(lowered) # find all regex, hittar alla som fölljer token pattern

        # nollställ prefix till tom för varje ny token
        prefix = ""

        # om texten slutar midword, så är det en autofill. Poppa senaste token och fyll prefix.
        if lowered and tokens and lowered[-1].isalpha():
            prefix = tokens.pop()

        # Om det finns minst ett ett ord i tokens, så är prev sista token, annars tom
        prev_word = tokens[-1] if len(tokens) >= 1 else ""

        # Om det finns minst två ord i tokens, så är prev_prev den 2 andra sista token, annars tom
        prev_prev = tokens[-2] if len(tokens) >= 2 else ""

        return prefix, prev_prev, prev_word

    def predict_next_words(self, text_so_far, top_k=5, *, weights=INTERPOLATION_WEIGHTS):
        """Returns the top_k word suggestions for the GUI."""
        if top_k <= 0:
            return []

        prefix, prev_prev, prev_word = self.extract_context(text_so_far)

        # Spara varje kandidat som en enkel lista: [poäng, unigram, ord]
        candidates = []
        for word, word_id in self.index.items():

            # om ordet är ett skiljetecken skippar vi de
            if word in PUNCTUATION:
                continue

            # om prefix inte är tom, så ska vi göra en autofill
            if prefix != "":
                # om ordet inte börjar med prefixet så skippar vi också det
                if not word.startswith(prefix):
                    continue

            # Alla ord som överlevde hit får en score
            score = self.interpolation_score(prev_prev, prev_word, word, weights)
            uni = self.unigram_count[word_id] / self.total_words
            candidates.append([score, uni, word])

        # Sorterar på första indexet i [score, uni, word] med störst först
        candidates.sort(reverse=True)

        # Plocka ut topp_k och lägg i formatet som GUI:t vill ha
        top_results = []
        for score, uni, word in candidates[:top_k]: # ta ut det 5 första
            top_results.append({
                "word": word,
                "combined": score,
                "unigram": uni
            })

        return top_results


    def apply_suggestion(self, current_text, word):
        """Byter ut ett påbörjat ord (eller lägger till ett nytt) i texten."""
        prefix, prev_prev, prev_word = self.extract_context(current_text)

        # Fall 1: Vi är mitt i ett ord, ta bort de halvfärdiga bokstäverna
        if prefix != "":
            cutoff = len(current_text) - len(prefix)
            base_text = current_text[:cutoff]
            new_text = base_text + word + " "

        # Fall 2: Inget påbörjat ord -> vi lägger till hela ordet på slutet
        else:
            needs_space_before = False
            if current_text != "":
                last_char = current_text[-1]
                if last_char != " " and last_char != "\n" and word not in PUNCTUATION:
                    needs_space_before = True

            if needs_space_before:
                new_text = current_text + " " + word + " "
            else:
                new_text = current_text + word + " "

        return new_text



def load_predictor(filename=MODEL_FILE):
    """Loads and returns a ready-to-use WordPredictor for the GUI."""
    predictor = WordPredictor()
    if not predictor.read_model(filename):
        raise FileNotFoundError(f"Kunde inte läsa n-grammodellen: {filename}")
    return predictor
