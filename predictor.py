from collections import defaultdict
import math
import re

# Hardcoded settings (change these values to test different setups)
MODEL_FILE = "ngram_model.txt"
LAMBDA_TRIGRAM = 0.50
LAMBDA_BIGRAM = 0.35
LAMBDA_UNIGRAM = 0.15
LAMBDA_UNKNOWN = 0.000001
LAPLACE_K = 1.0
PUNCTUATION = '.,!?;:"'



class WordPredictor:
    """
    Backend for next-word prediction and prefix autofill.
    """

    def __init__(self):
        self.index = {}
        self.word = {}
        self.unigram_count = {}
        self.bigram_count = defaultdict(dict)
        self.bigram_prob = defaultdict(dict)
        self.trigram_count = defaultdict(dict)
        self.trigram_prob = defaultdict(dict)

        self.unique_words = 0
        self.total_words = 0

        # Default scoring method: interpolation_probability or laplace_probability
        self.prob_fn = self.interpolation_probability
        self.token_pattern = re.compile(r"[a-zA-Z]+(?:['-][a-zA-Z]+)*|[\".,!?;]")

    def read_model(self, filename=MODEL_FILE):
        """Reads the trained n-gram model file into memory."""
        with open(filename, 'r', encoding='utf-8') as f:
            unique_words, total_words = f.readline().strip().split(' ')
            self.unique_words = int(unique_words)
            self.total_words = int(total_words)

            # index, ord, frequency
            for _ in range(self.unique_words):
                index, word, frequency = f.readline().strip().split(' ')
                index = int(index)
                frequency = int(frequency)

                self.index[word] = index
                self.word[index] = word
                self.unigram_count[index] = frequency

            while True:
                # i, j, logprob
                rad = f.readline().strip()
                if rad == "-1":
                    break
                i, j, logprob = rad.split()
                i = int(i)
                j = int(j)
                prob = math.exp(float(logprob))

                self.bigram_prob[i][j] = prob
                self.bigram_count[i][j] = round(prob * self.unigram_count[i])

            while True:
                # i, j, k, logprob
                rad = f.readline().strip()
                if not rad or rad == "-1":
                    break
                i, j, k, logprob = rad.split()
                i = int(i)
                j = int(j)
                k = int(k)
                prob = math.exp(float(logprob))

                self.trigram_prob[(i, j)][k] = prob
                self.trigram_count[(i, j)][k] = round(prob * self.bigram_count[i][j])

            return True

    def interpolation_probability(self, prev_prev_word, prev_word, word):
        """
        Linear interpolation of trigram, bigram, and unigram probabilities:
          P = lambda_tri * P(w|w1,w2) + lambda_bi * P(w|w2) + lambda_uni * P(w) + lambda_unk
        """

        # base values
        p_uni = 0.0
        p_bi = 0.0
        p_tri = 0.0

        if word in self.index:
            word_id = self.index[word]
            p_uni = self.unigram_count[word_id] / self.total_words

            if prev_word in self.index:
                prev_id = self.index[prev_word]
                p_bi = self.bigram_prob[prev_id].get(word_id, 0.0)

            if prev_prev_word in self.index and prev_word in self.index:
                pair = (self.index[prev_prev_word], self.index[prev_word])
                p_tri = self.trigram_prob[pair].get(word_id, 0.0)

        return LAMBDA_TRIGRAM * p_tri + LAMBDA_BIGRAM * p_bi + LAMBDA_UNIGRAM * p_uni + LAMBDA_UNKNOWN

    def laplace_probability(self, prev_prev_word, prev_word, word):
        """
        Laplace / Add-k smoothed trigram probability:
          P(w | w1, w2) = (count(w1, w2, w) + k) / (count(w1, w2) + k * (V + 1))
        """

        # if we have selelced laplace probability
        word_id = self.index.get(word, -1)
        c_bi = 0
        c_tri = 0

        if prev_prev_word in self.index and prev_word in self.index:
            p1 = self.index[prev_prev_word]
            p2 = self.index[prev_word]
            c_bi = self.bigram_count[p1].get(p2, 0)
            c_tri = self.trigram_count.get((p1, p2), {}).get(word_id, 0)

        return (c_tri + LAPLACE_K) / (c_bi + LAPLACE_K * (self.unique_words + 1))






    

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

    def predict_next_words(self, text_so_far, top_k=5, prob_fn=None):
        """Returns the top_k word suggestions for the GUI."""
        if prob_fn is None:
            prob_fn = self.prob_fn

        prefix, prev_prev, prev_word = self.extract_context(text_so_far)

        # Spara varje kandidat som en enkel lista: [poäng, unigram, ord]
        candidates = []
        for word, word_id in self.index.items():

            # om prefix inte är tom, så ska vi göra en autofill
            if prefix != "":
                # om ordet är ett skiljetecken skippar vi de
                if word in PUNCTUATION:
                    continue
                # om ordet inte börjar med prefixet så skippar vi också det
                if not word.startswith(prefix):
                    continue
            
            # Alla ord som överlevde hit får en score
            score = prob_fn(prev_prev, prev_word, word)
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



def load_predictor():
    """Loads and returns a ready-to-use WordPredictor for the GUI."""
    predictor = WordPredictor()
    predictor.read_model(MODEL_FILE)
    return predictor
