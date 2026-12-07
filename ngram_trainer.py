from collections import defaultdict
import math
import re
import codecs

# Träning använder 00–04. evaluate.py använder 05 för validering och 07–09 för test.
ENRON_FILES = [f"enronsent/enronsent{i:02d}" for i in range(5)]

# Projektets tokenmönster: engelska ord som kan ha apostrof eller bindestreck inuti ordet.
TOKEN_PATTERN = re.compile(r"[a-zA-Z]+(?:['-][a-zA-Z]+)*|[\".,!?;]") # chatgpt med formattering för detta

def load_segments(filenames):
    # för varje fil i filnamn, dela upp dess text vid radbyte, annars kommer bigram läsa två olika rader som att dela kontext
    segments = []

    for filename in filenames:
        with codecs.open(filename, "r", "utf-8") as file:
            text = file.read().lower()

        for block in re.split(r"\n\s*\n", text): # AI hjälp med regex
            tokens = TOKEN_PATTERN.findall(block)
            if tokens:
                segments.append(tokens)
    return segments


class NgramTrainer:

    def process_files(self, filenames):
        # Samma ingång som i labben, men projektet skickar en lista med filnamn.
        self.process_segments(load_segments(filenames))

    def process_segments(self, segments):
        # Vid varje segment/rad börjar med tom historik för ngram modellerna
        for segment in segments:
            self.last_index = -1
            self.last_last_index = -1
            for token in segment:
                self.process_token(token)

    def process_token(self, token):
        # Unigram och bigram kommer från labben.
        if token not in self.index:
            self.index[token] = self.unique_words
            self.word[self.unique_words] = token
            self.unique_words += 1

        i = self.index[token]
        # Unigrammet är det aktuella token. Bigrammet består av föregående och aktuellt token.
        self.unigram_count[i] += 1

        # så länge inte start -1, så öka bigram
        if self.last_index != -1:
            self.bigram_count[self.last_index][i] += 1

        # trigram: de två föregående tokenen är kontexten
        # givet (10,11): {0: 2, 1: 4, ...}
        if self.last_last_index != -1 and self.last_index != -1:
            context = (self.last_last_index, self.last_index)
            self.trigram_count[context][i] += 1

        # Flytta farm historiken när alla n-gram för token har räknats ut
        self.last_last_index = self.last_index
        self.last_index = i
        self.total_words += 1

    def stats(self):
        # Från labben: första raden innehåller antalet unika token och det totala antalet token.
        rows_to_print = []
        rows_to_print.append(f"{self.unique_words} {self.total_words}")

        for i in range(self.unique_words):
            rows_to_print.append(f"{i} {self.word[i]} {self.unigram_count[i]}")

        for i in self.bigram_count:
            for j in self.bigram_count[i]:
                log_prob = math.log(self.bigram_count[i][j]) - math.log(self.unigram_count[i])
                rows_to_print.append(f"{i} {j} {log_prob:.15f}")

        # -1 avslutar bigramdelen.
        rows_to_print.append("-1")

        # lägga till trigram delen
        # Logaritmen beräknas på samma sätt med c(i, j) som nämnare.
        for i, j in self.trigram_count:
            bigram_total = self.bigram_count[i][j]
            for k in self.trigram_count[(i, j)]: # givet (i j) vad är sannolikehten för k
                log_prob = math.log(self.trigram_count[(i, j)][k]) - math.log(bigram_total) # delat med bigram kontext
                rows_to_print.append(f"{i} {j} {k} {log_prob:.15f}")

        # En andra markör avslutar trigramdelen som predictor.py läser in.
        rows_to_print.append("-1")
        return rows_to_print

    def __init__(self):
        self.index = {}
        self.word = {}

        # defaultdict ger nya räknare startvärdet noll
        self.unigram_count = defaultdict(int)
        self.bigram_count = defaultdict(lambda: defaultdict(int))

        self.trigram_count = defaultdict(lambda: defaultdict(int))

        # -1 betyder att historiken är tom. 
        self.last_index = -1
        self.last_last_index = -1
        self.unique_words = 0
        self.total_words = 0

    def save_model(self, destination="ngram_model.txt"):
        with codecs.open(destination, "w", "utf-8") as file:
            for row in self.stats():
                file.write(row + "\n")


if __name__ == "__main__":
    # När filen körs direkt tränas modellen och sparas för prediktorn.
    trainer = NgramTrainer()
    trainer.process_files(ENRON_FILES)
    trainer.save_model()
    print("Saved language model to 'ngram_model.txt'.")
