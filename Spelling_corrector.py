from predictor import WordPredictor, MODEL_FILE, PUNCTUATION


class SpellingPredictor:
    """
    Wrapper runt WordPredictor som lägger till stavningskorrigering.

    För korta prefix används vanlig autofill.
    Om ett längre prefix inte matchar början på något ord i vokabulären
    försöker modellen hitta stavningskandidater.

    Stavningskandidater rangordnas med stavningslikhet och kontextpoäng.
    """

    def __init__(
        self,
        model,
        spelling_weight=0.60,
        max_candidates=30,
    ):
        self.model = model
        self.spelling_weight = spelling_weight
        self.context_weight = 1.0 - spelling_weight
        self.max_candidates = max_candidates
        self._vocabulary_tree = {}
        self._max_word_length = 0
        for word in self.model.index:
            if word in PUNCTUATION:
                continue
            self._max_word_length = max(self._max_word_length, len(word))
            node = self._vocabulary_tree
            for letter in word:
                node = node.setdefault(letter, {})
            node[""] = word

    def __getattr__(self, name):
        """
        Skickar vidare andra anrop, exempelvis extract_context,
        till den vanliga WordPredictor-modellen.
        """
        return getattr(self.model, name)

    @staticmethod
    def levenshtein_distance(word1, word2):
        """Beräknar antal insättningar, borttagningar och byten."""
        if word1 == word2:
            return 0

        if len(word1) < len(word2):
            word1, word2 = word2, word1

        previous_row = list(range(len(word2) + 1))

        for i, char1 in enumerate(word1, start=1):
            current_row = [i]

            for j, char2 in enumerate(word2, start=1):
                insertions = current_row[j - 1] + 1
                deletions = previous_row[j] + 1
                substitutions = previous_row[j - 1] + (char1 != char2)

                current_row.append(
                    min(insertions, deletions, substitutions)
                )

            previous_row = current_row

        return previous_row[-1]

    def _max_edit_distance(self, word):
        """Tillåter lite större avstånd för längre prefix."""
        if len(word) <= 4:
            return 1

        return 2

    def _find_candidates(self, prefix):
        """
        Hittar ord vars början liknar det inskrivna prefixet.

        Jämför prefixet med början av kandidatordet, inte med hela ordet.
        """
        prefix = prefix.lower()
        max_distance = self._max_edit_distance(prefix)
        min_length = max(1, len(prefix) - max_distance)
        if min_length > self._max_word_length:
            return []

        max_length = len(prefix) + max_distance
        candidates = []

        def collect_words(node, distance):
            pending = [node]
            while pending:
                for letter, child in pending.pop().items():
                    if letter:
                        pending.append(child)
                    else:
                        candidates.append((child, distance))

        def search(node, previous_row, depth, best_distance):
            # Ordbokens gemensamma prefix delar samma Levenshtein-beräkning.
            if depth >= min_length:
                best_distance = min(best_distance, previous_row[-1])

            # Ett lägsta radvärde över gränsen innebär att längre prefix
            # inte kan ge en ny träff. Behåll eventuella kortare träffar.
            if depth == max_length or min(previous_row) > max_distance:
                if best_distance <= max_distance:
                    collect_words(node, best_distance)
                return

            for letter, child in node.items():
                if not letter:
                    if best_distance <= max_distance:
                        candidates.append((child, best_distance))
                    continue
                row = [depth + 1]
                for column, typed_letter in enumerate(prefix, start=1):
                    row.append(min(
                        previous_row[column] + 1,
                        row[-1] + 1,
                        previous_row[column - 1] + (letter != typed_letter),
                    ))
                search(child, row, depth + 1, best_distance)

        search(self._vocabulary_tree, list(range(len(prefix) + 1)), 0, max_distance + 1)

        # När flera ord är lika nära stavningsmässigt sorteras de
        # alfabetiskt. Rangordningen görs senare med kontextpoängen.
        candidates.sort(key=lambda item: (item[1], item[0]))

        return candidates[:self.max_candidates]

    def _rank_candidates(
        self,
        candidates,
        misspelled_word,
        prev_prev_word,
        prev_word,
    ):
        """Väger samman stavningslikhet och n-grammens kontextpoäng."""
        if not candidates:
            return []

        context_scores = []

        for candidate, distance in candidates:
            context_score = self.model.probability(
                prev_prev_word,
                prev_word,
                candidate
            )

            context_scores.append(context_score)

        max_context_score = max(context_scores) if context_scores else 0.0

        ranked = []

        for (candidate, distance), context_score in zip(
            candidates,
            context_scores
        ):
            # Jämför prefixet med motsvarande början av kandidatordet.
            candidate_prefix = candidate[:len(misspelled_word)]

            denominator = max(
                len(misspelled_word),
                len(candidate_prefix),
                1
            )

            spelling_score = 1.0 - distance / denominator

            # Normalisera kontextpoängen inom kandidatlistan.
            if max_context_score > 0:
                normalized_context = context_score / max_context_score
            else:
                normalized_context = 0.0

            combined_score = (
                self.spelling_weight * spelling_score
                + self.context_weight * normalized_context
            )

            word_id = self.model.index[candidate]

            unigram_score = (
                self.model.unigram_count[word_id]
                / self.model.total_words
            )

            ranked.append({
                "word": candidate,
                "combined": combined_score,
                "unigram": unigram_score,
                "spelling_score": spelling_score,
                "context_score": normalized_context,
                "edit_distance": distance,
            })

        ranked.sort(
            key=lambda item: (
                item["combined"],
                item["unigram"],
                item["word"],
            ),
            reverse=True
        )

        return ranked

    def predict_next_words(self, text_so_far, top_k=5):
        """
        Använder vanlig autofill för korrekta prefix.

        Om ett prefix med minst fyra bokstäver inte matchar början
        på något ord i vokabulären försöker modellen korrigera det.
        """
        if top_k <= 0:
            return []

        normal_predictions = self.model.predict_next_words(
            text_so_far,
            top_k=top_k
        )
        return self.complete_predictions(text_so_far, normal_predictions, top_k)

    def complete_predictions(self, text_so_far, normal_predictions, top_k=5):
        """Återanvänder vanliga förslag och söker rättningar vid en tom lista."""
        if normal_predictions:
            return normal_predictions

        prefix, prev_prev_word, prev_word = self.model.extract_context(text_so_far)
        if len(prefix) < 4:
            return normal_predictions

        # Inga direkta prefixträffar: försök hitta stavningskandidater.
        spelling_candidates = self._find_candidates(prefix)

        if not spelling_candidates:
            return normal_predictions

        # Rangordna kandidater med stavningslikhet och kontext.
        ranked_candidates = self._rank_candidates(
            spelling_candidates,
            prefix,
            prev_prev_word,
            prev_word
        )

        return ranked_candidates[:top_k]


def load_spelling_predictor():
    """Laddar n-grammodellen och returnerar en prediktor med stavningskontroll."""
    model = WordPredictor()

    loaded = model.read_model(MODEL_FILE)

    if not loaded:
        raise FileNotFoundError(
            f"Kunde inte läsa n-grammodellen: {MODEL_FILE}"
        )

    return SpellingPredictor(model)
