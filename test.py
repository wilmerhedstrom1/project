import tempfile
import unittest
from pathlib import Path

from ImportData import TextDataLoader
from bigram_trainer import BigramTrainer, train_model
from predictor_gui import Generator


class LanguageModelTests(unittest.TestCase):
    def test_importer_and_trainer_roundtrip(self):
        loader = TextDataLoader()
        tokens = loader.tokenize("Are you coming? Are you sure!")
        self.assertEqual(
            tokens,
            ["are", "you", "coming", "?", "are", "you", "sure", "!"],
        )

        trainer = BigramTrainer()
        trainer.process_tokens(tokens)

        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = Path(tmpdir) / "model.txt"
            trainer.save_model(str(model_path))

            model = Generator()
            self.assertTrue(model.read_model(str(model_path)))
            self.assertEqual(model.unique_words, 6)
            self.assertEqual(model.total_words, 8)
            self.assertAlmostEqual(model.get_bigram_probability("are", "you"), 1.0)
            self.assertAlmostEqual(model.get_bigram_probability("you", "coming"), 0.5)

    def test_sms_collection_strips_ham_and_spam_tags(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            sms_path = Path(tmpdir) / "SMSSpamCollection"
            sms_path.write_text(
                "ham\tHey there friend!\nspam\tWin a free prize now!\n",
                encoding="utf-8",
            )

            loader = TextDataLoader()
            all_tokens = loader.process_sms_file(str(sms_path))
            self.assertEqual(
                all_tokens,
                ["hey", "there", "friend", "!", "win", "a", "free", "prize", "now", "!"],
            )
            self.assertNotIn("ham", all_tokens)
            self.assertNotIn("spam", all_tokens)

            ham_only_tokens = loader.process_sms_file(str(sms_path), keep_label="ham")
            self.assertEqual(ham_only_tokens, ["hey", "there", "friend", "!"])

    def test_unigram_fallback_for_unknown_word(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = Path(tmpdir) / "model.txt"
            train_model("training_data.txt", str(model_path))

            model = Generator()
            self.assertTrue(model.read_model(str(model_path)))

            # Unknown previous word should still suggest common tokens via unigram prob
            prev_word, preds = model.predict_next_words("zzzzunknownword", top_k=5)
            self.assertEqual(prev_word, "zzzzunknownword")
            self.assertEqual(len(preds), 5)
            self.assertTrue(all(not p.used_bigram for p in preds))
            self.assertTrue(all(p.unigram_prob > 0 for p in preds))

            # Known word should use bigram probabilities
            prev_word, preds = model.predict_next_words("are", top_k=5)
            self.assertEqual(prev_word, "are")
            self.assertEqual(preds[0].word, "you")
            self.assertTrue(preds[0].used_bigram)


if __name__ == "__main__":
    unittest.main()
