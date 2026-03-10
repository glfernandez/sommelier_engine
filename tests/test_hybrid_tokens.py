from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from src.preprocess import build_text_for_vectorizer, normalize_token_value
from embed import encode_wines_sklearn


class HybridTokenTests(unittest.TestCase):
    def test_normalize_token_value(self):
        self.assertEqual(normalize_token_value("Cabernet Sauvignon"), "cabernet_sauvignon")
        self.assertEqual(normalize_token_value("Napa/Valley, CA"), "napa_valley_ca")

    def test_build_text_for_vectorizer_hybrid_appends_tokens(self):
        wine = {
            "text": "blackberry and oak",
            "variety": "Cabernet Sauvignon",
            "country": "US",
            "province": "California",
            "region_1": "Napa Valley",
        }
        out = build_text_for_vectorizer(wine, repr_mode="hybrid_tokens")
        self.assertIn("VARIETY=cabernet_sauvignon", out)
        self.assertIn("COUNTRY=us", out)
        self.assertIn("REGION=california", out)  # province preferred

    def test_hybrid_repr_changes_vocabulary(self):
        wines = [
            {"wine_id": "1", "text": "oak blackberry tannin", "variety": "Cabernet Sauvignon", "country": "US", "province": "California", "region_1": ""},
            {"wine_id": "2", "text": "oak blackberry tannin", "variety": "Cabernet Sauvignon", "country": "France", "province": "Bordeaux", "region_1": ""},
            {"wine_id": "3", "text": "citrus mineral acid", "variety": "Sauvignon Blanc", "country": "US", "province": "California", "region_1": ""},
            {"wine_id": "4", "text": "citrus mineral acid", "variety": "Sauvignon Blanc", "country": "New Zealand", "province": "Marlborough", "region_1": ""},
            {"wine_id": "5", "text": "berry spice", "variety": "Syrah", "country": "US", "province": "Washington", "region_1": ""},
            {"wine_id": "6", "text": "berry spice", "variety": "Syrah", "country": "France", "province": "Rhone", "region_1": ""},
        ]
        _, text_matrix, text_vec = encode_wines_sklearn(wines, min_df=1, max_features=1000, repr_mode="text_only")
        _, hybrid_matrix, hybrid_vec = encode_wines_sklearn(wines, min_df=1, max_features=1000, repr_mode="hybrid_tokens")
        self.assertEqual(text_matrix.shape[0], hybrid_matrix.shape[0])
        self.assertGreaterEqual(hybrid_matrix.shape[1], text_matrix.shape[1])
        vocab = hybrid_vec.vocabulary_
        self.assertIn("variety", vocab)
        self.assertIn("country", vocab)
        self.assertIn("region", vocab)


if __name__ == "__main__":
    unittest.main()

