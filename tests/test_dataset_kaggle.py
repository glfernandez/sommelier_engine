from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from src.preprocess import get_dataset_schema, load_wine_dataset
from embed import encode_wines


class KaggleDatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset_path = ROOT / "data" / "wine_reviews.csv"
        if not cls.dataset_path.exists():
            raise unittest.SkipTest("Kaggle dataset not present at data/wine_reviews.csv")

    def test_dataset_schema_has_required_columns(self):
        schema = get_dataset_schema(self.dataset_path)
        resolved = schema["resolved"]
        for key in ["description", "variety", "country", "points"]:
            self.assertTrue(resolved.get(key), f"Missing required logical column: {key}")

    def test_preprocess_uses_large_real_dataset(self):
        wines = load_wine_dataset(self.dataset_path)
        self.assertGreater(len(wines), 50000)
        sample_row = wines[0]
        for key in ["wine_id", "text", "description", "variety", "country"]:
            self.assertIn(key, sample_row)
        self.assertTrue(sample_row["text"].strip())

    def test_embed_shape_on_kaggle_subset(self):
        wines = load_wine_dataset(self.dataset_path)[:1500]
        vectors, idf = encode_wines(wines, min_df=2, max_features=3000)
        self.assertEqual(len(vectors), len(wines))
        self.assertGreater(len(idf), 100)
        any_vec = next(iter(vectors.values()))
        self.assertLessEqual(len(any_vec), len(idf))


if __name__ == "__main__":
    unittest.main()

