from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from customer_profile import build_customer_vectors, purchased_wine_sets
from embed import cosine_similarity, encode_wines
from preprocess import load_wine_dataset
from recommend import batch_recommend
from simulate import simulate_purchases


class MvpPipelineTests(unittest.TestCase):
    def test_end_to_end_recommendations_exist(self):
        wines = load_wine_dataset(ROOT / "data" / "sample_wine_reviews.csv")
        wine_vectors, _ = encode_wines(wines)
        purchases = simulate_purchases(wines, num_customers=6, min_orders=4, max_orders=5, seed=7)
        customer_vectors = build_customer_vectors(purchases, wine_vectors)
        recs = batch_recommend(customer_vectors, wine_vectors, purchased_wine_sets(purchases), top_n=3)

        self.assertTrue(wines)
        self.assertTrue(wine_vectors)
        self.assertTrue(customer_vectors)
        self.assertTrue(recs)

    def test_cosine_similarity_self_is_oneish(self):
        wines = load_wine_dataset(ROOT / "data" / "sample_wine_reviews.csv")
        wine_vectors, _ = encode_wines(wines)
        any_vec = next(iter(wine_vectors.values()))
        self.assertAlmostEqual(cosine_similarity(any_vec, any_vec), 1.0, places=6)


if __name__ == "__main__":
    unittest.main()

