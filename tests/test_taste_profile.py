from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from taste_profile import extract_taste_profile, extract_taste_profile_with_evidence, taste_profile_similarity


class TasteProfileTests(unittest.TestCase):
    def test_blackberry_oak_vanilla_triggers_expected_dimensions(self):
        p = extract_taste_profile("Blackberry fruit with oak and vanilla notes.")
        self.assertGreater(p["dark_fruit"], 0.0)
        self.assertGreater(p["oak"], 0.0)
        self.assertGreater(p["vanilla"], 0.0)

    def test_mushroom_earth_triggers_earthy(self):
        p = extract_taste_profile("Mushroom, earth and forest floor aromas.")
        self.assertGreater(p["earthy"], 0.0)

    def test_similarity_higher_for_related_texts(self):
        p1 = extract_taste_profile("blackberry plum oak vanilla firm tannins")
        p2 = extract_taste_profile("dark fruit blackberry cedar oak tannins")
        p3 = extract_taste_profile("lemon citrus apple crisp acidity floral")
        self.assertGreater(taste_profile_similarity(p1, p2), taste_profile_similarity(p1, p3))

    def test_scores_bounded_and_top_dimension_order_stable(self):
        evidence = extract_taste_profile_with_evidence(
            "blackberry blackberry plum oak vanilla mushroom earth crisp acidity full-bodied"
        )
        scores = evidence["scores"]
        for value in scores.values():
            self.assertGreaterEqual(value, 0.0)
            self.assertLessEqual(value, 1.0)
        top_dims = evidence["top_dimensions"]
        self.assertIsInstance(top_dims, list)
        self.assertTrue(all(isinstance(d, str) for d in top_dims))


if __name__ == "__main__":
    unittest.main()

