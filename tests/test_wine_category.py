from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from wine_category import (
    classify_wine_category,
    classify_wine_with_overrides,
    classify_wine_with_source,
    clear_category_overrides_cache,
)


class WineCategoryTests(unittest.TestCase):
    def setUp(self):
        self.override_path = ROOT / "outputs" / "category_overrides.csv"
        self._override_backup = self.override_path.read_text(encoding="utf-8") if self.override_path.exists() else None
        clear_category_overrides_cache()

    def tearDown(self):
        if self._override_backup is None:
            if self.override_path.exists():
                self.override_path.unlink()
        else:
            self.override_path.parent.mkdir(parents=True, exist_ok=True)
            self.override_path.write_text(self._override_backup, encoding="utf-8")
        clear_category_overrides_cache()

    def test_red_wine_classification(self):
        self.assertEqual(
            classify_wine_category(variety="Cabernet Sauvignon", title="Estate Cab", description="dark fruit and tannins"),
            "red",
        )

    def test_white_wine_classification(self):
        self.assertEqual(
            classify_wine_category(variety="Sauvignon Blanc", title="Marlborough Sauvignon Blanc", description="lime and grass"),
            "white",
        )

    def test_sparkling_priority(self):
        self.assertEqual(
            classify_wine_category(variety="Sparkling Blend", title="Brut Champagne", description="citrus and brioche"),
            "sparkling/champagne",
        )

    def test_rose(self):
        self.assertEqual(classify_wine_category(variety="Rosé", title="", description="strawberry"), "rose")

    def test_fortified(self):
        self.assertEqual(classify_wine_category(variety="Port", title="Ruby Port", description="sweet"), "fortified")

    def test_bordeaux_style_blend_without_red_word(self):
        self.assertEqual(
            classify_wine_category(
                variety="Blend",
                title="Bordeaux-style Blend",
                description="cassis plum licorice oak spice",
            ),
            "red",
        )

    def test_generic_blend_red_cues(self):
        self.assertEqual(
            classify_wine_category(
                variety="Blend",
                title="Modern Fruit-forward Red",
                description="blackberry jam chocolate vanilla sweet spice soft tannins",
            ),
            "red",
        )

    def test_override_applied_by_title_variety(self):
        self.override_path.parent.mkdir(parents=True, exist_ok=True)
        self.override_path.write_text(
            "wine_id,title,variety,predicted_category,source,model,reason,raw_output\n"
            ",Mystery Cuvée,Blend,white,ollama,test,,\n",
            encoding="utf-8",
        )
        clear_category_overrides_cache()
        self.assertEqual(
            classify_wine_with_overrides(
                title="Mystery Cuvée",
                variety="Blend",
                description="dark fruit tannins spice",  # heuristic would likely infer red; override should win
            ),
            "white",
        )
        category, source = classify_wine_with_source(
            title="Mystery Cuvée",
            variety="Blend",
            description="dark fruit tannins spice",
        )
        self.assertEqual(category, "white")
        self.assertEqual(source, "override")


if __name__ == "__main__":
    unittest.main()
