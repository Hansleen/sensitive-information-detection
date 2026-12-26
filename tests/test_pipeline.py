import importlib.util
import tempfile
import unittest
from pathlib import Path

from detectionsystem import DataLoader, DataLoadError
from preprocessing import preprocess_dataset

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "data" / "demo_input.csv"


class PipelineTests(unittest.TestCase):
    def test_demo_loads(self):
        frame = DataLoader(DEMO).load()
        self.assertEqual(len(frame), 6)
        self.assertEqual(list(frame.columns), ["line_number", "text"])

    def test_missing_columns_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "bad.csv"
            p.write_text("wrong,value\n1,hello\n", encoding="utf-8")
            with self.assertRaises(DataLoadError):
                DataLoader(p).load()

    def test_preprocessing_keeps_text_and_normalized_text(self):
        raw = DataLoader(DEMO).load()
        cleaned, _ = preprocess_dataset(raw)
        self.assertEqual(len(cleaned), 6)
        self.assertIn("text", cleaned.columns)
        self.assertIn("normalized_text", cleaned.columns)

    @unittest.skipUnless(
        all(importlib.util.find_spec(m) is not None
            for m in ("spacy", "en_core_web_sm", "rapidfuzz", "matplotlib")),
        "Full NLP dependencies and English spaCy model are required",
    )
    def test_end_to_end_demo(self):
        from main import run_pipeline
        with tempfile.TemporaryDirectory() as tmp:
            result = run_pipeline(input_path=DEMO, output_dir=tmp)
            table = result["structured_df"]
            self.assertIn("EMAIL", set(table["Entity_Type"].dropna()))
            self.assertEqual(table["Line_Number"].nunique(), 6)
            self.assertTrue(all(p.exists() for p in result["export_paths"].values()))


if __name__ == "__main__":
    unittest.main()
