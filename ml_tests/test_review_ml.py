import json
import tempfile
import unittest
import importlib.util

if any(importlib.util.find_spec(pkg) is None for pkg in ('numpy', 'pandas', 'sklearn', 'joblib')):
    raise unittest.SkipTest('Install requirements-ml.txt for optional ML tests')
from pathlib import Path
from review_ml import ROOT, dataset, features, predict, train

class ReviewMLTest(unittest.TestCase):
    def test_grouped_training_and_prediction(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            paths = [ROOT/"examples/v1.json", ROOT/"examples/v2.json"]
            report = train(paths, out)
            self.assertEqual(report["rows"], 48)
            for fold in report["folds"]:
                self.assertFalse(set(fold["train_tasks"]) & set(fold["test_tasks"]))
            task = json.loads((ROOT/"tasks.json").read_text())[0]
            review = json.loads(paths[0].read_text())["reviews"][0]
            public = {k: task[k] for k in ["code", "spec", "language"]}
            self.assertEqual(features(task, review), features(public, review))
            self.assertTrue(0 <= predict(public, review, out)["logistic_risk_score"] <= 1)
            self.assertTrue((out/"oof_predictions.csv").exists())

if __name__ == "__main__":
    unittest.main()

class SemanticTest(unittest.TestCase):
    def test_cosine_rank_preserves_original_line_numbers(self):
        import numpy as np
        from semantic_evidence import rank_lines
        class Encoder:
            def encode(self, texts, **kwargs):
                return np.array([[1.,0.] if "zero" in t else [0.,1.] for t in texts])
        self.assertEqual(rank_lines("pass\n\nreturn zero", "zero", Encoder(), 1)[0]["line"], 3)

class DeepTest(unittest.TestCase):
    @unittest.skipUnless(__import__("importlib.util").util.find_spec("torch"), "optional PyTorch")
    def test_pytorch_training_and_reload(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            paths = [ROOT/"examples/v1.json", ROOT/"examples/v2.json"]
            report = train(paths, out, deep=True)
            self.assertIn("neural", report["metrics"])
            task = json.loads((ROOT/"tasks.json").read_text())[0]
            review = json.loads(paths[0].read_text())["reviews"][0]
            self.assertTrue(0 <= predict(task,review,out,deep=True)["neural_risk_score"] <= 1)
