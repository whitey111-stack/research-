"""Structural and static verification tests for travel_time_reliability.py."""

from __future__ import annotations

import ast
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
MODULE_PATH = REPO_ROOT / "travel_time_reliability.py"
REQUIREMENTS_PATH = REPO_ROOT / "requirements.txt"


class TravelTimeBenchmarkStructureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.source = MODULE_PATH.read_text(encoding="utf-8")
        cls.tree = ast.parse(cls.source, filename=str(MODULE_PATH))

    def test_expected_model_and_pipeline_classes_exist(self) -> None:
        classes = {
            node.name: node
            for node in self.tree.body
            if isinstance(node, ast.ClassDef)
        }
        expected_classes = {
            "Config",
            "DataHandler",
            "ARIMAModel",
            "KalmanFilterModel",
            "BayesianNetworkModel",
            "SVRModel",
            "LSTMModel",
            "GRUModel",
            "CNNLSTMModel",
            "TransformerModel",
            "GNNModel",
            "ModelEvaluator",
        }
        missing = expected_classes - set(classes)
        self.assertEqual(missing, set(), msg=f"Missing classes: {sorted(missing)}")

        for model_cls in (
            "ARIMAModel",
            "KalmanFilterModel",
            "BayesianNetworkModel",
            "SVRModel",
            "LSTMModel",
            "GRUModel",
            "CNNLSTMModel",
            "TransformerModel",
            "GNNModel",
        ):
            methods = {
                n.name for n in classes[model_cls].body if isinstance(n, ast.FunctionDef)
            }
            self.assertIn("fit", methods, msg=f"{model_cls} missing fit()")
            self.assertIn("predict", methods, msg=f"{model_cls} missing predict()")

    def test_experiment_entrypoints_exist(self) -> None:
        funcs = {
            node.name
            for node in self.tree.body
            if isinstance(node, ast.FunctionDef)
        }
        self.assertIn("run_experiment", funcs)
        self.assertIn("main", funcs)

    def test_requirements_cover_statistical_and_dl_stack(self) -> None:
        req_lines = [
            line.strip().lower()
            for line in REQUIREMENTS_PATH.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        for pkg in ("numpy", "pandas", "scikit-learn", "tensorflow", "statsmodels", "pgmpy", "pykalman", "networkx"):
            self.assertTrue(
                any(line.startswith(pkg) for line in req_lines),
                msg=f"Expected `{pkg}` in requirements.txt",
            )


if __name__ == "__main__":
    unittest.main()
