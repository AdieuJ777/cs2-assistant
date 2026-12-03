"""Tests for the W4 metric helpers (numpy only)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BENCH = PROJECT_ROOT / "benchmarks" / "enemy_visibility"
sys.path.insert(0, str(BENCH))

try:
    import numpy as np
    from eval_metrics import (
        binary_rotation_metrics,
        bootstrap_ci,
        bootstrap_multiclass_ci,
        expected_calibration_error,
    )

    HAVE_DEPS = True
except ImportError:  # pragma: no cover
    HAVE_DEPS = False


@unittest.skipUnless(HAVE_DEPS, "numpy missing")
class EvalMetricTests(unittest.TestCase):
    def test_ece_perfect_calibration(self) -> None:
        y = np.array([0, 0, 1, 1])
        p = np.array([0.0, 0.0, 1.0, 1.0])
        self.assertAlmostEqual(expected_calibration_error(y, p), 0.0)

    def test_ece_maximum_miscalibration(self) -> None:
        y = np.array([0, 0, 1, 1])
        p = np.array([1.0, 1.0, 0.0, 0.0])
        self.assertAlmostEqual(expected_calibration_error(y, p), 1.0)

    def test_binary_rotation_metrics(self) -> None:
        y = np.array([1, 1, 0, 0])
        p = np.array([0.7, 0.4, 0.6, 0.2])
        result = binary_rotation_metrics(y, p, threshold=0.6)
        self.assertEqual(result["tp"], 1.0)
        self.assertEqual(result["fp"], 1.0)
        self.assertEqual(result["fn"], 1.0)
        self.assertEqual(result["tn"], 1.0)
        self.assertAlmostEqual(result["precision"], 0.5)
        self.assertAlmostEqual(result["recall"], 0.5)

    def test_bootstrap_ci_is_ordered_and_deterministic(self) -> None:
        y = np.array([0, 1] * 20)
        p = np.array([0.2, 0.8] * 20)

        def accuracy(y_sample, p_sample):
            return float(((p_sample >= 0.5) == y_sample).mean())

        first = bootstrap_ci(accuracy, y, p, n_boot=100)
        second = bootstrap_ci(accuracy, y, p, n_boot=100)
        self.assertEqual(first, second)
        self.assertLessEqual(first[0], first[1])
        self.assertAlmostEqual(first[0], 1.0)
        self.assertAlmostEqual(first[1], 1.0)

    def test_multiclass_bootstrap_ci(self) -> None:
        y = np.array([0, 0, 1, 1])
        top1 = np.array([0, 0, 1, 1])

        def top1_accuracy(y_sample, top1_sample):
            return float((top1_sample == y_sample).mean())

        low, high = bootstrap_multiclass_ci(top1_accuracy, y, top1, n_boot=50)
        self.assertAlmostEqual(low, 1.0)
        self.assertAlmostEqual(high, 1.0)


if __name__ == "__main__":
    unittest.main()
