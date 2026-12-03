"""Tests for the perception diagnosis summary (standard library only)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "live"))

from diagnose_perception import summarize  # noqa: E402


class DiagnosePerceptionTests(unittest.TestCase):
    def test_summarize_plans_and_perception_records(self) -> None:
        records = [
            {
                "record_type": "plan",
                "state_card": {
                    "perception": {
                        "locate": {"ok": True, "reason": None},
                        "dot_counts": {"enemies": 1, "teammates": 2},
                    }
                },
            },
            {
                "record_type": "plan",
                "state_card": {
                    "perception": {
                        "locate": {
                            "ok": False,
                            "reason": "labels_not_found",
                            "labels_found": 0,
                            "scale_error_min": None,
                        },
                        "dot_counts": {"enemies": 0, "teammates": 2},
                    }
                },
            },
            {"record_type": "plan", "state_card": {"perception": {}}},
            {
                "record_type": "perception",
                "reason": "scale_rejected",
                "labels_found": 2,
                "scale_error_min": 0.41,
                "dot_counts": {"enemies": 0, "teammates": 0},
            },
        ]
        summary = summarize(records)
        plans = summary["plans"]
        self.assertEqual(plans["rows"], 3)
        self.assertEqual(plans["instrumented"], 2)
        self.assertEqual(plans["located"], 1)
        self.assertEqual(plans["failed"], 1)
        self.assertEqual(plans["uninstrumented"], 1)

        failure = summary["failures"]
        self.assertEqual(failure["perception_records"], 1)
        self.assertEqual(failure["reasons"]["labels_not_found"], 1)
        self.assertEqual(failure["reasons"]["scale_rejected"], 1)
        self.assertEqual(failure["labels_found"]["0"], 1)
        self.assertEqual(failure["labels_found"]["2"], 1)
        self.assertEqual(failure["scale_error_min"]["max"], 0.41)
        # Two failed frames with 2 and 0 teammate dots.
        self.assertEqual(failure["teammate_dots_mean"], 1.0)


if __name__ == "__main__":
    unittest.main()
