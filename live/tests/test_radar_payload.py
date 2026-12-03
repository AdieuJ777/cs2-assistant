"""Tests for the /radar payload contract (standard library only)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from live.radar_payload import build_radar_payload  # noqa: E402


class RadarPayloadTests(unittest.TestCase):
    def test_located_frame_carries_positions(self) -> None:
        parsed = {
            "self": {"x": -346.0, "y": 1345.0, "area": "Mid", "source": "radar_labels"},
            "teammates": [{"x": 1.0, "y": 2.0, "area": "B", "health": 100}],
            "enemies": [{"x": 3.0, "y": 4.0, "area": "A", "visible": True}],
            "enemy_alive_count": 5,
            "self_spots_enemy": True,
            "locate": {"ok": True, "reason": None, "source": "radar_labels"},
            "dot_counts": {"enemies": 1, "teammates": 1},
        }
        payload = build_radar_payload(parsed, "token")
        self.assertEqual(payload["self_x"], -346.0)
        self.assertEqual(payload["self_area"], "Mid")
        self.assertEqual(len(payload["teammates"]), 1)
        self.assertEqual(payload["enemy_alive_count"], 5)
        self.assertTrue(payload["self_spots_enemy"])
        self.assertTrue(payload["locate"]["ok"])

    def test_failed_frame_uses_none_not_empty(self) -> None:
        parsed = {
            "self": None,
            "teammates": [],
            "enemies": [],
            "enemy_alive_count": None,
            "self_spots_enemy": False,
            "locate": {
                "ok": False,
                "reason": "labels_not_found",
                "labels_found": 0,
                "candidates": 0,
            },
            "dot_counts": {"enemies": 0, "teammates": 2},
        }
        payload = build_radar_payload(parsed, "token")
        self.assertIsNone(payload["self_x"])
        self.assertIsNone(payload["self_y"])
        self.assertIsNone(payload["self_area"])
        # Unknown is not the same as "no teammates" or "no enemies alive".
        self.assertIsNone(payload["teammates"])
        self.assertIsNone(payload["enemies"])
        self.assertIsNone(payload["enemy_alive_count"])
        self.assertEqual(payload["locate"]["reason"], "labels_not_found")
        self.assertEqual(payload["dot_counts"]["teammates"], 2)


if __name__ == "__main__":
    unittest.main()
