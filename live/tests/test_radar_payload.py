"""Tests for the /radar payload contract (standard library only)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from live.radar_payload import build_radar_payload  # noqa: E402

HUD = {
    "team_alive": 3,
    "enemy_alive": 4,
    "confidence": "high",
    "threshold": 0.42,
}


def located_parsed() -> dict:
    return {
        "self": {"x": -346.0, "y": 1345.0, "area": "Mid", "source": "radar_labels"},
        "teammates": [{"x": 1.0, "y": 2.0, "area": "B", "health": 100}],
        "enemies": [{"x": 3.0, "y": 4.0, "area": "A", "visible": True}],
        "enemy_alive_count": 5,
        "self_spots_enemy": True,
        "locate": {"ok": True, "reason": None, "source": "radar_labels"},
        "dot_counts": {"enemies": 1, "teammates": 1},
    }


class RadarPayloadTests(unittest.TestCase):
    def test_located_frame_carries_positions(self) -> None:
        payload = build_radar_payload(located_parsed(), "token")
        self.assertEqual(payload["self_x"], -346.0)
        self.assertEqual(payload["self_area"], "Mid")
        self.assertEqual(len(payload["teammates"]), 1)
        self.assertTrue(payload["self_spots_enemy"])
        self.assertTrue(payload["locate"]["ok"])
        self.assertFalse(payload["team_health_measured"])
        # Without a HUD read, the radar's visible count is not an alive count.
        self.assertIsNone(payload["enemy_alive_count"])
        self.assertIsNone(payload["enemy_alive_count_source"])

    def test_hud_counts_are_used_when_confident(self) -> None:
        payload = build_radar_payload(located_parsed(), "token", HUD)
        self.assertEqual(payload["enemy_alive_count"], 4)
        self.assertEqual(payload["enemy_alive_count_source"], "hud")
        self.assertEqual(payload["team_alive_count"], 3)
        self.assertEqual(payload["team_alive_count_source"], "hud")
        self.assertEqual(payload["hud_alive"]["enemy_alive"], 4)

    def test_low_confidence_hud_is_not_published_as_counts(self) -> None:
        payload = build_radar_payload(
            located_parsed(), "token", {**HUD, "confidence": "low"}
        )
        self.assertIsNone(payload["enemy_alive_count"])
        self.assertIsNone(payload["team_alive_count"])
        self.assertEqual(payload["hud_alive"]["confidence"], "low")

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
        payload = build_radar_payload(parsed, "token", HUD)
        self.assertIsNone(payload["self_x"])
        self.assertIsNone(payload["self_y"])
        self.assertIsNone(payload["self_area"])
        # Unknown is not the same as "no teammates" or "no enemies alive".
        self.assertIsNone(payload["teammates"])
        self.assertIsNone(payload["enemies"])
        self.assertEqual(payload["locate"]["reason"], "labels_not_found")
        self.assertEqual(payload["dot_counts"]["teammates"], 2)
        # HUD counts do not depend on self-localization.
        self.assertEqual(payload["enemy_alive_count"], 4)


if __name__ == "__main__":
    unittest.main()
