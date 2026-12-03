"""Tests for the W3 decision gates (spot-only, abstain, hysteresis)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from live.decision_gate import DecisionGate, GateConfig  # noqa: E402

ROUND = ("de_dust2", 5)


def rotation(
    action: str = "ROTATE_A", probability: float = 0.8, threshold: float = 0.6
) -> dict:
    return {
        "action": action,
        "threshold": threshold,
        "destination": action if action.startswith("ROTATE") else None,
        "confidence": "high",
        "confidence_value": probability,
        "stage1_proba": probability,
        "destination_proba": 0.7,
        "radar_available": True,
        "reason": "raw model reason",
        "posture": "ROTATE" if action.startswith("ROTATE") else "HOLD_ANGLE",
        "warnings": [],
        "features": {"newly_visible_count": 1},
    }


class DecisionGateTests(unittest.TestCase):
    def setUp(self) -> None:
        self.gate = DecisionGate()

    def apply(self, action="ROTATE_A", probability=0.8, *, spot=1, now=10.0,
              round_key=ROUND, threshold=0.6):
        return self.gate.apply(
            rotation(action, probability, threshold),
            round_key=round_key,
            newly_visible_count=spot,
            now=now,
        )

    def test_no_spot_is_monitoring(self) -> None:
        result = self.apply(spot=0)
        self.assertEqual(result["action"], "MONITORING")
        self.assertEqual(result["decision_reason"], "no_spot")
        self.assertTrue(result["radar_available"])
        self.assertEqual(result["stage1_proba"], 0.8)

    def test_spot_call_expires_after_ttl(self) -> None:
        first = self.apply(spot=1, now=10.0)
        self.assertEqual(first["action"], "ROTATE_A")
        self.assertEqual(first["decision_reason"], "spot")

        held = self.apply(spot=0, now=12.0)
        self.assertEqual(held["action"], "ROTATE_A")
        self.assertEqual(held["decision_reason"], "spot_hold")
        self.assertEqual(held["advice_age_s"], 2.0)

        expired = self.apply(spot=0, now=16.0)
        self.assertEqual(expired["action"], "MONITORING")
        self.assertEqual(expired["decision_reason"], "no_spot")

    def test_abstain_band(self) -> None:
        result = self.apply(probability=0.55, spot=1)
        self.assertEqual(result["action"], "MONITORING")
        self.assertEqual(result["decision_reason"], "abstain")
        self.assertIsNone(result["destination"])

    def test_abstain_band_follows_the_policy_threshold(self) -> None:
        # Threshold 0.30 -> one-sided band 0.20-0.30; calls start at 0.30.
        abstain = self.apply(probability=0.25, threshold=0.3)
        self.assertEqual(abstain["decision_reason"], "abstain")
        call = self.apply(probability=0.35, threshold=0.3)
        self.assertEqual(call["decision_reason"], "spot")

    def test_calls_above_threshold_are_never_abstained(self) -> None:
        result = self.apply(probability=0.65, threshold=0.6)
        self.assertEqual(result["decision_reason"], "spot")
        self.assertEqual(result["action"], "ROTATE_A")

    def test_explicit_abstain_band(self) -> None:
        gate = DecisionGate(GateConfig(abstain_low=0.45, abstain_high=0.55))
        result = gate.apply(
            rotation("ROTATE_A", 0.50, threshold=0.3),
            round_key=ROUND,
            newly_visible_count=1,
            now=10.0,
        )
        self.assertEqual(result["decision_reason"], "abstain")

    def test_abstain_clears_held_spot(self) -> None:
        self.apply(spot=1, now=10.0)
        self.apply(probability=0.55, spot=1, now=11.0)
        result = self.apply(spot=0, now=12.0)
        self.assertEqual(result["decision_reason"], "no_spot")

    def test_hysteresis_requires_two_spots(self) -> None:
        self.assertEqual(self.apply("ROTATE_A", spot=1, now=10.0)["action"], "ROTATE_A")
        held = self.apply("ROTATE_B", spot=1, now=12.0)
        self.assertEqual(held["action"], "ROTATE_A")
        self.assertEqual(held["decision_reason"], "hysteresis")
        self.assertEqual(held["raw_action"], "ROTATE_B")

        switched = self.apply("ROTATE_B", spot=1, now=14.0)
        self.assertEqual(switched["action"], "ROTATE_B")
        self.assertEqual(switched["decision_reason"], "spot")

    def test_pending_switch_resets_when_raw_matches(self) -> None:
        self.apply("ROTATE_A", spot=1, now=10.0)
        self.apply("ROTATE_B", spot=1, now=12.0)
        self.apply("ROTATE_A", spot=1, now=14.0)
        held = self.apply("ROTATE_B", spot=1, now=16.0)
        self.assertEqual(held["action"], "ROTATE_A")
        self.assertEqual(held["decision_reason"], "hysteresis")
        switched = self.apply("ROTATE_B", spot=1, now=18.0)
        self.assertEqual(switched["action"], "ROTATE_B")

    def test_hold_reason(self) -> None:
        result = self.apply("HOLD", spot=1)
        self.assertEqual(result["action"], "HOLD")
        self.assertEqual(result["decision_reason"], "hold")

    def test_invalid_input_resets_the_gate(self) -> None:
        invalid = self.apply("NO_RADAR", spot=1)
        self.assertEqual(invalid["decision_reason"], "invalid_input")
        after = self.apply("ROTATE_A", spot=1)
        self.assertEqual(after["action"], "ROTATE_A")
        self.assertEqual(after["decision_reason"], "spot")

    def test_round_change_resets_hysteresis(self) -> None:
        self.apply("ROTATE_A", spot=1, now=10.0)
        result = self.apply(
            "HOLD", spot=1, now=20.0, round_key=("de_dust2", 6)
        )
        self.assertEqual(result["action"], "HOLD")
        self.assertEqual(result["decision_reason"], "hold")

    def test_spot_only_can_be_disabled(self) -> None:
        gate = DecisionGate(GateConfig(spot_only=False))
        result = gate.apply(
            rotation("ROTATE_A"),
            round_key=ROUND,
            newly_visible_count=0,
            now=10.0,
        )
        self.assertEqual(result["action"], "ROTATE_A")
        self.assertEqual(result["decision_reason"], "model")

    def test_config_validation(self) -> None:
        with self.assertRaises(ValueError):
            GateConfig(abstain_low=0.7, abstain_high=0.6)
        with self.assertRaises(ValueError):
            GateConfig(abstain_low=0.4)
        with self.assertRaises(ValueError):
            GateConfig(hysteresis_n=0)


if __name__ == "__main__":
    unittest.main()
