"""Decision-layer gates for the rotation advisor (W3).

The raw policy answers on every radar/GSI update. That is not how it was
trained: the event dataset triggers on enemy-spot events. This module adds the
three gates from the roadmap:

- ``spot_only``: a recommendation is produced only on a spot event; a spot
  recommendation stays visible for ``spot_ttl_s`` so the player can act on it.
- ``abstain band``: probabilities between ``abstain_low`` and ``abstain_high``
  produce ``MONITORING`` instead of a coin-flip call.
- ``hysteresis``: a different action must repeat on ``hysteresis_n`` spot
  events before the displayed recommendation switches.

Every result carries ``decision_reason`` (``spot`` / ``hold`` / ``no_spot`` /
``abstain`` / ``hysteresis`` / ``spot_hold`` / ``model`` / ``invalid_input``)
and ``raw_action`` so the shadow log can separate "the model said HOLD" from
"there was no valid input or no new spot".
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

ACTION_LABELS = ("HOLD", "ROTATE_A", "ROTATE_B", "ROTATE_MID", "ROTATE_CT")
INVALID_ACTIONS = {
    "NOT_DUST2",
    "NOT_CT",
    "BUY_PHASE",
    "NO_MID_ROUND",
    "NO_RADAR",
    "NO_POSITION",
    "NO_TEAMMATE_DATA",
}


@dataclass
class GateConfig:
    spot_only: bool = True
    abstain_low: float = 0.45
    abstain_high: float = 0.65
    hysteresis_n: int = 2
    spot_ttl_s: float = 5.0

    def __post_init__(self) -> None:
        if self.abstain_low >= self.abstain_high:
            raise ValueError("abstain_low must be lower than abstain_high")
        if self.hysteresis_n < 1:
            raise ValueError("hysteresis_n must be at least 1")
        if self.spot_ttl_s < 0:
            raise ValueError("spot_ttl_s must not be negative")


class DecisionGate:
    def __init__(self, config: GateConfig | None = None) -> None:
        self.config = config or GateConfig()
        self.round_key: Any = None
        self.emitted_action: str | None = None
        self.emitted_rotation: dict[str, Any] | None = None
        self.pending_action: str | None = None
        self.pending_count = 0
        self.spot_rotation: dict[str, Any] | None = None
        self.spot_at = 0.0

    def reset(self) -> None:
        self.emitted_action = None
        self.emitted_rotation = None
        self.pending_action = None
        self.pending_count = 0
        self.spot_rotation = None
        self.spot_at = 0.0

    def apply(
        self,
        rotation: dict[str, Any],
        *,
        round_key: Any,
        newly_visible_count: int,
        now: float,
    ) -> dict[str, Any]:
        if round_key != self.round_key:
            self.reset()
            self.round_key = round_key

        out = dict(rotation)
        raw_action = str(rotation.get("action") or "NONE")
        out["raw_action"] = raw_action

        if raw_action in INVALID_ACTIONS:
            self.reset()
            out["decision_reason"] = "invalid_input"
            out["advice_age_s"] = 0.0
            return out

        probability = rotation.get("stage1_proba")
        if probability is not None and (
            self.config.abstain_low < float(probability) < self.config.abstain_high
        ):
            self.pending_action = None
            self.pending_count = 0
            self.spot_rotation = None
            return self._monitoring(
                out,
                "abstain",
                f"P(rotate)={float(probability):.2f} is in the abstain band "
                f"({self.config.abstain_low:.2f}-{self.config.abstain_high:.2f}); "
                "watching instead of calling.",
            )

        spot = int(newly_visible_count or 0) > 0
        if self.config.spot_only and not spot:
            age = now - self.spot_at if self.spot_rotation is not None else None
            if (
                self.spot_rotation is not None
                and age is not None
                and age <= self.config.spot_ttl_s
            ):
                held = dict(self.spot_rotation)
                held["raw_action"] = raw_action
                held["stage1_proba"] = probability
                held["decision_reason"] = "spot_hold"
                held["advice_age_s"] = round(age, 1)
                held["warnings"] = list(rotation.get("warnings") or [])
                return held
            return self._monitoring(
                out,
                "no_spot",
                "No new enemy spot; waiting for a fresh spot event before advising.",
            )

        final_action = self._apply_hysteresis(
            raw_action, count_this=spot or not self.config.spot_only
        )
        if final_action != raw_action:
            held = dict(self.emitted_rotation or out)
            held["raw_action"] = raw_action
            held["stage1_proba"] = probability
            held["decision_reason"] = "hysteresis"
            held["advice_age_s"] = 0.0
            held["warnings"] = list(rotation.get("warnings") or [])
            held["reason"] = (
                f"Holding {final_action}; the model has leaned {raw_action} "
                f"{self.pending_count}/{self.config.hysteresis_n} spots."
            )
            return held

        self.emitted_action = raw_action
        self.emitted_rotation = dict(out)
        out["decision_reason"] = (
            "hold"
            if raw_action == "HOLD"
            else ("spot" if spot else "model")
        )
        out["advice_age_s"] = 0.0
        if spot and raw_action in ACTION_LABELS:
            self.spot_rotation = dict(out)
            self.spot_at = now
        return out

    def _apply_hysteresis(self, raw_action: str, *, count_this: bool) -> str:
        if self.emitted_action is None:
            self.emitted_action = raw_action
            return raw_action
        if raw_action == self.emitted_action:
            self.pending_action = None
            self.pending_count = 0
            return raw_action
        if not count_this:
            return self.emitted_action
        if raw_action == self.pending_action:
            self.pending_count += 1
        else:
            self.pending_action = raw_action
            self.pending_count = 1
        if self.pending_count >= self.config.hysteresis_n:
            self.emitted_action = raw_action
            self.pending_action = None
            self.pending_count = 0
            return raw_action
        return self.emitted_action

    @staticmethod
    def _monitoring(
        out: dict[str, Any], reason: str, text: str
    ) -> dict[str, Any]:
        out["action"] = "MONITORING"
        out["destination"] = None
        out["destination_proba"] = None
        out["confidence"] = "none"
        out["confidence_value"] = None
        out["posture"] = "NONE"
        out["reason"] = text
        out["decision_reason"] = reason
        out["advice_age_s"] = 0.0
        return out
