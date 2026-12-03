"""Build the ``POST /radar`` payload from a parsed radar frame.

Kept separate from :mod:`radar_capture` so the payload contract can be tested
with the standard library only (the capture module imports numpy/Pillow/scipy
at import time).

A failed localization is still posted. ``self_x``/``self_y`` are ``None`` and
``teammates``/``enemies``/``enemy_alive_count`` are ``None`` rather than empty
lists or ``0``: "not georeferenced" is not the same as "no teammates" or "no
enemies alive". The ``locate`` block carries the reason code and detection
counts for diagnosis.
"""

from __future__ import annotations

from typing import Any, Mapping


def build_radar_payload(parsed: Mapping[str, Any], token: str) -> dict[str, Any]:
    self_info = parsed.get("self")
    located = bool(self_info)
    return {
        "auth": {"token": token},
        "self_area": self_info["area"] if located else None,
        "self_x": self_info["x"] if located else None,
        "self_y": self_info["y"] if located else None,
        "self_source": self_info["source"] if located else None,
        "teammates": parsed.get("teammates") if located else None,
        "enemies": parsed.get("enemies") if located else None,
        "enemy_alive_count": parsed.get("enemy_alive_count") if located else None,
        "self_spots_enemy": bool(parsed.get("self_spots_enemy")) if located else False,
        "self_spot_count": 0,
        "locate": parsed.get("locate"),
        "dot_counts": parsed.get("dot_counts"),
    }
