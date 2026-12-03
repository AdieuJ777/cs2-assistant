"""Build the ``POST /radar`` payload from a parsed radar frame.

Kept separate from :mod:`radar_capture` so the payload contract can be tested
with the standard library only (the capture module imports numpy/Pillow/scipy
at import time).

A failed localization is still posted. ``self_x``/``self_y`` are ``None`` and
``teammates``/``enemies`` are ``None`` rather than empty lists: "not
georeferenced" is not the same as "no teammates" or "no enemies alive".

Alive counts come from the top HUD (``hud_alive``), not from the radar dot
count: the radar only shows visible enemies, while the HUD shows the true team
counts. Only a high-confidence HUD read becomes ``enemy_alive_count`` /
``team_alive_count``; a low-confidence read is still attached as
``hud_alive`` for diagnosis, but the counts stay ``None``.
"""

from __future__ import annotations

from typing import Any, Mapping


def build_radar_payload(
    parsed: Mapping[str, Any],
    token: str,
    hud_alive: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    self_info = parsed.get("self")
    located = bool(self_info)
    hud = (
        hud_alive
        if isinstance(hud_alive, Mapping) and hud_alive.get("confidence") == "high"
        else None
    )
    enemy_alive = (
        int(hud["enemy_alive"])
        if hud is not None and hud.get("enemy_alive") is not None
        else None
    )
    team_alive = (
        int(hud["team_alive"])
        if hud is not None and hud.get("team_alive") is not None
        else None
    )
    return {
        "auth": {"token": token},
        "self_area": self_info["area"] if located else None,
        "self_x": self_info["x"] if located else None,
        "self_y": self_info["y"] if located else None,
        "self_source": self_info["source"] if located else None,
        "teammates": parsed.get("teammates") if located else None,
        "enemies": parsed.get("enemies") if located else None,
        "enemy_alive_count": enemy_alive,
        "enemy_alive_count_source": "hud" if enemy_alive is not None else None,
        "team_alive_count": team_alive,
        "team_alive_count_source": "hud" if team_alive is not None else None,
        # Radar dots carry no health; the value is fabricated as 100.
        "team_health_measured": False,
        "hud_alive": dict(hud_alive) if isinstance(hud_alive, Mapping) else None,
        "self_spots_enemy": bool(parsed.get("self_spots_enemy")) if located else False,
        "self_spot_count": 0,
        "locate": parsed.get("locate"),
        "dot_counts": parsed.get("dot_counts"),
    }
