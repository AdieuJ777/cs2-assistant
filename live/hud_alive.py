"""Read the team alive counts from the CS2 top HUD.

The competitive HUD draws ten player avatars in the top bar: the local team's
five slots on the left (the local player's slot shows ``?``), the enemy's five
on the right. A living player has a bright, saturated avatar border; a dead
player's border is greyed out. Sampling the top/left border band of each slot
therefore separates alive from dead without OCR and without relying on the
killfeed (which is history-limited).

Geometry is calibrated per resolution in ``live/models/hud_alive_<w>x<h>.json``
because the HUD scale depends on the resolution and the in-game HUD setting.
Unknown resolutions return ``None`` rather than guessing.

The live payload uses these counts as ``enemy_alive_count_source="hud"`` and
``team_alive_count_source="hud"``. The count is only published when every slot
is at least ``uncertain_margin`` away from the threshold; otherwise the
``confidence`` is ``low`` and the caller should keep the value unknown.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "live" / "models"


def hud_config_path(width: int, height: int) -> Path:
    return MODELS_DIR / f"hud_alive_{width}x{height}.json"


def load_hud_config(path: Path | str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _border_value(
    image: np.ndarray, x: int, y: int, width: int, height: int, border_px: int
) -> float:
    """Mean HSV value of the top and left border bands of one avatar slot."""
    crop = image[y : y + height, x : x + width]
    if crop.shape[0] != height or crop.shape[1] != width:
        raise ValueError("avatar slot is outside the captured HUD image")
    rgb = crop.astype(float) / 255.0
    top = rgb[1 : 1 + border_px, 2 : width - 2, :]
    left = rgb[1 + border_px : height - border_px, 1 : 1 + border_px, :]
    pixels = np.concatenate([top.reshape(-1, 3), left.reshape(-1, 3)], axis=0)
    if not len(pixels):
        return 0.0
    return float(pixels.max(axis=1).mean())


def read_alive_counts(
    image: np.ndarray,
    config: dict,
    self_health: int | None = None,
) -> dict[str, Any] | None:
    """Return ``team_alive``/``enemy_alive`` or ``None`` when unreadable.

    ``image`` is the top strip of the screen (starting at 0,0), not the radar.
    ``self_health`` comes from GSI and decides the local player's slot, whose
    black ``?`` portrait would otherwise be ambiguous.
    """
    slot_w = int(config["slot_width"])
    slot_h = int(config["slot_height"])
    y = int(config["slot_y"])
    border_px = int(config.get("border_px", 3))
    threshold = float(config.get("alive_value_min", 0.42))
    margin = float(config.get("uncertain_margin", 0.06))
    team_x = [int(value) for value in config["team_slots_x"]]
    enemy_x = [int(value) for value in config["enemy_slots_x"]]
    if len(team_x) != 5 or len(enemy_x) != 5:
        return None
    if image.ndim != 3 or image.shape[2] < 3:
        return None
    try:
        team_values = [
            _border_value(image, x, y, slot_w, slot_h, border_px) for x in team_x
        ]
        enemy_values = [
            _border_value(image, x, y, slot_w, slot_h, border_px) for x in enemy_x
        ]
    except ValueError:
        return None

    team_alive = 0
    for index, value in enumerate(team_values):
        if index == 0 and self_health is not None:
            alive = self_health > 0
        else:
            alive = value >= threshold
        team_alive += 1 if alive else 0
    enemy_alive = sum(1 for value in enemy_values if value >= threshold)

    # With GSI health the self slot is decided directly, so its border value is
    # irrelevant; without health it is thresholded like the others.
    checked = team_values[1:] if self_health is not None else team_values
    uncertain = any(abs(value - threshold) <= margin for value in checked + enemy_values)
    return {
        "team_alive": team_alive,
        "enemy_alive": enemy_alive,
        "confidence": "low" if uncertain else "high",
        "threshold": threshold,
        "team_border_value": [round(value, 3) for value in team_values],
        "enemy_border_value": [round(value, 3) for value in enemy_values],
        "resolution": config.get("resolution"),
    }


def main() -> None:
    import argparse
    import json

    from PIL import Image

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screenshot", type=Path, required=True)
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Defaults to live/models/hud_alive_<screenshot width>x<height>.json.",
    )
    parser.add_argument("--self-health", type=int, default=100)
    args = parser.parse_args()

    image = np.asarray(Image.open(args.screenshot).convert("RGB"))
    height, width = image.shape[:2]
    config_path = args.config or hud_config_path(width, height)
    if not config_path.exists():
        raise SystemExit(f"no HUD config at {config_path}")
    config = load_hud_config(config_path)
    result = read_alive_counts(
        image[: int(config["crop_height"])], config, self_health=args.self_health
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
