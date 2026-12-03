"""Tests for the top-HUD alive-count reader (needs Pillow/numpy)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCREENSHOT_1280 = PROJECT_ROOT / "data" / "radar_capture" / "ingame_mid.jpg"
SCREENSHOT_2560 = PROJECT_ROOT / "data" / "radar_capture" / "ingame_2560_clean.jpg"
SCREENSHOT_2560_OVERLAY = (
    PROJECT_ROOT / "data" / "radar_capture" / "ingame_2560_freeze.png"
)
CONFIG_1280 = PROJECT_ROOT / "live" / "models" / "hud_alive_1280x960.json"
CONFIG_2560 = PROJECT_ROOT / "live" / "models" / "hud_alive_2560x1440.json"

sys.path.insert(0, str(PROJECT_ROOT / "live"))

try:
    import numpy as np
    from PIL import Image
    from hud_alive import load_hud_config, read_alive_counts

    HAVE_DEPS = True
except ImportError:  # pragma: no cover
    HAVE_DEPS = False

FIXTURES = all(
    path.exists()
    for path in (SCREENSHOT_1280, SCREENSHOT_2560, CONFIG_1280, CONFIG_2560)
)


@unittest.skipUnless(HAVE_DEPS and FIXTURES, "HUD fixtures or vision deps missing")
class HudAliveTests(unittest.TestCase):
    def _read(self, screenshot: Path, config_path: Path) -> dict:
        config = load_hud_config(config_path)
        image = np.asarray(Image.open(screenshot).convert("RGB"))
        image = image[: int(config["crop_height"])]
        result = read_alive_counts(image, config, self_health=100)
        self.assertIsNotNone(result)
        return result

    def test_all_alive_at_1280(self) -> None:
        result = self._read(SCREENSHOT_1280, CONFIG_1280)
        self.assertEqual(result["team_alive"], 5)
        self.assertEqual(result["enemy_alive"], 5)
        self.assertEqual(result["confidence"], "high")

    def test_dead_slots_at_2560(self) -> None:
        result = self._read(SCREENSHOT_2560, CONFIG_2560)
        # Left side: ? + two alive, two dead; right side: one dead.
        self.assertEqual(result["team_alive"], 3)
        self.assertEqual(result["enemy_alive"], 4)
        self.assertEqual(result["confidence"], "high")
        self.assertLess(result["team_border_value"][3], result["threshold"])
        self.assertLess(result["team_border_value"][4], result["threshold"])

    def test_dimmed_overlay_is_low_confidence(self) -> None:
        if not SCREENSHOT_2560_OVERLAY.exists():
            self.skipTest("overlay screenshot missing")
        result = self._read(SCREENSHOT_2560_OVERLAY, CONFIG_2560)
        # The browser window dims the HUD; the reader must not claim certainty.
        self.assertEqual(result["confidence"], "low")


if __name__ == "__main__":
    unittest.main()
