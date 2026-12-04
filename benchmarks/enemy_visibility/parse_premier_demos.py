"""Parse the premier Dust2 zip demos into the event-builder's per-match format.

This mirrors TAGNet's ``scripts/parse_demos.py`` but writes only the tables the
event builder needs (``rounds``, ``ticks``, ``smokes``, ``infernos``) and skips
optional tables that Awpy may not be able to build for a given demo. It also
refuses non-Dust2 demos.

Run from the repository root:
    uv run --with awpy==2.0.2 --with pandas --with pyarrow \
        python benchmarks/enemy_visibility/parse_premier_demos.py \
        --demo-dir ../demos/premier_dem \
        --output-root ../TAGNet-CS2-main/data/parsed_premier
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

# Same properties as TAGNet's parser; the event builder needs place, X/Y/Z,
# health, armor, equipment and yaw.
PLAYER_PROPS = [
    "X",
    "Y",
    "Z",
    "pitch",
    "yaw",
    "health",
    "armor_value",
    "has_helmet",
    "has_defuser",
    "current_equip_value",
    "active_weapon",
    "inventory",
    "spotted",
    "is_walking",
    "place",
]
REQUIRED_TABLES = ("rounds", "ticks", "smokes", "infernos")
OPTIONAL_TABLES = ("kills", "damages", "grenades", "bomb", "shots")


def parse_demo(demo_path: Path, match_dir: Path) -> dict[str, int]:
    from awpy import Demo

    demo = Demo(str(demo_path), verbose=False)
    demo.parse(player_props=PLAYER_PROPS)
    header = demo.header
    if "de_dust2" not in str(header.get("map_name", "")).lower():
        raise ValueError(f"not Dust2: {header.get('map_name')}")
    match_dir.mkdir(parents=True, exist_ok=True)
    with (match_dir / "header.json").open("w", encoding="utf-8") as handle:
        json.dump(header, handle, indent=2, default=str)

    counts: dict[str, int] = {}
    for name in REQUIRED_TABLES + OPTIONAL_TABLES:
        try:
            table = getattr(demo, name, None)
            if table is None:
                continue
            frame = table.to_pandas() if hasattr(table, "to_pandas") else pd.DataFrame(table)
            frame.to_parquet(match_dir / f"{name}.parquet", index=False)
            counts[name] = int(len(frame))
        except Exception as exc:  # optional table not available in this demo
            if name in REQUIRED_TABLES:
                raise
            print(f"  skip {name}: {type(exc).__name__}: {exc}")
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo-dir", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    demos = sorted(args.demo_dir.glob("*.dem"))
    if not demos:
        raise SystemExit(f"no .dem files in {args.demo_dir}")
    args.output_root.mkdir(parents=True, exist_ok=True)
    for index, demo_path in enumerate(demos, start=1):
        match_dir = args.output_root / demo_path.stem
        if match_dir.exists() and not args.overwrite:
            print(f"{index}/{len(demos)} skip existing {demo_path.stem}")
            continue
        print(f"{index}/{len(demos)} parsing {demo_path.name}")
        try:
            counts = parse_demo(demo_path, match_dir)
        except Exception as exc:
            print(f"  FAILED {demo_path.name}: {type(exc).__name__}: {exc}")
            continue
        print(f"  {counts}")


if __name__ == "__main__":
    main()
