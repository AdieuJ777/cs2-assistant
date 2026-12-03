"""Create a fixed, match-level train/val/test split for the event dataset.

The split is deterministic: matches are ranked by ``sha256("<seed>:<match_id>")``,
the first ``--test-matches`` become test, the next ``--val-matches`` validation,
and the rest training. No round or player crosses a split, so metrics cannot
leak between matches. The file stores the dataset SHA-256 and a SHA-256 of the
split itself; ``run_baselines.py`` refuses to run against a different dataset.

Run:
    .venv/Scripts/python.exe benchmarks/enemy_visibility/make_splits.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[1]
DEFAULT_DATA = PROJECT_ROOT / "data" / "enemy_visibility" / "event_decisions_5s.parquet"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "enemy_visibility" / "splits_5s.json"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def split_sha256(split: dict) -> str:
    canonical = {
        key: split[key]
        for key in ("train", "val", "test", "seed", "dataset_sha256")
    }
    return hashlib.sha256(
        json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-matches", type=int, default=2)
    parser.add_argument("--test-matches", type=int, default=2)
    args = parser.parse_args()

    df = pd.read_parquet(args.data)
    matches = sorted(df["match_id"].astype(str).unique().tolist())
    if args.val_matches + args.test_matches >= len(matches):
        raise SystemExit("not enough matches for the requested split")
    ranked = sorted(
        matches,
        key=lambda match: hashlib.sha256(
            f"{args.seed}:{match}".encode("utf-8")
        ).hexdigest(),
    )
    test = ranked[: args.test_matches]
    val = ranked[args.test_matches : args.test_matches + args.val_matches]
    train = ranked[args.test_matches + args.val_matches :]

    rotations = {
        split: int((df[df["match_id"].isin(names)]["action"] != "HOLD").sum())
        for split, names in (("train", train), ("val", val), ("test", test))
    }
    if any(count == 0 for count in rotations.values()):
        raise SystemExit(f"a split has no rotations: {rotations}")

    dataset_sha = file_sha256(args.data)
    split = {
        "version": 1,
        "dataset": str(args.data),
        "dataset_sha256": dataset_sha,
        "rows": int(len(df)),
        "matches": len(matches),
        "seed": args.seed,
        "train": train,
        "val": val,
        "test": test,
        "rows_by_split": {
            split_name: int(len(df[df["match_id"].isin(names)]))
            for split_name, names in (("train", train), ("val", val), ("test", test))
        },
        "rotations_by_split": rotations,
        "note": (
            "Match-level split; matches ranked by sha256('seed:match_id'). "
            "Validation is reserved for threshold/calibration work."
        ),
    }
    split["split_sha256"] = split_sha256(split)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(split, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"train={len(train)} matches/{split['rows_by_split']['train']} rows/"
        f"{rotations['train']} rotations"
    )
    print(
        f"val={len(val)} matches/{split['rows_by_split']['val']} rows/"
        f"{rotations['val']} rotations"
    )
    print(
        f"test={len(test)} matches/{split['rows_by_split']['test']} rows/"
        f"{rotations['test']} rotations"
    )
    print(f"dataset_sha256={dataset_sha}")
    print(f"split_sha256={split['split_sha256']}")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
