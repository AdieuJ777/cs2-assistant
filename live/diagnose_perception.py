"""Summarize radar self-localization results from shadow logs and debug frames.

W1.1 splits the old opaque "could not locate self" into reason codes. This
script answers the next question: which bucket dominates?

Run on a shadow log (standard library only):

    python live/diagnose_perception.py live/shadow_log.jsonl

Re-parse saved failure frames (needs Pillow/numpy/scipy):

    uv run --with pillow --with numpy --with scipy \
        python live/diagnose_perception.py live/shadow_log.jsonl \
        --debug-dir live/debug_frames --config live/models/radar_config_2560x1440.json

``record_type == "perception"`` rows are written at most once per reason per
10 s; ``plan`` rows carry the same block at plan-refresh cadence. Old plans
without a ``locate`` block are counted as ``uninstrumented``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

HERE = Path(__file__).resolve().parent
DEFAULT_SHADOW = HERE / "shadow_log.jsonl"
DEFAULT_CONFIG = HERE / "models" / "radar_config_1280x960.json"


def read_records(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(record, dict):
                records.append(record)
    return records


def _percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * fraction)))
    return ordered[index]


def _mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 2) if values else None


def _add_failure(
    failure: dict[str, Any],
    *,
    reason: str,
    labels_found: Any,
    scale_error: Any,
    dot_counts: Any,
) -> None:
    failure["reasons"][reason] += 1
    if isinstance(labels_found, int):
        failure["labels_found"][labels_found] += 1
    if isinstance(scale_error, (int, float)):
        failure["scale_errors"].append(float(scale_error))
    if isinstance(dot_counts, dict):
        enemies = dot_counts.get("enemies")
        teammates = dot_counts.get("teammates")
        if isinstance(enemies, int):
            failure["enemy_dots"].append(enemies)
        if isinstance(teammates, int):
            failure["teammate_dots"].append(teammates)


def summarize(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    plans = {"rows": 0, "instrumented": 0, "located": 0, "failed": 0,
             "uninstrumented": 0}
    failure: dict[str, Any] = {
        "perception_records": 0,
        "reasons": Counter(),
        "labels_found": Counter(),
        "scale_errors": [],
        "enemy_dots": [],
        "teammate_dots": [],
    }
    total = 0
    for record in records:
        total += 1
        record_type = record.get("record_type")
        if record_type == "perception":
            failure["perception_records"] += 1
            _add_failure(
                failure,
                reason=str(record.get("reason") or "unknown"),
                labels_found=record.get("labels_found"),
                scale_error=record.get("scale_error_min"),
                dot_counts=record.get("dot_counts"),
            )
            continue
        if record_type != "plan":
            continue
        plans["rows"] += 1
        card = record.get("state_card") or {}
        perception = card.get("perception") or {}
        locate = perception.get("locate")
        if not isinstance(locate, dict):
            plans["uninstrumented"] += 1
            continue
        plans["instrumented"] += 1
        if locate.get("ok") is True:
            plans["located"] += 1
            continue
        plans["failed"] += 1
        _add_failure(
            failure,
            reason=str(locate.get("reason") or "unknown"),
            labels_found=locate.get("labels_found"),
            scale_error=locate.get("scale_error_min"),
            dot_counts=perception.get("dot_counts"),
        )

    scale_errors = failure["scale_errors"]
    result = {
        "records": total,
        "plans": plans,
        "failures": {
            "perception_records": failure["perception_records"],
            "reasons": dict(failure["reasons"].most_common()),
            "labels_found": {
                str(key): value
                for key, value in sorted(failure["labels_found"].items())
            },
            "scale_error_min": {
                "count": len(scale_errors),
                "p50": _percentile(scale_errors, 0.50),
                "p90": _percentile(scale_errors, 0.90),
                "max": round(max(scale_errors), 4) if scale_errors else None,
            },
            "enemy_dots_mean": _mean(failure["enemy_dots"]),
            "teammate_dots_mean": _mean(failure["teammate_dots"]),
        },
    }
    return result


def summarize_debug_frames(directory: Path, config_path: Path) -> dict[str, Any]:
    try:
        import numpy as np
        from PIL import Image
    except ImportError:
        return {"error": "Pillow/numpy are required to re-parse debug frames"}

    sys.path.insert(0, str(HERE))
    from radar_parser import load_config, parse_frame  # noqa: PLC0415

    config = load_config(config_path)
    result: dict[str, Any] = {
        "frames": 0,
        "located": 0,
        "failed": 0,
        "reasons": Counter(),
        "labels_found": Counter(),
    }
    for path in sorted(directory.glob("radar_fail_*.png")):
        result["frames"] += 1
        image = np.asarray(Image.open(path).convert("RGB"))
        parsed = parse_frame(image, config, self_world=None)
        locate = parsed.get("locate") or {}
        if locate.get("ok") is True:
            result["located"] += 1
            continue
        result["failed"] += 1
        result["reasons"][str(locate.get("reason") or "unknown")] += 1
        labels = locate.get("labels_found")
        if isinstance(labels, int):
            result["labels_found"][labels] += 1
    result["reasons"] = dict(result["reasons"].most_common())
    result["labels_found"] = {
        str(key): value for key, value in sorted(result["labels_found"].items())
    }
    return result


def print_summary(summary: dict[str, Any], debug: dict[str, Any] | None) -> None:
    plans = summary["plans"]
    failure = summary["failures"]
    print(f"records: {summary['records']}")
    print(
        "plans: {rows} (instrumented {instrumented}: located {located}, "
        "failed {failed}; uninstrumented {uninstrumented})".format(**plans)
    )
    if plans["instrumented"]:
        rate = plans["failed"] / plans["instrumented"]
        print(f"plan-level localization failure rate: {rate:.1%}")
    print(f"perception records: {failure['perception_records']}")
    if failure["reasons"]:
        print("failure reasons:")
        for reason, count in failure["reasons"].items():
            print(f"  {reason}: {count}")
    if failure["labels_found"]:
        print("labels detected at failure:", failure["labels_found"])
    scale = failure["scale_error_min"]
    if scale["count"]:
        print(
            "scale error (min per frame): "
            f"p50={scale['p50']} p90={scale['p90']} max={scale['max']} "
            f"(n={scale['count']})"
        )
    if failure["enemy_dots_mean"] is not None:
        print(
            "dots detected at failure: "
            f"enemies={failure['enemy_dots_mean']} "
            f"teammates={failure['teammate_dots_mean']}"
        )
    if debug is not None:
        if "error" in debug:
            print(f"debug frames: {debug['error']}")
        else:
            print(
                f"debug frames: {debug['frames']} "
                f"(re-located {debug['located']}, failed {debug['failed']})"
            )
            if debug["reasons"]:
                print("re-parsed failure reasons:", debug["reasons"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shadow", type=Path, nargs="?", default=DEFAULT_SHADOW)
    parser.add_argument(
        "--debug-dir",
        type=Path,
        default=None,
        help="Directory of radar_fail_*.png frames saved by radar_capture.py.",
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--json", action="store_true", help="Print JSON only.")
    args = parser.parse_args()

    if not args.shadow.exists():
        raise SystemExit(f"no shadow log at {args.shadow}")
    summary = summarize(read_records(args.shadow))
    debug = None
    if args.debug_dir is not None:
        if not args.debug_dir.exists():
            raise SystemExit(f"no debug directory at {args.debug_dir}")
        debug = summarize_debug_frames(args.debug_dir, args.config)
    if args.json:
        print(json.dumps({"shadow": summary, "debug": debug}, ensure_ascii=False, indent=2))
        return
    print_summary(summary, debug)


if __name__ == "__main__":
    main()
