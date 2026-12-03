"""W6 calibration and cost-sensitive threshold evaluation.

Protocol (fixed match split, no leakage):

1. train the two-stage policy on the training matches;
2. fit Platt and isotonic calibrators on the validation matches;
3. evaluate both calibrators on the held-out test matches;
4. pick a cost-optimal threshold on validation for a false-rotation vs
   missed-rotation cost ratio, then report its test cost and confusion counts.

The deployed artifact uses out-of-fold calibration over all matches
(``export_event_policy.py``); this script is the held-out research check.

Run:
    .venv/Scripts/python.exe benchmarks/enemy_visibility/run_calibration.py
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[1]
DEFAULT_DATA = PROJECT_ROOT / "data" / "enemy_visibility" / "event_decisions_5s.parquet"
DEFAULT_SPLIT = PROJECT_ROOT / "data" / "enemy_visibility" / "splits_5s.json"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "results" / "enemy_visibility"


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


baselines = _load("w4_baselines", "run_baselines.py")
missing = _load("w2_missing", "missing.py")
metrics = _load("w4_metrics", "eval_metrics.py")
export = _load("w6_export", "export_event_policy.py")

HOLD_INDEX = baselines.HOLD_INDEX

COST_RATIOS = (1.0, 1.5, 2.0, 2.5, 3.0)
BASELINE_RATIO = 2.0
# Prefer the two-parameter Platt curve unless isotonic is clearly better on
# validation. Isotonic can produce step probabilities that jump over the W3
# abstain band, so a small Brier gain is not enough to switch.
PARSIMONY_MARGIN = 0.005


def reliability_bins(truth: np.ndarray, probabilities: np.ndarray, bins: int = 10) -> list[dict]:
    edges = np.linspace(0.0, 1.0, bins + 1)
    rows = []
    for index in range(bins):
        lower, upper = edges[index], edges[index + 1]
        mask = (probabilities >= lower) & (probabilities < upper)
        if index == bins - 1:
            mask = (probabilities >= lower) & (probabilities <= upper)
        count = int(mask.sum())
        rows.append(
            {
                "lower": round(float(lower), 3),
                "upper": round(float(upper), 3),
                "count": count,
                "mean_probability": (
                    round(float(probabilities[mask].mean()), 4) if count else None
                ),
                "accuracy": round(float(truth[mask].mean()), 4) if count else None,
            }
        )
    return rows


def evaluate(truth: np.ndarray, probabilities: np.ndarray) -> dict:
    return {
        "rows": int(len(truth)),
        "rotations": int(truth.sum()),
        "ap": float(average_precision_score(truth, probabilities)),
        "auc": float(roc_auc_score(truth, probabilities)),
        "brier": float(brier_score_loss(truth, probabilities)),
        "log_loss": float(log_loss(truth, probabilities)),
        "ece": float(metrics.expected_calibration_error(truth, probabilities)),
    }


def threshold_report(
    truth: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
    cost_false_rotation: float,
    cost_missed_rotation: float,
) -> dict:
    predicted = probabilities >= threshold
    tp = int((predicted & (truth == 1)).sum())
    fp = int((predicted & (truth == 0)).sum())
    fn = int((~predicted & (truth == 1)).sum())
    tn = int((~predicted & (truth == 0)).sum())
    return {
        "threshold": round(float(threshold), 3),
        "cost_false_rotation": cost_false_rotation,
        "cost_missed_rotation": cost_missed_rotation,
        "cost_per_decision": round(
            (cost_false_rotation * fp + cost_missed_rotation * fn) / len(truth), 4
        ),
        "precision": round(tp / (tp + fp), 3) if tp + fp else 0.0,
        "recall": round(tp / (tp + fn), 3) if tp + fn else 0.0,
        "false_rotation": round(fp / (fp + tn), 3) if fp + tn else 0.0,
        "missed_rotation": round(fn / (fn + tp), 3) if fn + tp else 0.0,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def draw_reliability(
    path: Path,
    series: dict[str, list[dict]],
) -> None:
    size, margin = 640, 70
    image = Image.new("RGB", (size, size), "white")
    draw = ImageDraw.Draw(image)
    plot = size - 2 * margin
    for step in range(0, 6):
        value = step / 5
        x = margin + value * plot
        y = size - margin - value * plot
        draw.line([(margin, y), (size - margin, y)], fill=(235, 235, 235))
        draw.line([(x, margin), (x, size - margin)], fill=(235, 235, 235))
        draw.text((x - 14, size - margin + 8), f"{value:.1f}", fill="black")
        draw.text((8, y - 6), f"{value:.1f}", fill="black")
    draw.line(
        [(margin, size - margin), (size - margin, margin)],
        fill=(120, 120, 120),
        width=2,
    )
    colors = {
        "raw": (200, 60, 60),
        "platt": (40, 110, 200),
        "isotonic": (30, 150, 80),
    }
    for name, bins in series.items():
        points = []
        for row in bins:
            if not row["count"]:
                continue
            x = margin + float(row["mean_probability"]) * plot
            y = size - margin - float(row["accuracy"]) * plot
            points.append((x, y, row["count"]))
        color = colors.get(name, (0, 0, 0))
        if len(points) > 1:
            draw.line([(point[0], point[1]) for point in points], fill=color, width=2)
        for x, y, count in points:
            radius = 3 + min(7, int(round(np.sqrt(count))))
            draw.ellipse(
                [x - radius, y - radius, x + radius, y + radius],
                outline=color,
                width=2,
            )
        draw.text((margin + 10, margin + 10 + 16 * list(series).index(name)), name, fill=color)
    draw.text((margin, 20), "Reliability (test split)", fill="black")
    draw.text((size - margin - 60, size - 24), "predicted probability", fill="black")
    image.save(path)


def draw_threshold_curves(
    path: Path,
    truth: np.ndarray,
    probabilities: np.ndarray,
    selected: dict[float, float],
) -> None:
    width, height, margin = 760, 420, 60
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    plot_w, plot_h = width - 2 * margin, height - 2 * margin
    thresholds = np.linspace(0.05, 0.95, 91)
    curves = {}
    for ratio in (1.0, 2.0, 3.0):
        costs = []
        for threshold in thresholds:
            predicted = probabilities >= threshold
            fp = int((predicted & (truth == 0)).sum())
            fn = int((~predicted & (truth == 1)).sum())
            costs.append((fp * 1.0 + fn * ratio) / len(truth))
        curves[ratio] = costs
    maximum = max(max(costs) for costs in curves.values()) or 1.0
    for step in range(0, 5):
        value = step / 4
        y = height - margin - value * plot_h
        draw.line([(margin, y), (width - margin, y)], fill=(235, 235, 235))
        draw.text((8, y - 6), f"{value * maximum:.2f}", fill="black")
    colors = {1.0: (40, 110, 200), 2.0: (200, 60, 60), 3.0: (30, 150, 80)}
    for ratio, costs in curves.items():
        points = [
            (
                margin + (threshold - 0.05) / 0.9 * plot_w,
                height - margin - cost / maximum * plot_h,
            )
            for threshold, cost in zip(thresholds, costs)
        ]
        draw.line(points, fill=colors[ratio], width=2)
        chosen = selected.get(ratio)
        if chosen is not None:
            x = margin + (chosen - 0.05) / 0.9 * plot_w
            draw.line([(x, margin), (x, height - margin)], fill=colors[ratio])
            draw.text((x + 4, margin + 6 + 14 * list(curves).index(ratio)),
                      f"r={ratio:g} t={chosen:.2f}", fill=colors[ratio])
    draw.text((margin, 18), "Expected cost per decision vs threshold (test)", fill="black")
    draw.text((width - margin - 80, height - 24), "threshold", fill="black")
    image.save(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--split", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()

    split = json.loads(args.split.read_text(encoding="utf-8"))
    baselines.verify_split(split, args.data)
    df = pd.read_parquet(args.data)
    train = df[df["match_id"].isin(split["train"])].reset_index(drop=True)
    val = df[df["match_id"].isin(split["val"])].reset_index(drop=True)
    test = df[df["match_id"].isin(split["test"])].reset_index(drop=True)
    train = missing.add_missing_indicators(train)
    val = missing.add_missing_indicators(val)
    test = missing.add_missing_indicators(test)

    categories = {
        column: sorted(train[column].astype(str).unique().tolist())
        for column in baselines.CAT_FEATURES
    }
    medians = missing.missing_medians(train, baselines.NUM_FEATURES)
    missing_train = missing.simulate_missing(
        train, missing.DEFAULT_TRAIN_RATES, seed=42
    )
    stage1, stage2 = baselines.train_two_stage(
        missing_train, categories, medians
    )
    val_X = baselines.encode_frame(val, categories, medians)
    test_X = baselines.encode_frame(test, categories, medians)
    val_raw = stage1.predict_proba(val_X)[:, list(stage1.classes_).index(1)]
    test_raw = stage1.predict_proba(test_X)[:, list(stage1.classes_).index(1)]
    y_val = (baselines.action_codes(val) != HOLD_INDEX).astype(int)
    y_test = (baselines.action_codes(test) != HOLD_INDEX).astype(int)

    platt = export.fit_platt(val_raw, y_val)
    val_platt = export.apply_platt(val_raw, platt)
    test_platt = export.apply_platt(test_raw, platt)
    isotonic = IsotonicRegression(out_of_bounds="clip").fit(val_raw, y_val)
    val_iso = isotonic.predict(val_raw)
    test_iso = isotonic.predict(test_raw)

    candidates = {
        "raw": (test_raw, reliability_bins(y_test, test_raw)),
        "platt": (test_platt, reliability_bins(y_test, test_platt)),
        "isotonic": (test_iso, reliability_bins(y_test, test_iso)),
    }
    validation_scores = {
        "raw": evaluate(y_val, val_raw),
        "platt": evaluate(y_val, val_platt),
        "isotonic": evaluate(y_val, val_iso),
    }
    chosen_method = "platt"
    if (
        validation_scores["platt"]["brier"]
        >= validation_scores["raw"]["brier"]
    ):
        chosen_method = "raw"
    if (
        validation_scores["isotonic"]["brier"] + PARSIMONY_MARGIN
        < validation_scores["platt"]["brier"]
    ):
        chosen_method = "isotonic"
    chosen_test = candidates[chosen_method][0]

    selected_thresholds = {}
    threshold_rows = []
    for ratio in COST_RATIOS:
        selection = export.select_threshold(
            val_platt if chosen_method == "platt" else (
                val_iso if chosen_method == "isotonic" else val_raw
            ),
            y_val,
            1.0,
            ratio,
        )
        selected_thresholds[ratio] = float(selection["threshold"])
        threshold_rows.append(
            threshold_report(y_test, chosen_test, selection["threshold"], 1.0, ratio)
        )
    fixed_row = threshold_report(y_test, chosen_test, 0.6, 1.0, BASELINE_RATIO)

    chosen_metrics = evaluate(y_test, chosen_test)
    ci = {
        "brier": metrics.bootstrap_ci(
            brier_score_loss, y_test, chosen_test, n_boot=args.bootstrap
        ),
        "ece": metrics.bootstrap_ci(
            metrics.expected_calibration_error,
            y_test,
            chosen_test,
            n_boot=args.bootstrap,
        ),
    }

    payload = {
        "dataset_sha256": split["dataset_sha256"],
        "split_sha256": split["split_sha256"],
        "split": {
            "train_matches": split["train"],
            "val_matches": split["val"],
            "test_matches": split["test"],
        },
        "calibration": {
            "platt": platt,
            "isotonic_x": [float(value) for value in isotonic.X_thresholds_],
            "isotonic_y": [float(value) for value in isotonic.y_thresholds_],
            "chosen_by_validation": chosen_method,
            "parsimony_margin": PARSIMONY_MARGIN,
            "note": (
                "Platt is preferred unless isotonic improves validation Brier "
                "by more than the margin; isotonic steps can skip the W3 "
                "abstain band."
            ),
        },
        "validation": validation_scores,
        "test": {
            "raw": evaluate(y_test, test_raw),
            "platt": evaluate(y_test, test_platt),
            "isotonic": evaluate(y_test, test_iso),
            "chosen": chosen_metrics,
            "ci": ci,
        },
        "reliability_test": {
            name: bins for name, (_, bins) in candidates.items()
        },
        "thresholds": {
            "cost_model": {
                "false_rotation": 1.0,
                "missed_rotation": BASELINE_RATIO,
                "note": "Assumption: missing a needed rotation costs twice a wasted rotation; sensitivity covers 1-3x.",
            },
            "selected_on_validation": selected_thresholds,
            "test_at_selected": threshold_rows,
            "fixed_0.6": fixed_row,
        },
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "calibration_5s.json"
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    draw_reliability(args.output_dir / "reliability_5s.png", {
        name: bins for name, (_, bins) in candidates.items()
    })
    draw_threshold_curves(
        args.output_dir / "threshold_cost_5s.png",
        y_test,
        chosen_test,
        selected_thresholds,
    )

    lines = [
        "| method | AP | AUC | Brier | ECE |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in ("raw", "platt", "isotonic"):
        row = payload["test"][name]
        lines.append(
            f"| {name} | {row['ap']:.3f} | {row['auc']:.3f} | "
            f"{row['brier']:.3f} | {row['ece']:.3f} |"
        )
    lines += [
        "",
        "| cost ratio (missed/false) | threshold | cost/decision | P | R | false R | missed R |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in threshold_rows:
        ratio = row["cost_missed_rotation"] / row["cost_false_rotation"]
        lines.append(
            f"| {ratio:g} | {row['threshold']:.2f} | {row['cost_per_decision']:.3f} | "
            f"{row['precision']:.3f} | {row['recall']:.3f} | "
            f"{row['false_rotation']:.3f} | {row['missed_rotation']:.3f} |"
        )
    fixed = payload["thresholds"]["fixed_0.6"]
    lines.append(
        f"| fixed 0.6 | 0.60 | {fixed['cost_per_decision']:.3f} | "
        f"{fixed['precision']:.3f} | {fixed['recall']:.3f} | "
        f"{fixed['false_rotation']:.3f} | {fixed['missed_rotation']:.3f} |"
    )
    md_path = args.output_dir / "calibration_5s.md"
    md_path.write_text(
        "# W6 calibration and cost threshold (fixed split)\n\n"
        f"- chosen calibrator (validation Brier): **{chosen_method}**\n"
        f"- test Brier {chosen_metrics['brier']:.3f}, ECE {chosen_metrics['ece']:.3f}\n"
        f"- bootstrap: {args.bootstrap} row resamples\n"
        f"- test: {len(test)} rows / {int(y_test.sum())} rotations from "
        f"{len(split['test'])} matches\n\n"
        + "\n".join(lines)
        + "\n\nThe deployed artifact uses out-of-fold Platt calibration over all "
        "matches and the threshold selected there; this table is the held-out "
        "research check.\n",
        encoding="utf-8",
    )
    print(
        f"chosen={chosen_method} test Brier={chosen_metrics['brier']:.3f} "
        f"ECE={chosen_metrics['ece']:.3f}"
    )
    for row in threshold_rows:
        print(
            f"ratio={row['cost_missed_rotation'] / row['cost_false_rotation']:g} "
            f"t={row['threshold']:.2f} cost={row['cost_per_decision']:.3f} "
            f"P={row['precision']:.3f} R={row['recall']:.3f}"
        )
    print(f"wrote {json_path}")
    print(f"wrote {md_path}")
    print(f"wrote {args.output_dir / 'reliability_5s.png'}")
    print(f"wrote {args.output_dir / 'threshold_cost_5s.png'}")


if __name__ == "__main__":
    main()
