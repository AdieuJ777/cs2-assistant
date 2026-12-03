"""Reproducible baseline table on the fixed match-level split (W4).

Models:
- ``majority_hold``: always HOLD;
- ``single_stage_rf``: one 5-class random forest;
- ``two_stage_rf``: ROTATE/HOLD then destination;
- ``two_stage_rf_missing_live``: missing-aware two-stage model evaluated under
  the assumed live missingness;
- ``two_stage_rf_missing_complete``: the same model on complete observations.

All point estimates use the fixed split in ``data/enemy_visibility/splits_5s.json``
(seed 42, hash-checked). Confidence intervals are percentile boosts over row
resamples; the test set has only two matches, so match-clustered intervals are
not meaningful and are not claimed.

Run:
    .venv/Scripts/python.exe benchmarks/enemy_visibility/run_baselines.py
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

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


policy = _load("event_policy", "run_event_policy.py")
missing = _load("enemy_missing", "missing.py")
metrics = _load("eval_metrics", "eval_metrics.py")

ACTIONS = policy.ACTIONS
HOLD_INDEX = policy.HOLD_INDEX
ACTION_INDEX = {action: index for index, action in enumerate(ACTIONS)}
ROTATE_INDICES = [index for action, index in ACTION_INDEX.items() if action != "HOLD"]
CAT_FEATURES = policy.BASE_CAT + policy.ENEMY_CAT
NUM_FEATURES = policy.BASE_NUM + policy.ENEMY_NUM + list(missing.INDICATORS.values())


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_split(split: dict, data_path: Path) -> None:
    if split.get("dataset_sha256") != file_sha256(data_path):
        raise SystemExit(
            "dataset hash does not match the split file; re-run make_splits.py "
            "after changing the dataset"
        )
    canonical = {
        key: split[key]
        for key in ("train", "val", "test", "seed", "dataset_sha256")
    }
    expected = hashlib.sha256(
        json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if split.get("split_sha256") != expected:
        raise SystemExit("split_sha256 does not match the split contents")


def action_codes(df: pd.DataFrame) -> np.ndarray:
    return df["action"].map(ACTION_INDEX).to_numpy(dtype=int)


def encode_frame(
    df: pd.DataFrame,
    categories: dict[str, list[str]],
    medians: dict[str, float],
) -> pd.DataFrame:
    frame = missing.impute_numeric(df, medians)
    encoded = frame[CAT_FEATURES + NUM_FEATURES].copy()
    for column in CAT_FEATURES:
        mapping = {
            value: index for index, value in enumerate(categories[column])
        }
        encoded[column] = (
            encoded[column].astype(str).map(mapping).fillna(-1).astype(int)
        )
    return encoded


def train_single(
    train: pd.DataFrame,
    categories: dict[str, list[str]],
    medians: dict[str, float],
) -> RandomForestClassifier:
    X = encode_frame(train, categories, medians)
    y = action_codes(train)
    return RandomForestClassifier(
        n_estimators=300,
        max_depth=6,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    ).fit(X, y)


def train_two_stage(
    train: pd.DataFrame,
    categories: dict[str, list[str]],
    medians: dict[str, float],
) -> tuple[RandomForestClassifier, RandomForestClassifier]:
    X = encode_frame(train, categories, medians)
    y = action_codes(train)
    y_rotate = (y != HOLD_INDEX).astype(int)
    stage1 = RandomForestClassifier(
        n_estimators=300,
        max_depth=6,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    ).fit(X, y_rotate)
    stage2 = RandomForestClassifier(
        n_estimators=300,
        max_depth=6,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    ).fit(X[y_rotate == 1], y[y_rotate == 1])
    return stage1, stage2


def single_predictions(
    model: RandomForestClassifier, test: pd.DataFrame,
    categories, medians,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    X = encode_frame(test, categories, medians)
    proba = model.predict_proba(X)
    full = np.zeros((len(X), len(ACTIONS)))
    for index, action_index in enumerate(model.classes_):
        full[:, int(action_index)] = proba[:, index]
    rotate = 1.0 - full[:, HOLD_INDEX]
    rotate_proba = full[:, ROTATE_INDICES]
    rotate_proba = rotate_proba / np.maximum(
        rotate_proba.sum(axis=1, keepdims=True), 1e-9
    )
    order = np.argsort(-rotate_proba, axis=1)
    dest_top1 = np.asarray(ROTATE_INDICES)[order[:, 0]]
    dest_top2 = np.asarray(ROTATE_INDICES)[order[:, :2]]
    return rotate, dest_top1, dest_top2


def two_stage_predictions(
    stage1: RandomForestClassifier,
    stage2: RandomForestClassifier,
    test: pd.DataFrame,
    categories,
    medians,
    threshold: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    X = encode_frame(test, categories, medians)
    rotate = stage1.predict_proba(X)[:, list(stage1.classes_).index(1)]
    proba = stage2.predict_proba(X)
    order = np.argsort(-proba, axis=1)
    dest_top1 = np.asarray(stage2.classes_)[order[:, 0]]
    dest_top2 = np.asarray(stage2.classes_)[order[:, :2]]
    return rotate, dest_top1, dest_top2


def bootstrap_topk(
    truth: np.ndarray,
    top1: np.ndarray,
    top2: np.ndarray,
    *,
    n_boot: int,
    seed: int = 42,
) -> dict[str, tuple[float | None, float | None]]:
    if not len(truth):
        return {"top1": (None, None), "top2": (None, None)}
    rng = np.random.default_rng(seed)
    one: list[float] = []
    two: list[float] = []
    for _ in range(n_boot):
        indices = rng.integers(0, len(truth), len(truth))
        one.append(float((top1[indices] == truth[indices]).mean()))
        two.append(
            float(np.any(top2[indices] == truth[indices, None], axis=1).mean())
        )
    return {
        "top1": tuple(float(v) for v in np.percentile(one, [2.5, 97.5])),
        "top2": tuple(float(v) for v in np.percentile(two, [2.5, 97.5])),
    }


def evaluate_predictions(
    test: pd.DataFrame,
    rotate: np.ndarray,
    dest_top1: np.ndarray,
    dest_top2: np.ndarray,
    *,
    threshold: float,
    n_boot: int,
) -> dict:
    y_action = action_codes(test)
    y_rotate = (y_action != HOLD_INDEX).astype(int)
    base = {
        "stage1_ap": float(average_precision_score(y_rotate, rotate)),
        "stage1_auc": float(roc_auc_score(y_rotate, rotate)),
        "stage1_brier": float(brier_score_loss(y_rotate, rotate)),
        "stage1_ece": float(metrics.expected_calibration_error(y_rotate, rotate)),
    }
    binary = metrics.binary_rotation_metrics(y_rotate, rotate, threshold)
    base.update(
        {
            "rotation_precision": binary["precision"],
            "rotation_recall": binary["recall"],
            "false_rotation": binary["false_rotation"],
            "missed_rotation": binary["missed_rotation"],
        }
    )

    rotate_mask = y_rotate == 1
    truth = y_action[rotate_mask]
    top1 = dest_top1[rotate_mask]
    top2 = dest_top2[rotate_mask]
    base["stage2_top1"] = float((top1 == truth).mean()) if len(truth) else float("nan")
    base["stage2_top2"] = (
        float(np.any(top2 == truth[:, None], axis=1).mean())
        if len(truth)
        else float("nan")
    )

    ci = {
        "stage1_ap": metrics.bootstrap_ci(
            average_precision_score, y_rotate, rotate, n_boot=n_boot
        ),
        "stage1_auc": metrics.bootstrap_ci(
            roc_auc_score, y_rotate, rotate, n_boot=n_boot
        ),
        "stage1_brier": metrics.bootstrap_ci(
            brier_score_loss, y_rotate, rotate, n_boot=n_boot
        ),
        "stage1_ece": metrics.bootstrap_ci(
            metrics.expected_calibration_error, y_rotate, rotate, n_boot=n_boot
        ),
        "rotation_precision": metrics.bootstrap_ci(
            lambda y, p: metrics.binary_rotation_metrics(y, p, threshold)["precision"],
            y_rotate,
            rotate,
            n_boot=n_boot,
        ),
        "rotation_recall": metrics.bootstrap_ci(
            lambda y, p: metrics.binary_rotation_metrics(y, p, threshold)["recall"],
            y_rotate,
            rotate,
            n_boot=n_boot,
        ),
        "false_rotation": metrics.bootstrap_ci(
            lambda y, p: metrics.binary_rotation_metrics(y, p, threshold)[
                "false_rotation"
            ],
            y_rotate,
            rotate,
            n_boot=n_boot,
        ),
        "missed_rotation": metrics.bootstrap_ci(
            lambda y, p: metrics.binary_rotation_metrics(y, p, threshold)[
                "missed_rotation"
            ],
            y_rotate,
            rotate,
            n_boot=n_boot,
        ),
    }
    topk = bootstrap_topk(truth, top1, top2, n_boot=n_boot)
    ci["stage2_top1"] = topk["top1"]
    ci["stage2_top2"] = topk["top2"]
    return {"metrics": base, "ci": ci, "test_rotations": int(len(truth))}


def majority_hold(test: pd.DataFrame, threshold: float, n_boot: int) -> dict:
    y_action = action_codes(test)
    y_rotate = (y_action != HOLD_INDEX).astype(int)
    rotate = np.zeros(len(test))
    top1 = np.full(len(test), HOLD_INDEX)
    top2 = np.stack([top1, top1], axis=1)
    return evaluate_predictions(
        test, rotate, top1, top2, threshold=threshold, n_boot=n_boot
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--split", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--threshold", type=float, default=0.6)
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()

    split = json.loads(args.split.read_text(encoding="utf-8"))
    verify_split(split, args.data)
    df = pd.read_parquet(args.data)
    train = df[df["match_id"].isin(split["train"])].reset_index(drop=True)
    test = df[df["match_id"].isin(split["test"])].reset_index(drop=True)
    train = missing.add_missing_indicators(train)
    test = missing.add_missing_indicators(test)

    categories = {
        column: sorted(train[column].astype(str).unique().tolist())
        for column in CAT_FEATURES
    }
    medians = missing.missing_medians(train, NUM_FEATURES)

    models: dict[str, dict] = {}
    models["majority_hold"] = majority_hold(test, args.threshold, args.bootstrap)

    single = train_single(train, categories, medians)
    rotate, top1, top2 = single_predictions(single, test, categories, medians)
    models["single_stage_rf"] = evaluate_predictions(
        test, rotate, top1, top2, threshold=args.threshold, n_boot=args.bootstrap
    )

    stage1, stage2 = train_two_stage(train, categories, medians)
    rotate, top1, top2 = two_stage_predictions(
        stage1, stage2, test, categories, medians, args.threshold
    )
    models["two_stage_rf"] = evaluate_predictions(
        test, rotate, top1, top2, threshold=args.threshold, n_boot=args.bootstrap
    )

    missing_train = missing.simulate_missing(
        train, missing.DEFAULT_TRAIN_RATES, seed=42
    )
    stage1_m, stage2_m = train_two_stage(missing_train, categories, medians)
    test_live = missing.simulate_missing(
        test, missing.DEFAULT_LIVE_RATES, seed=1000
    )
    rotate, top1, top2 = two_stage_predictions(
        stage1_m, stage2_m, test_live, categories, medians, args.threshold
    )
    models["two_stage_rf_missing_live"] = evaluate_predictions(
        test_live, rotate, top1, top2, threshold=args.threshold, n_boot=args.bootstrap
    )

    rotate, top1, top2 = two_stage_predictions(
        stage1_m, stage2_m, test, categories, medians, args.threshold
    )
    models["two_stage_rf_missing_complete"] = evaluate_predictions(
        test, rotate, top1, top2, threshold=args.threshold, n_boot=args.bootstrap
    )

    payload = {
        "dataset": str(args.data),
        "dataset_sha256": split["dataset_sha256"],
        "split_sha256": split["split_sha256"],
        "rows": int(len(df)),
        "matches": int(df["match_id"].nunique()),
        "split": {
            "train_matches": split["train"],
            "val_matches": split["val"],
            "test_matches": split["test"],
            "train_rows": int(len(train)),
            "test_rows": int(len(test)),
            "test_rotations": models["two_stage_rf"]["test_rotations"],
        },
        "threshold": args.threshold,
        "bootstrap": {
            "n_boot": args.bootstrap,
            "method": "row resampling; percentile 95% CI",
            "note": (
                "The test split has two matches; match-clustered intervals are "
                "not identifiable. Treat row CIs as optimistic about sampling "
                "independence."
            ),
        },
        "models": models,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "baselines_5s.json"
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    columns = [
        ("stage1_ap", "AP"),
        ("stage1_auc", "AUC"),
        ("stage1_brier", "Brier"),
        ("stage1_ece", "ECE"),
        ("rotation_precision", "Rot P"),
        ("rotation_recall", "Rot R"),
        ("stage2_top1", "Top-1"),
        ("stage2_top2", "Top-2"),
    ]
    lines = [
        "| model | " + " | ".join(label for _, label in columns) + " |",
        "|---|" + "---:|" * len(columns),
    ]
    print(f"{'model':>30}", " ".join(f"{label:>12}" for _, label in columns))
    for name, result in models.items():
        values = result["metrics"]
        cells = []
        rendered = []
        for key, _ in columns:
            value = values[key]
            low, high = result["ci"].get(key, (None, None))
            cells.append(
                f"{value:.3f}"
                + (f" [{low:.3f}, {high:.3f}]" if low is not None else "")
            )
            rendered.append(f"{value:>12.3f}")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
        print(f"{name:>30}", " ".join(rendered))

    md_path = args.output_dir / "baselines_5s.md"
    md_path.write_text(
        "# Rotation baseline table (fixed match split, W4)\n\n"
        f"- rows: {payload['rows']}, matches: {payload['matches']}\n"
        f"- test: {len(split['test'])} matches, {payload['split']['test_rows']} rows, "
        f"{payload['split']['test_rotations']} rotations\n"
        f"- threshold: {args.threshold}; bootstrap: {args.bootstrap} row resamples\n"
        f"- dataset SHA-256: `{payload['dataset_sha256']}`\n"
        f"- split SHA-256: `{payload['split_sha256']}`\n\n"
        + "\n".join(lines)
        + "\n\nRow-bootstrap CIs ignore match clustering; the test split has only "
        "two matches, so these intervals are optimistic about independence.\n",
        encoding="utf-8",
    )
    print(f"wrote {json_path}")
    print(f"wrote {md_path}")


if __name__ == "__main__":
    main()
