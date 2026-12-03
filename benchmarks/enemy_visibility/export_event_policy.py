"""Train the 5 s event policy on all demos and export a pure-Python artifact.

The live server must run without scikit-learn, so the two random forests are
serialised tree-by-tree into JSON. `live/rotation_policy.py` implements the
same traversal in the standard library.

The artifact contains:
- feature order, categorical mappings and numeric medians;
- stage 1 (ROTATE vs HOLD) trees and threshold;
- stage 2 (destination) trees and class order;
- metadata used by the live page and the shadow log.

Run:
    uv run --with numpy --with pandas --with pyarrow --with scikit-learn \
        python benchmarks/enemy_visibility/export_event_policy.py
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "enemy_visibility" / "event_decisions_5s.parquet"
DEFAULT_OUTPUT = PROJECT_ROOT / "live" / "models" / "rotation_policy.json"

_spec = importlib.util.spec_from_file_location(
    "event_policy", HERE / "run_event_policy.py"
)
policy = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(policy)

_spec_bd = importlib.util.spec_from_file_location(
    "enemy_build_dataset", HERE / "build_dataset.py"
)
build_dataset = importlib.util.module_from_spec(_spec_bd)
assert _spec_bd.loader is not None
_spec_bd.loader.exec_module(build_dataset)

_spec_missing = importlib.util.spec_from_file_location(
    "enemy_missing", HERE / "missing.py"
)
missing = importlib.util.module_from_spec(_spec_missing)
assert _spec_missing.loader is not None
_spec_missing.loader.exec_module(missing)

ACTIONS = policy.ACTIONS
HOLD_INDEX = policy.HOLD_INDEX
CAT_FEATURES = policy.BASE_CAT + policy.ENEMY_CAT
NUM_FEATURES = policy.BASE_NUM + policy.ENEMY_NUM + list(missing.INDICATORS.values())


def export_tree(estimator) -> dict:
    tree = estimator.tree_
    return {
        "feature": tree.feature.tolist(),
        "threshold": [float(value) for value in tree.threshold],
        "left": tree.children_left.tolist(),
        "right": tree.children_right.tolist(),
        "value": tree.value[:, 0, :].tolist(),
    }


def export_forest(estimator) -> list[dict]:
    return [export_tree(step) for step in estimator.estimators_]


def encode_frame(
    frame: pd.DataFrame,
    cat_mappings: dict[str, list[str]],
    medians: dict[str, float],
) -> pd.DataFrame:
    imputed = missing.impute_numeric(frame, medians)
    encoded = imputed[CAT_FEATURES + NUM_FEATURES].copy()
    for column in CAT_FEATURES:
        mapping = {
            value: index for index, value in enumerate(cat_mappings[column])
        }
        encoded[column] = (
            encoded[column].astype(str).map(mapping).fillna(-1).astype(int)
        )
    return encoded


def _logit(probabilities: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(probabilities, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(clipped / (1.0 - clipped))


def fit_platt(probabilities: np.ndarray, labels: np.ndarray) -> dict:
    model = LogisticRegression(C=1e6, max_iter=1000, solver="lbfgs")
    model.fit(_logit(probabilities).reshape(-1, 1), labels)
    return {
        "method": "platt",
        "a": float(model.coef_[0, 0]),
        "b": float(model.intercept_[0]),
    }


def apply_platt(probabilities: np.ndarray, calibration: dict) -> np.ndarray:
    z = calibration["a"] * _logit(probabilities) + calibration["b"]
    return 1.0 / (1.0 + np.exp(-z))


def select_threshold(
    probabilities: np.ndarray,
    labels: np.ndarray,
    cost_false_rotation: float,
    cost_missed_rotation: float,
) -> dict:
    best = None
    for threshold in np.linspace(0.05, 0.95, 91):
        predicted = probabilities >= threshold
        fp = int((predicted & (labels == 0)).sum())
        fn = int((~predicted & (labels == 1)).sum())
        cost = cost_false_rotation * fp + cost_missed_rotation * fn
        if best is None or cost < best["cost"]:
            best = {
                "threshold": float(threshold),
                "cost": float(cost),
                "false_rotation": fp,
                "missed_rotation": fn,
            }
    return best or {"threshold": 0.6, "cost": 0.0, "false_rotation": 0, "missed_rotation": 0}


def oof_stage1(
    frame: pd.DataFrame,
    cat_mappings: dict[str, list[str]],
    medians: dict[str, float],
    train_rates: dict[str, float],
    *,
    seed: int,
    trees: int,
) -> tuple[np.ndarray, np.ndarray]:
    probabilities = np.zeros(len(frame), dtype=float)
    labels = np.zeros(len(frame), dtype=int)
    action_codes = (
        frame["action"].astype(pd.CategoricalDtype(ACTIONS, ordered=True)).cat.codes
    )
    folds = GroupKFold(n_splits=min(5, frame["match_id"].nunique()))
    for fold, (train_index, test_index) in enumerate(
        folds.split(frame, groups=frame["match_id"])
    ):
        train = missing.simulate_missing(
            frame.iloc[train_index], train_rates, seed=seed + fold
        )
        X_train = encode_frame(train, cat_mappings, medians)
        y_train = (action_codes.iloc[train_index] != HOLD_INDEX).to_numpy(dtype=int)
        model = RandomForestClassifier(
            n_estimators=trees,
            max_depth=6,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ).fit(X_train, y_train)
        X_test = encode_frame(frame.iloc[test_index], cat_mappings, medians)
        probabilities[test_index] = model.predict_proba(X_test)[
            :, list(model.classes_).index(1)
        ]
        labels[test_index] = (
            action_codes.iloc[test_index] != HOLD_INDEX
        ).to_numpy(dtype=int)
    return probabilities, labels


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--trees", type=int, default=200)
    parser.add_argument("--threshold", type=float, default=0.6)
    parser.add_argument(
        "--no-missing-sim",
        action="store_true",
        help="Train on complete observations instead of simulating live missingness.",
    )
    parser.add_argument(
        "--team-health-missing-rate",
        type=float,
        default=missing.DEFAULT_TRAIN_RATES["team_health"],
    )
    parser.add_argument(
        "--enemy-alive-missing-rate",
        type=float,
        default=missing.DEFAULT_TRAIN_RATES["enemy_alive"],
    )
    parser.add_argument(
        "--ct-alive-missing-rate",
        type=float,
        default=missing.DEFAULT_TRAIN_RATES["ct_alive"],
    )
    parser.add_argument("--missing-seed", type=int, default=42)
    parser.add_argument(
        "--no-calibrate",
        action="store_true",
        help="Keep the raw probabilities and the fixed --threshold.",
    )
    parser.add_argument("--cost-false-rotation", type=float, default=1.0)
    parser.add_argument("--cost-missed-rotation", type=float, default=2.0)
    args = parser.parse_args()

    raw = pd.read_parquet(args.data)
    df_complete = missing.add_missing_indicators(raw)
    # Medians come from complete data so they also define live imputation.
    medians = missing.missing_medians(df_complete, NUM_FEATURES)
    cat_mappings = {
        column: sorted(df_complete[column].astype(str).unique().tolist())
        for column in CAT_FEATURES
    }
    train_rates = {
        "team_health": args.team_health_missing_rate,
        "enemy_alive": args.enemy_alive_missing_rate,
        "ct_alive": args.ct_alive_missing_rate,
    }
    df = (
        df_complete
        if args.no_missing_sim
        else missing.simulate_missing(
            df_complete, train_rates, seed=args.missing_seed
        )
    )
    X = encode_frame(df, cat_mappings, medians)
    y_action = (
        df["action"].astype(pd.CategoricalDtype(ACTIONS, ordered=True)).cat.codes.to_numpy()
    )
    y_rotate = (y_action != HOLD_INDEX).astype(int)

    stage1 = RandomForestClassifier(
        n_estimators=args.trees,
        max_depth=6,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    ).fit(X, y_rotate)

    rotation_mask = y_rotate == 1
    stage2 = RandomForestClassifier(
        n_estimators=args.trees,
        max_depth=6,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    ).fit(X[rotation_mask], y_action[rotation_mask])

    num_medians = {column: float(medians[column]) for column in NUM_FEATURES}

    calibration = None
    threshold = float(args.threshold)
    threshold_selection = None
    if not args.no_calibrate:
        oof_probabilities, oof_labels = oof_stage1(
            df_complete,
            cat_mappings,
            medians,
            {} if args.no_missing_sim else train_rates,
            seed=args.missing_seed,
            trees=args.trees,
        )
        calibration = fit_platt(oof_probabilities, oof_labels)
        calibrated = apply_platt(oof_probabilities, calibration)
        threshold_selection = select_threshold(
            calibrated,
            oof_labels,
            args.cost_false_rotation,
            args.cost_missed_rotation,
        )
        threshold = float(threshold_selection["threshold"])
        threshold_selection["oof_rows"] = int(len(oof_labels))
        threshold_selection["oof_rotations"] = int(oof_labels.sum())

    # A handful of encoded rows with sklearn's outputs, used by the stdlib test
    # to prove the JSON traversal matches the trained forests.
    sample = X.sample(min(20, len(X)), random_state=0)
    stage1_sample = stage1.predict_proba(sample)[:, list(stage1.classes_).index(1)]
    stage2_sample = stage2.predict_proba(sample)
    stage2_actions = stage2.classes_[stage2_sample.argmax(axis=1)]
    parity_examples = [
        {
            "encoded": {column: float(value) for column, value in row.items()},
            "stage1_proba": float(stage1_sample[index]),
            "stage2_action": int(stage2_actions[index]),
            "stage2_proba": [float(value) for value in stage2_sample[index]],
        }
        for index, (_, row) in enumerate(sample.iterrows())
    ]

    artifact = {
        "version": 3,
        "trained_on": str(args.data),
        "trained_at": str(date.today()),
        "rows": int(len(df)),
        "matches": int(df["match_id"].nunique()),
        "horizon_seconds": float(df["horizon_seconds"].iloc[0]),
        "feature_order": CAT_FEATURES + NUM_FEATURES,
        "cat_features": CAT_FEATURES,
        "num_features": NUM_FEATURES,
        "missing_features": list(missing.INDICATORS.values()),
        "missing_simulation": {
            "enabled": not args.no_missing_sim,
            "train_rates": train_rates if not args.no_missing_sim else {},
            "seed": args.missing_seed,
            "live_rates_assumption": missing.DEFAULT_LIVE_RATES,
        },
        "cat_mappings": cat_mappings,
        "num_medians": num_medians,
        "area_centroids": {
            area: [float(value) for value in centre]
            for area, centre in build_dataset.area_centroids().items()
        },
        "stage1": {
            "classes": [int(value) for value in stage1.classes_],
            "trees": export_forest(stage1),
        },
        "stage2": {
            "classes": [int(value) for value in stage2.classes_],
            "trees": export_forest(stage2),
        },
        "threshold": threshold,
        "calibration": calibration,
        "threshold_selection": threshold_selection,
        "actions": ACTIONS,
        "parity_examples": parity_examples,
        "notes": (
            "Stage 1 predicts ROTATE vs HOLD; stage 2 predicts the destination "
            "conditional on rotating. Enemy features are radar-derived. The "
            "policy must not be used without fresh radar/teammate input. "
            "Missing numeric features are imputed with num_medians; the "
            "*_missing indicators tell the model which values were imputed."
        ),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(artifact, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )
    print(
        f"rows={len(df)} trees={args.trees} threshold={threshold} "
        f"calibration={calibration['method'] if calibration else 'none'} "
        f"size_mb={args.output.stat().st_size / 1e6:.2f}"
    )
    if threshold_selection:
        print(
            "OOF threshold: "
            f"cost={threshold_selection['cost']:.0f} "
            f"false={threshold_selection['false_rotation']} "
            f"missed={threshold_selection['missed_rotation']}"
        )
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
