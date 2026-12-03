"""Evaluate missing-aware training for the 5 s rotation policy (W2/RQ2).

Compares two models on the same match-level folds:

- ``complete_model``: trained on complete observations, indicators present but
  always 0 (a baseline that never saw imputed values during training);
- ``missing_model``: trained with the live missingness simulation and the
  ``*_missing`` indicators.

Each model is evaluated twice:

- ``complete``: all features observed;
- ``live_missing``: team health always missing, enemy alive and CT alive at the
  assumed live rates (see ``missing.DEFAULT_LIVE_RATES``).

Run:
    .venv/Scripts/python.exe benchmarks/enemy_visibility/run_missing_eval.py
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[1]
DEFAULT_DATA = PROJECT_ROOT / "data" / "enemy_visibility" / "event_decisions_5s.parquet"
DEFAULT_OUTPUT = PROJECT_ROOT / "results" / "enemy_visibility" / "missing_ablation_5s.json"


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


policy = _load("event_policy", "run_event_policy.py")
missing = _load("enemy_missing", "missing.py")

ACTIONS = policy.ACTIONS
HOLD_INDEX = policy.HOLD_INDEX
CAT_FEATURES = policy.BASE_CAT + policy.ENEMY_CAT
NUM_FEATURES = policy.BASE_NUM + policy.ENEMY_NUM + list(missing.INDICATORS.values())


def encode_frame(
    df: pd.DataFrame,
    categories: dict[str, list[str]],
    medians: dict[str, float],
) -> pd.DataFrame:
    frame = missing.impute_numeric(df, medians)
    encoded = frame[CAT_FEATURES + NUM_FEATURES].copy()
    for column in CAT_FEATURES:
        encoded[column] = pd.Categorical(
            encoded[column].astype(str), categories=categories[column]
        ).codes
    return encoded


def action_codes(df: pd.DataFrame) -> np.ndarray:
    return (
        df["action"]
        .astype(pd.CategoricalDtype(ACTIONS, ordered=True))
        .cat.codes.to_numpy()
    )


def fit_models(
    train_df: pd.DataFrame,
    categories: dict[str, list[str]],
    medians: dict[str, float],
) -> tuple[RandomForestClassifier, RandomForestClassifier, pd.Series]:
    X = encode_frame(train_df, categories, medians)
    y_action = action_codes(train_df)
    y_rotate = (y_action != HOLD_INDEX).astype(int)
    stage1 = RandomForestClassifier(
        n_estimators=200,
        max_depth=6,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    ).fit(X, y_rotate)
    rotate_mask = y_rotate == 1
    stage2 = RandomForestClassifier(
        n_estimators=200,
        max_depth=6,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    ).fit(X[rotate_mask], y_action[rotate_mask])
    importance = pd.Series(stage1.feature_importances_, index=X.columns)
    return stage1, stage2, importance


def evaluate(
    stage1: RandomForestClassifier,
    stage2: RandomForestClassifier,
    test_df: pd.DataFrame,
    categories: dict[str, list[str]],
    medians: dict[str, float],
) -> dict[str, float]:
    X = encode_frame(test_df, categories, medians)
    y_action = action_codes(test_df)
    y_rotate = (y_action != HOLD_INDEX).astype(int)
    stage1_values = stage1.predict_proba(X)[:, list(stage1.classes_).index(1)]
    metrics = {
        "rows": int(len(test_df)),
        "rotations": int(y_rotate.sum()),
        "stage1_ap": float(average_precision_score(y_rotate, stage1_values)),
        "stage1_auc": float(roc_auc_score(y_rotate, stage1_values)),
        "stage1_brier": float(brier_score_loss(y_rotate, stage1_values)),
    }
    rotate_mask = y_rotate == 1
    if rotate_mask.any():
        proba = stage2.predict_proba(X[rotate_mask])
        truth = y_action[rotate_mask]
        classes = np.asarray(stage2.classes_)
        top1 = classes[proba.argmax(axis=1)]
        top2 = classes[np.argsort(-proba, axis=1)[:, :2]]
        metrics["stage2_top1"] = float((top1 == truth).mean())
        metrics["stage2_top2"] = float(
            np.any(top2 == truth[:, None], axis=1).mean()
        )
    else:
        metrics["stage2_top1"] = float("nan")
        metrics["stage2_top2"] = float("nan")
    return metrics


def aggregate(folds: list[dict[str, float]]) -> dict[str, float]:
    keys = [key for key in folds[0] if key not in {"rows", "rotations"}]
    return {
        key: float(np.nanmean([fold[key] for fold in folds])) for key in keys
    } | {
        "rows": int(sum(fold["rows"] for fold in folds)),
        "rotations": int(sum(fold["rotations"] for fold in folds)),
        "std": {
            key: float(np.nanstd([fold[key] for fold in folds])) for key in keys
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()

    df = pd.read_parquet(args.data)
    df = missing.add_missing_indicators(df)
    medians = missing.missing_medians(df, NUM_FEATURES)
    categories = {
        column: sorted(df[column].astype(str).unique().tolist())
        for column in CAT_FEATURES
    }

    splits = list(
        GroupKFold(n_splits=args.folds).split(df, groups=df["match_id"])
    )
    results: dict[str, dict[str, list[dict[str, float]]]] = {
        "complete_model": {"complete": [], "live_missing": []},
        "missing_model": {"complete": [], "live_missing": []},
    }
    importances: list[pd.Series] = []

    for fold, (train_index, test_index) in enumerate(splits):
        train = df.iloc[train_index]
        test = df.iloc[test_index]
        test_live = missing.simulate_missing(
            test, missing.DEFAULT_LIVE_RATES, seed=1000 + fold
        )
        test_complete = test

        complete_train = train
        missing_train = missing.simulate_missing(
            train, missing.DEFAULT_TRAIN_RATES, seed=100 + fold
        )
        for name, train_frame in (
            ("complete_model", complete_train),
            ("missing_model", missing_train),
        ):
            stage1, stage2, importance = fit_models(
                train_frame, categories, medians
            )
            if name == "missing_model":
                importances.append(importance)
            for condition, frame in (
                ("complete", test_complete),
                ("live_missing", test_live),
            ):
                results[name][condition].append(
                    evaluate(stage1, stage2, frame, categories, medians)
                )

    summary = {
        name: {condition: aggregate(folds) for condition, folds in by_condition.items()}
        for name, by_condition in results.items()
    }
    mean_importance = (
        pd.concat(importances, axis=1).mean(axis=1).sort_values(ascending=False)
        if importances
        else pd.Series(dtype=float)
    )
    payload = {
        "rows": int(len(df)),
        "matches": int(df["match_id"].nunique()),
        "folds": args.folds,
        "train_rates": missing.DEFAULT_TRAIN_RATES,
        "live_rates": missing.DEFAULT_LIVE_RATES,
        "results": summary,
        "feature_importance_missing_model": {
            str(column): float(value) for column, value in mean_importance.head(20).items()
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"rows={len(df)} matches={df['match_id'].nunique()} folds={args.folds}")
    print(f"{'model':>15} {'condition':>13} {'AP':>7} {'AUC':>7} {'Brier':>7} "
          f"{'top1':>7} {'top2':>7}")
    for name, by_condition in summary.items():
        for condition, metrics in by_condition.items():
            print(
                f"{name:>15} {condition:>13} "
                f"{metrics['stage1_ap']:>7.3f} {metrics['stage1_auc']:>7.3f} "
                f"{metrics['stage1_brier']:>7.3f} {metrics['stage2_top1']:>7.3f} "
                f"{metrics['stage2_top2']:>7.3f}"
            )
    if len(mean_importance):
        print("top stage-1 features (missing model):")
        for column, value in mean_importance.head(10).items():
            print(f"  {column}: {value:.4f}")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
