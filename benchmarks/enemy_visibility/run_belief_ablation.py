"""W7 pilot: decayed last-seen occupancy (belief state) ablation.

Four feature sets, evaluated with 5-fold GroupKFold OOF predictions:

1. ``no_missing_no_belief``: the 40 original features;
2. ``missing_only``: + the three W2 missing indicators;
3. ``belief_only``: + decayed last-seen area occupancy;
4. ``belief_and_missing``: both.

All groups see the same simulated live missingness; groups without indicators
still impute medians, so the comparison isolates the indicator information.
Belief features are derived from demo visibility and are always observed.

The dataset is the pilot 3,792 rows / 9 matches; results are directional, not
the final W7 claim.

Run:
    .venv/Scripts/python.exe benchmarks/enemy_visibility/run_belief_ablation.py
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
DEFAULT_DATA = PROJECT_ROOT / "data" / "enemy_visibility" / "event_decisions_5s_belief.parquet"
DEFAULT_OUTPUT = PROJECT_ROOT / "results" / "enemy_visibility" / "belief_ablation_5s.json"


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


policy = _load("event_policy", "run_event_policy.py")
missing = _load("w2_missing", "missing.py")
metrics = _load("w4_metrics", "eval_metrics.py")

ACTIONS = policy.ACTIONS
HOLD_INDEX = policy.HOLD_INDEX
ACTION_INDEX = {action: index for index, action in enumerate(ACTIONS)}
CAT_FEATURES = policy.BASE_CAT + policy.ENEMY_CAT
BASE_NUM = policy.BASE_NUM + policy.ENEMY_NUM
BELIEF_NUM = [
    "belief_A",
    "belief_B",
    "belief_Mid",
    "belief_CT",
    "belief_other",
    "belief_seen_fraction",
    "unseen_duration_mean",
    "unseen_duration_max",
    "never_seen_count",
]

GROUPS = {
    "no_missing_no_belief": (False, False),
    "missing_only": (True, False),
    "belief_only": (False, True),
    "belief_and_missing": (True, True),
}


def encode_frame(
    frame: pd.DataFrame,
    categories: dict[str, list[str]],
    medians: dict[str, float],
    feature_num: list[str],
) -> pd.DataFrame:
    imputed = missing.impute_numeric(frame, medians)
    encoded = imputed[CAT_FEATURES + feature_num].copy()
    for column in CAT_FEATURES:
        mapping = {
            value: index for index, value in enumerate(categories[column])
        }
        encoded[column] = (
            encoded[column].astype(str).map(mapping).fillna(-1).astype(int)
        )
    return encoded


def fit_and_predict(
    train: pd.DataFrame,
    test: pd.DataFrame,
    *,
    use_missing: bool,
    use_belief: bool,
    seed: int,
    fold: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.Series, np.ndarray]:
    feature_num = BASE_NUM + (BELIEF_NUM if use_belief else [])
    if use_missing:
        feature_num = feature_num + list(missing.INDICATORS.values())
    # Indicators always exist so the simulator can set them; only the groups
    # that model missingness include them in the feature matrix.
    train_complete = missing.add_missing_indicators(train)
    test_complete = missing.add_missing_indicators(test)
    medians = missing.missing_medians(train_complete, feature_num)
    categories = {
        column: sorted(train_complete[column].astype(str).unique().tolist())
        for column in CAT_FEATURES
    }
    train_sim = missing.simulate_missing(
        train_complete, missing.DEFAULT_TRAIN_RATES, seed=seed
    )
    test_sim = missing.simulate_missing(
        test_complete, missing.DEFAULT_LIVE_RATES, seed=1000 + fold
    )
    X_train = encode_frame(train_sim, categories, medians, feature_num)
    X_test = encode_frame(test_sim, categories, medians, feature_num)
    y_action = test["action"].map(ACTION_INDEX).to_numpy(dtype=int)
    train_action = train["action"].map(ACTION_INDEX).to_numpy(dtype=int)
    y_rotate_train = (train_action != HOLD_INDEX).astype(int)
    stage1 = RandomForestClassifier(
        n_estimators=300,
        max_depth=6,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    ).fit(X_train, y_rotate_train)
    rotate_mask = y_rotate_train == 1
    stage2 = RandomForestClassifier(
        n_estimators=300,
        max_depth=6,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    ).fit(X_train[rotate_mask], train_action[rotate_mask])
    probability = stage1.predict_proba(X_test)[:, list(stage1.classes_).index(1)]
    proba2 = stage2.predict_proba(X_test)
    order = np.argsort(-proba2, axis=1)
    top1 = np.asarray(stage2.classes_)[order[:, 0]]
    top2 = np.asarray(stage2.classes_)[order[:, :2]]
    importance = pd.Series(stage1.feature_importances_, index=X_train.columns)
    return probability, top1, top2, importance, y_action


def bootstrap_ap_difference(
    truth: np.ndarray,
    probability_a: np.ndarray,
    probability_b: np.ndarray,
    *,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict:
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        indices = rng.integers(0, len(truth), len(truth))
        sample = truth[indices]
        if len(np.unique(sample)) < 2:
            continue
        ap_a = average_precision_score(sample, probability_a[indices])
        ap_b = average_precision_score(sample, probability_b[indices])
        diffs.append(ap_a - ap_b)
    if not diffs:
        return {"mean": None, "ci": [None, None], "p_le_zero": None}
    values = np.asarray(diffs)
    return {
        "mean": float(values.mean()),
        "ci": [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))],
        "p_le_zero": float((values <= 0).mean()),
    }


def bootstrap_ap_difference_by_match(
    truth: np.ndarray,
    probability_a: np.ndarray,
    probability_b: np.ndarray,
    matches: np.ndarray,
    *,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict:
    """Cluster bootstrap: resample matches, not rows."""
    unique = np.asarray(sorted(set(matches)))
    if len(unique) < 2:
        return {"mean": None, "ci": [None, None], "p_le_zero": None}
    indices_by_match = {
        match: np.nonzero(matches == match)[0] for match in unique
    }
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        chosen = rng.choice(unique, size=len(unique), replace=True)
        indices = np.concatenate([indices_by_match[match] for match in chosen])
        sample = truth[indices]
        if len(np.unique(sample)) < 2:
            continue
        ap_a = average_precision_score(sample, probability_a[indices])
        ap_b = average_precision_score(sample, probability_b[indices])
        diffs.append(ap_a - ap_b)
    if not diffs:
        return {"mean": None, "ci": [None, None], "p_le_zero": None}
    values = np.asarray(diffs)
    return {
        "mean": float(values.mean()),
        "ci": [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))],
        "p_le_zero": float((values <= 0).mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()

    df = pd.read_parquet(args.data)
    oof = {
        group: {
            "probability": np.zeros(len(df)),
            "top1": np.zeros(len(df), dtype=int),
            "top2": np.zeros((len(df), 2), dtype=int),
            "importance": [],
        }
        for group in GROUPS
    }
    truth = df["action"].map(ACTION_INDEX).to_numpy(dtype=int)
    folds = GroupKFold(n_splits=args.folds).split(df, groups=df["match_id"])

    for fold, (train_index, test_index) in enumerate(folds):
        train = df.iloc[train_index]
        test = df.iloc[test_index]
        for group, (use_missing, use_belief) in GROUPS.items():
            probability, top1, top2, importance, y_test = fit_and_predict(
                train,
                test,
                use_missing=use_missing,
                use_belief=use_belief,
                seed=42,
                fold=fold,
            )
            oof[group]["probability"][test_index] = probability
            oof[group]["top1"][test_index] = top1
            oof[group]["top2"][test_index] = top2
            oof[group]["importance"].append(importance)

    y_rotate = (truth != HOLD_INDEX).astype(int)
    rotation_mask = y_rotate == 1
    results = {}
    for group, data in oof.items():
        probability = data["probability"]
        top1 = data["top1"][rotation_mask]
        top2 = data["top2"][rotation_mask]
        rotate_truth = truth[rotation_mask]
        results[group] = {
            "ap": float(average_precision_score(y_rotate, probability)),
            "auc": float(roc_auc_score(y_rotate, probability)),
            "brier": float(brier_score_loss(y_rotate, probability)),
            "ece": float(metrics.expected_calibration_error(y_rotate, probability)),
            "stage2_top1": float((top1 == rotate_truth).mean()),
            "stage2_top2": float(
                np.any(top2 == rotate_truth[:, None], axis=1).mean()
            ),
            "ap_ci": metrics.bootstrap_ci(
                average_precision_score,
                y_rotate,
                probability,
                n_boot=args.bootstrap,
            ),
            "feature_importance_top20": {
                str(column): float(value)
                for column, value in pd.concat(data["importance"], axis=1)
                .mean(axis=1)
                .sort_values(ascending=False)
                .head(20)
                .items()
            },
        }

    delta = bootstrap_ap_difference(
        y_rotate,
        oof["belief_and_missing"]["probability"],
        oof["missing_only"]["probability"],
        n_boot=args.bootstrap,
    )
    match_delta = bootstrap_ap_difference_by_match(
        y_rotate,
        oof["belief_and_missing"]["probability"],
        oof["missing_only"]["probability"],
        df["match_id"].to_numpy(),
        n_boot=args.bootstrap,
    )
    payload = {
        "rows": int(len(df)),
        "matches": int(df["match_id"].nunique()),
        "folds": args.folds,
        "tau_seconds": 8.0,
        "groups": results,
        "belief_vs_missing_ap_difference": delta,
        "belief_vs_missing_ap_difference_match_bootstrap": match_delta,
        "note": (
            "Pilot on 9 matches. GroupKFold OOF predictions; row bootstrap "
            "ignores match clustering. Belief occupancy uses team-visible "
            "enemies and an 8 s exponential decay."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"rows={len(df)} matches={df['match_id'].nunique()} folds={args.folds}")
    print(f"{'group':>24} {'AP':>7} {'AP 95% CI':>18} {'AUC':>7} {'Top-1':>7}")
    for group, row in results.items():
        low, high = row["ap_ci"]
        ci = f"[{low:.3f}, {high:.3f}]" if low is not None else "n/a"
        print(
            f"{group:>24} {row['ap']:>7.3f} {ci:>18} {row['auc']:>7.3f} "
            f"{row['stage2_top1']:>7.3f}"
        )
    print(
        "belief + missing - missing AP difference (row bootstrap): "
        f"mean={delta['mean']}, CI={delta['ci']}, p(<=0)={delta['p_le_zero']}"
    )
    print(
        "belief + missing - missing AP difference (match bootstrap): "
        f"mean={match_delta['mean']}, CI={match_delta['ci']}, "
        f"p(<=0)={match_delta['p_le_zero']}"
    )
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
