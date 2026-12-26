"""ML pipeline: Isolation Forest, threshold-breach forecasting, evaluation, and explainability."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.metrics import average_precision_score, precision_score, recall_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from src.models.baselines import persistence_forecast_breach, rule_threshold_breach

FEATURE_BASE_COLS = ["ph", "turbidity", "tds", "temperature", "dissolved_oxygen"]


def build_features(df: pd.DataFrame, window: int = 8) -> pd.DataFrame:
    """Create causal (no-leakage) rolling & lag features."""
    feats = pd.DataFrame(index=df.index)
    for col in FEATURE_BASE_COLS:
        if col not in df.columns:
            continue
        s = df[col].ffill().bfill()
        feats[col] = s
        feats[f"{col}_roll_mean"] = s.rolling(window=window, min_periods=1).mean()
        feats[f"{col}_roll_std"] = s.rolling(window=window, min_periods=1).std().fillna(0.0)
        feats[f"{col}_diff1"] = s.diff(1).fillna(0.0)
    return feats


def build_future_breach_target(
    df: pd.DataFrame,
    horizon_steps: int = 8,
    use_case: str = "drinking",
) -> pd.Series:
    """Target = 1 if any threshold breach occurs in (t+1 .. t+horizon_steps]."""
    breach = rule_threshold_breach(df, use_case=use_case).astype(int)
    future = pd.Series(0, index=df.index)
    for step in range(1, horizon_steps + 1):
        future = future | breach.shift(-step, fill_value=0)
    return future


@dataclass
class EvalMetrics:
    model_name: str
    precision: float
    recall: float
    pr_auc: float
    false_alarms_per_week: float
    mean_lead_time_steps: float
    is_synthetic: bool


def evaluate_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    model_name: str,
    is_synthetic: bool,
    threshold: float = 0.5,
    steps_per_week: int = 672,
) -> EvalMetrics:
    y_pred = (y_prob >= threshold).astype(int)
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    pr_auc = float(average_precision_score(y_true, y_prob)) if y_true.sum() > 0 else 0.0

    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    weeks = max(len(y_true) / steps_per_week, 1e-6)
    fa_per_week = float(fp / weeks)

    # Warning lead time: for true positives, how many steps before the actual breach starts
    lead_times = []
    in_event = False
    for i in range(len(y_true)):
        if y_true[i] == 1 and not in_event:
            in_event = True
            # look back up to 8 steps for earliest positive prediction
            lookback = y_pred[max(0, i - 8) : i + 1]
            if lookback.any():
                first_pos = int(np.argmax(lookback))
                lead_times.append(len(lookback) - 1 - first_pos)
        elif y_true[i] == 0:
            in_event = False
    mean_lead = float(np.mean(lead_times)) if lead_times else 0.0

    return EvalMetrics(
        model_name=model_name,
        precision=prec,
        recall=rec,
        pr_auc=pr_auc,
        false_alarms_per_week=fa_per_week,
        mean_lead_time_steps=mean_lead,
        is_synthetic=is_synthetic,
    )


def train_and_compare(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    use_case: str = "drinking",
    horizon_steps: int = 8,
    is_synthetic: bool = True,
) -> dict:
    """Train Isolation Forest, Gradient Boosting (LightGBM-equivalent), and MLP; compare vs persistence."""
    X_train = build_features(train_df)
    y_train = build_future_breach_target(train_df, horizon_steps=horizon_steps, use_case=use_case).values

    X_test = build_features(test_df)
    y_test = build_future_breach_target(test_df, horizon_steps=horizon_steps, use_case=use_case).values

    # 1. Isolation Forest (unsupervised anomaly score)
    iso = IsolationForest(contamination=0.05, random_state=42)
    iso.fit(X_train)
    iso_scores = -iso.decision_function(X_test)
    iso_prob = 1.0 / (1.0 + np.exp(-iso_scores))

    # 2. Persistence baseline
    persist_prob = persistence_forecast_breach(test_df, use_case=use_case).values

    # 3. Gradient Boosting (LightGBM if available, else HistGradientBoostingClassifier)
    try:
        import lightgbm as lgb  # type: ignore

        gb_model = lgb.LGBMClassifier(n_estimators=80, max_depth=4, random_state=42, verbose=-1)
    except Exception:
        gb_model = HistGradientBoostingClassifier(max_iter=80, max_depth=4, random_state=42)

    gb_model.fit(X_train, y_train)
    gb_prob = gb_model.predict_proba(X_test)[:, 1]

    # 4. Small neural net (MLP)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    mlp = MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=150, random_state=42)
    mlp.fit(X_train_s, y_train)
    mlp_prob = mlp.predict_proba(X_test_s)[:, 1]

    metrics = [
        evaluate_predictions(y_test, persist_prob, "persistence", is_synthetic),
        evaluate_predictions(y_test, iso_prob, "isolation_forest", is_synthetic),
        evaluate_predictions(y_test, gb_prob, "gradient_boosting", is_synthetic),
        evaluate_predictions(y_test, mlp_prob, "mlp_neural", is_synthetic),
    ]

    # Keep complex model only if it beats persistence & gradient boosting on PR-AUC
    best_model_name = max(metrics, key=lambda m: m.pr_auc).model_name

    return {
        "metrics": metrics,
        "selected_model": best_model_name,
        "gb_model": gb_model,
        "feature_names": list(X_train.columns),
    }


def explain_prediction(X_row: pd.DataFrame, baseline_means: pd.Series) -> dict[str, float]:
    """Return per-feature z-like contribution explaining why an alert fired."""
    diffs = (X_row.iloc[0] - baseline_means).to_dict()
    # Return top 5 absolute contributors
    sorted_items = sorted(diffs.items(), key=lambda kv: abs(kv[1]), reverse=True)[:5]
    return {k: round(float(v), 4) for k, v in sorted_items}
