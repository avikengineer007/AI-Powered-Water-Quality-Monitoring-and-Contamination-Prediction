"""Phase 4 tests: time-based split, held-out site, model comparison, and explanations."""

from src.data.usgs_fetcher import generate_synthetic_baseline
from src.models.ml_pipeline import build_features, explain_prediction, train_and_compare
from src.simulator.simulator import inject_labeled_events


def test_ml_pipeline_time_and_site_split():
    # Train on site 1, evaluate on held-out site 2
    train_df = inject_labeled_events(
        generate_synthetic_baseline(site_id="SITE_A", n_steps=400, seed=10), seed=10
    )
    test_df = inject_labeled_events(
        generate_synthetic_baseline(site_id="SITE_B_HELDOUT", n_steps=300, seed=20), seed=20
    )

    result = train_and_compare(train_df, test_df, use_case="drinking", is_synthetic=True)
    metrics = result["metrics"]
    assert len(metrics) == 4
    for m in metrics:
        assert m.is_synthetic is True
        assert 0.0 <= m.pr_auc <= 1.0
        assert 0.0 <= m.precision <= 1.0
        assert 0.0 <= m.recall <= 1.0

    X_test = build_features(test_df)
    expl = explain_prediction(X_test.iloc[[0]], X_test.mean())
    assert len(expl) == 5
