"""Tests for the counterfactual flip test and individual explanations."""

from audit.counterfactual import explain_individual, flip_rate
from audit.data_loader import split
from models.train_models import build_pipeline
from tests.conftest import make_synthetic


def test_flip_rate_is_zero_without_sensitive_column(synthetic, synthetic_models):
    _, _, sp = synthetic
    _, without_s = synthetic_models
    result = flip_rate(without_s, sp.X_test, "sex")
    assert result.flip_rate == 0.0
    assert result.example_ids == []
    assert set(result.flips_by_direction) == {"F→M", "M→F"}


def test_flip_rate_detects_direct_use():
    df, spec = make_synthetic(direct=3.0, seed=1)
    sp = split(df, spec)
    model = build_pipeline(spec, "logreg").fit(sp.X_train, sp.y_train)
    result = flip_rate(model, sp.X_test, "sex")
    assert result.flip_rate > 0.1
    assert result.n == len(sp.X_test)
    assert 0 < len(result.example_ids) <= 10


def test_explain_individual(synthetic, synthetic_models):
    _, _, sp = synthetic
    model, _ = synthetic_models
    row_id = sp.X_test.index[0]
    out = explain_individual(model, sp.X_test, row_id, "sex", background=sp.X_train, top_n=3)
    assert out["row_id"] == row_id
    assert out["prediction"] in (0, 1)
    assert 0 <= out["probability"] <= 1
    assert len(out["top_features"]) == 3
    other = "M" if out["group"] == "F" else "F"
    assert set(out["flipped"]) == {other}
