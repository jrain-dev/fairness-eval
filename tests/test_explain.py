"""Tests for SHAP by group, proxy detection, gap decomposition, and proxy pathways."""

import numpy as np
import pandas as pd
import pytest

from audit.explain import (
    compute_shap,
    cramers_v,
    detect_proxies,
    explain_model,
    gap_contribution,
    proxy_pathways,
    shap_by_group,
)


def test_cramers_v_extremes():
    rng = np.random.default_rng(0)
    a = pd.Series(rng.choice(["x", "y"], size=2000))
    assert cramers_v(a, a) == pytest.approx(1.0)
    assert cramers_v(a, pd.Series(rng.choice(["p", "q"], size=2000))) < 0.1


def test_detect_proxies_finds_planted_proxy(synthetic):
    _, _, sp = synthetic
    proxies = detect_proxies(sp.X_test, sp.s_test, top_k=3, exclude=["sex"])
    assert proxies[0][0] == "proxy"
    assert proxies[0][1] > 0.7
    assert all(f != "sex" for f, _ in proxies)
    assert len(proxies) == 3


def test_shap_aggregates_one_hot_columns(synthetic, synthetic_models):
    _, _, sp = synthetic
    model, _ = synthetic_models
    values = compute_shap(model, sp.X_test, background=sp.X_train, sample=200)
    assert set(values.columns) == {"x1", "x2", "proxy", "other", "sex"}
    assert len(values) == 200
    table = shap_by_group(model, sp.X_test, sp.s_test, sample=200, background=sp.X_train)
    assert list(table.columns) == ["F", "M"]
    assert (table >= 0).all().all()


def test_gap_contributions_sum_to_output_gap(synthetic, synthetic_models):
    """SHAP is additive, so per-feature contributions sum to the mean log-odds gap."""
    _, _, sp = synthetic
    model, _ = synthetic_models
    values = compute_shap(model, sp.X_test, background=sp.X_train, sample=None)
    contrib = gap_contribution(values, sp.s_test, "M", "F")
    logits = pd.Series(model.decision_function(sp.X_test), index=sp.X_test.index)
    expected = logits[sp.s_test == "M"].mean() - logits[sp.s_test == "F"].mean()
    assert sum(contrib.values()) == pytest.approx(expected, rel=1e-6)
    assert next(iter(contrib)) == "proxy"  # planted driver comes first


def test_proxy_pathways_requires_both_conditions():
    proxies = [("a", 0.6), ("b", 0.2), ("c", 0.5)]
    contrib = {"b": 0.5, "a": 0.3, "d": 0.15, "c": 0.05, "e": -0.1}
    pathways = proxy_pathways(proxies, contrib, sensitive_in_model=False, top_n=3)
    assert [p.feature for p in pathways] == ["a"]  # b is not a proxy; c is not top-3
    assert pathways[0].gap_share == pytest.approx(0.3 / 0.9)
    assert pathways[0].sensitive_in_model is False


def test_dropping_sensitive_column_triggers_disclosure(synthetic, synthetic_models):
    _, _, sp = synthetic
    with_s, without_s = synthetic_models
    kept = explain_model(with_s, sp.X_test, "sex", True, background=sp.X_train, sample=300)
    dropped = explain_model(without_s, sp.X_test, "sex", False, background=sp.X_train, sample=300)
    assert "proxy" in [p.feature for p in dropped.pathways]
    assert dropped.bias_survives_removal
    assert not kept.bias_survives_removal
    assert dropped.gap_contrib.get("sex", 0.0) == 0.0 or "sex" not in dropped.gap_contrib


def test_random_forest_shap_is_additive(synthetic):
    """TreeExplainer path: contributions sum to the mean probability gap."""
    from models.train_models import build_pipeline

    _, spec, sp = synthetic
    model = build_pipeline(spec, "rf").fit(sp.X_train, sp.y_train)
    values = compute_shap(model, sp.X_test, sample=300)
    assert set(values.columns) == {"x1", "x2", "proxy", "other", "sex"}
    s = sp.s_test.reindex(values.index)
    proba = pd.Series(model.predict_proba(sp.X_test.loc[values.index])[:, 1], index=values.index)
    expected = proba[s == "M"].mean() - proba[s == "F"].mean()
    assert sum(gap_contribution(values, s, "M", "F").values()) == pytest.approx(expected, abs=1e-6)


def test_cramers_v_handles_zero_inflated_numeric():
    """A column that is mostly zero must not collapse to one bin and read as 0."""
    rng = np.random.default_rng(3)
    group = pd.Series(rng.choice(["F", "M"], size=4000))
    gains = pd.Series(np.where((group == "M") & (rng.random(4000) < 0.4),
                               rng.integers(1000, 9000, 4000), 0))
    assert (gains == 0).mean() > 0.75
    assert cramers_v(gains, group) > 0.3
