"""Tests for reweighing, ThresholdOptimizer, and the trade-off curve."""

import numpy as np
import pandas as pd
import pytest

from audit.data_loader import split
from audit.mitigation import reweigh, reweighing_weights, threshold_optimize, tradeoff_curve
from models.train_models import build_pipeline
from tests.conftest import make_synthetic


def test_reweighing_makes_label_independent_of_group():
    s = pd.Series(["A"] * 80 + ["B"] * 20)
    y = pd.Series([1] * 60 + [0] * 20 + [1] * 5 + [0] * 15)
    w = reweighing_weights(y, s)
    weighted_rate = {g: np.average(y[s == g], weights=w[s == g]) for g in ("A", "B")}
    assert weighted_rate["A"] == pytest.approx(weighted_rate["B"])
    assert weighted_rate["A"] == pytest.approx(y.mean())


@pytest.fixture(scope="module")
def biased():
    df, spec = make_synthetic(direct=2.0, seed=2)
    sp = split(df, spec)
    model = build_pipeline(spec, "logreg").fit(sp.X_train, sp.y_train)
    return spec, sp, model


def test_threshold_optimizer_moves_di_toward_one(biased):
    _, sp, model = biased
    result = threshold_optimize(model, sp, n_boot=100)
    before = result.before.metric("disparate_impact").value
    after = result.after.metric("disparate_impact").value
    assert before < 0.8 < after
    assert "accuracy" in result.performance_after


def test_reweighing_reduces_gap(biased):
    spec, sp, _ = biased
    result = reweigh(spec, sp, "logreg", n_boot=100)
    assert (result.after.metric("demographic_parity").value
            < result.before.metric("demographic_parity").value)


def test_tradeoff_curve(biased):
    _, sp, model = biased
    curve = tradeoff_curve(model, sp, grid=[0.0, 0.1])
    assert list(curve["setting"]) == ["original model", "tolerance 0", "tolerance 0.1"]
    assert {"accuracy", "disparate_impact", "demographic_parity", "equalized_odds"} <= set(curve)
    assert curve.loc[1, "disparate_impact"] > curve.loc[0, "disparate_impact"]
