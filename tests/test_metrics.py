"""Known-answer and Fairlearn cross-check tests for audit/metrics.py."""

import numpy as np
import pytest
from fairlearn.metrics import (
    demographic_parity_difference,
    demographic_parity_ratio,
    equalized_odds_difference,
)

from audit.metrics import METRICS, fairness_metrics, group_metrics, metrics_for

# 10 rows, worked out by hand:
#   A: sel 3/5, acc 3/5, TPR 2/3, FPR 1/2, precision 2/3
#   B: sel 1/5, acc 4/5, TPR 1/2, FPR 0,   precision 1
#   DP = 0.4, DI = 0.2 / 0.6 = 1/3, EO = max(1/6, 1/2) = 0.5
GROUPS = ["A"] * 5 + ["B"] * 5
Y_TRUE = [1, 1, 0, 0, 1, 1, 0, 0, 0, 1]
Y_PRED = [1, 1, 1, 0, 0, 1, 0, 0, 0, 0]


def _metric(key):
    return next(m for m in METRICS["binary"] if m.key == key)


def test_group_metrics_known_answer():
    by_group = {g.group: g for g in group_metrics(Y_TRUE, Y_PRED, GROUPS)}
    a, b = by_group["A"], by_group["B"]
    assert a.n == b.n == 5
    assert a.values == pytest.approx(
        {"selection_rate": 0.6, "accuracy": 0.6, "tpr": 2 / 3, "fpr": 0.5, "precision": 2 / 3})
    assert b.values == pytest.approx(
        {"selection_rate": 0.2, "accuracy": 0.8, "tpr": 0.5, "fpr": 0.0, "precision": 1.0})


def test_fairness_metrics_known_answer():
    assert _metric("demographic_parity")(Y_TRUE, Y_PRED, GROUPS) == pytest.approx(0.4)
    assert _metric("disparate_impact")(Y_TRUE, Y_PRED, GROUPS) == pytest.approx(1 / 3)
    assert _metric("equalized_odds")(Y_TRUE, Y_PRED, GROUPS) == pytest.approx(0.5)


def test_audit_result_identifies_groups():
    result = fairness_metrics(Y_TRUE, Y_PRED, GROUPS, n_boot=50)
    assert (result.privileged, result.unprivileged) == ("A", "B")
    assert [m.key for m in result.metrics] == [m.key for m in METRICS["binary"]]
    assert result.metric("disparate_impact").value == pytest.approx(1 / 3)
    assert all(m.min_group_n == 5 for m in result.metrics)


def test_undefined_rates_are_nan_not_errors():
    # Group B has no true positives, so its TPR is undefined.
    gm = {g.group: g for g in group_metrics([1, 0, 0, 0], [1, 0, 1, 0], ["A", "A", "B", "B"])}
    assert np.isnan(gm["B"].values["tpr"])


def test_unsupported_task_type_raises():
    with pytest.raises(NotImplementedError, match="regression"):
        metrics_for("regression")


@pytest.mark.slow
def test_matches_fairlearn_on_adult(adult):
    _, sp, model = adult
    y_pred = model.predict(sp.X_test)
    args = (sp.y_test, y_pred)
    kw = {"sensitive_features": sp.s_test}
    assert _metric("demographic_parity")(*args, sp.s_test) == pytest.approx(
        demographic_parity_difference(*args, **kw), abs=1e-6)
    assert _metric("disparate_impact")(*args, sp.s_test) == pytest.approx(
        demographic_parity_ratio(*args, **kw), abs=1e-6)
    assert _metric("equalized_odds")(*args, sp.s_test) == pytest.approx(
        equalized_odds_difference(*args, **kw), abs=1e-6)
