"""Tests for plain-language summaries (FR-20 to FR-22)."""

import pytest

from audit.metrics import fairness_metrics
from audit.summarize import (
    _METRIC_HELP,
    explain_metric,
    removal_disclosure,
    summarize,
    summarize_counterfactual,
    summarize_pathway,
)
from audit.types import (
    AuditResult,
    CounterfactualResult,
    DatasetSpec,
    ExplanationResult,
    FairnessMetric,
    GroupMetrics,
    ProxyPathway,
)

SPEC = DatasetSpec(
    name="t", target="y", sensitive_attrs=["sex"], categorical=["sex"], numeric=[],
    favorable_text="approved", group_labels={"F": "women", "M": "men"},
)


def _audit(verdicts: dict[str, str]) -> AuditResult:
    values = {"disparate_impact": (0.82, 0.70, 0.95, 0.8, True, "ratio"),
              "demographic_parity": (0.12, 0.05, 0.20, 0.1, False, "difference"),
              "equalized_odds": (0.08, 0.02, 0.15, 0.1, False, "difference")}
    metrics = [
        FairnessMetric(k, k, v, lo, hi, unit, t, verdicts[k], 140, higher)
        for k, (v, lo, hi, t, higher, unit) in values.items()
    ]
    groups = [GroupMetrics("F", 140, {"selection_rate": 0.4}),
              GroupMetrics("M", 900, {"selection_rate": 0.52})]
    return AuditResult("binary", "sex", groups, metrics, [], "M", "F")


@pytest.mark.parametrize("v", ["fair", "unfair", "insufficient"])
def test_every_metric_and_verdict_has_a_template(v):
    findings = summarize(_audit(dict.fromkeys(
        ["disparate_impact", "demographic_parity", "equalized_odds"], v)), SPEC)
    assert len(findings) == 3
    assert all(f.severity == v for f in findings)
    assert all(f.headline and f.detail and "{" not in f.headline + f.detail for f in findings)
    assert [f.check_id for f in findings] == [
        "check_disparate_impact", "check_demographic_parity", "check_equalized_odds"]


def test_example_wording():
    findings = summarize(_audit({"disparate_impact": "unfair", "demographic_parity": "unfair",
                                 "equalized_odds": "fair"}), SPEC)
    assert findings[0].headline == "Women are approved 18% less often than men."


def test_insufficient_states_value_range_and_group_size():
    """FR-10a: observed value, plausible range, and group size."""
    f = summarize(_audit(dict.fromkeys(
        ["disparate_impact", "demographic_parity", "equalized_odds"], "insufficient")), SPEC)[1]
    assert "12 percentage points" in f.detail
    assert "5 percentage points to 20 percentage points" in f.detail
    assert "140 people" in f.detail


def test_summaries_are_deterministic():
    """FR-21: the same audit result always yields the same text."""
    s = ["A"] * 300 + ["B"] * 300
    y_true = [1, 0, 1] * 200
    y_pred = [1, 0, 0] * 100 + [0, 0, 1] * 100
    runs = [summarize(fairness_metrics(y_true, y_pred, s, n_boot=200, seed=3), SPEC)
            for _ in range(2)]
    assert runs[0] == runs[1]


def test_pathway_card_and_removal_disclosure():
    p = ProxyPathway("marital-status", 0.46, 0.54, "favors M", sensitive_in_model=False)
    card = summarize_pathway(p, SPEC, "sex", "M")
    assert "54%" in card.detail and "0.46" in card.detail
    assert "without seeing sex" in card.detail
    assert "did not remove the bias" in card.detail
    kept = summarize_pathway(ProxyPathway("x", 0.4, 0.2, "", True), SPEC, "sex")
    assert "did not remove" not in kept.detail

    import pandas as pd
    expl = ExplanationResult(pd.DataFrame(), [], {}, [p], "sex", False, "M", "F", 1.0)
    assert "did not remove the bias" in removal_disclosure(expl, SPEC)
    expl.sensitive_in_model = True
    assert removal_disclosure(expl, SPEC) is None


def test_counterfactual_summary():
    zero = summarize_counterfactual(CounterfactualResult(0.0, {}, [], 1000), SPEC, "sex")
    some = summarize_counterfactual(CounterfactualResult(0.077, {}, [1], 1000), SPEC, "sex")
    assert zero.severity == "fair" and "never" in zero.headline
    assert some.severity == "unfair" and "7.7%" in some.headline


def test_explain_metric():
    for key in _METRIC_HELP:
        assert len(explain_metric(key)) > 50
    with pytest.raises(KeyError):
        explain_metric("nonexistent")
