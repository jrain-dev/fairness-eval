"""Tests for comprehension checks, progress tracking, the export gate, and the report."""

import json

import pandas as pd
import pytest

from audit.metrics import METRICS
from audit.types import (
    AuditResult,
    CheckState,
    CounterfactualResult,
    ExplanationResult,
    FairnessMetric,
    GroupMetrics,
    MitigationResult,
    ProxyPathway,
)
from guidance.checks import (
    ANSWER_BUILDERS,
    CheckContext,
    checks_for,
    correct_answer,
    grade,
    load_checks,
    load_misconceptions,
    render_check,
)
from guidance.progress import export_allowed, progress, skip, update_state
from guidance.report import build_report
from tests.test_summarize import SPEC

CHECKS = load_checks()
LIBRARY = load_misconceptions()


def make_audit(verdicts=("unfair", "unfair", "insufficient"), tpr=(0.6, 0.4)) -> AuditResult:
    keys = ["disparate_impact", "demographic_parity", "equalized_odds"]
    vals = [(0.31, 0.28, 0.34, 0.8, True, "ratio"), (0.18, 0.17, 0.2, 0.1, False, "difference"),
            (0.08, 0.07, 0.13, 0.1, False, "difference")]
    metrics = [FairnessMetric(k, k, v, lo, hi, u, t, verdict, 140, h)
               for k, verdict, (v, lo, hi, t, h, u) in zip(keys, verdicts, vals, strict=True)]
    def values(rate, acc, t):
        return {"selection_rate": rate, "accuracy": acc, "tpr": t, "fpr": 0.05, "precision": 0.7}
    groups = [GroupMetrics("F", 140, values(0.08, 0.93, tpr[1])),
              GroupMetrics("M", 900, values(0.27, 0.81, tpr[0]))]
    return AuditResult("binary", "sex", groups, metrics, [], "M", "F")


EXPL = ExplanationResult(
    pd.DataFrame({"F": [0.1], "M": [0.2]}, index=["proxy"]), [("proxy", 0.6)], {"proxy": 1.0},
    [ProxyPathway("proxy", 0.6, 0.7, "favors M", sensitive_in_model=False)],
    "sex", False, "M", "F", 1.0,
)
CF = CounterfactualResult(0.0, {"F→M": 0.0, "M→F": 0.0}, [], 1000)


def make_mitigation(acc_before: float, acc_after: float) -> MitigationResult:
    a = make_audit()
    return MitigationResult("threshold_optimizer (demographic_parity)", a, a,
                            {"accuracy": acc_before}, {"accuracy": acc_after})


def all_checks(mitigation=None):
    return checks_for(make_audit(), EXPL, CF, mitigation or make_mitigation(0.85, 0.83), CHECKS)


# --- content files (FR-25, FR-30) ------------------------------------------------------

def test_misconception_library():
    assert len(LIBRARY) >= 6
    assert {"M1", "M2", "M3", "M4", "M5", "M6"} <= set(LIBRARY)
    for m in LIBRARY.values():
        assert m.wrong_belief and m.micro_lesson and m.applies_to


def test_long_micro_lesson_is_rejected(tmp_path):
    path = tmp_path / "m.json"
    path.write_text(json.dumps([{"misconception_id": "X", "wrong_belief": "b",
                                 "micro_lesson": "One. Two. Three. Four.", "applies_to": []}]))
    with pytest.raises(ValueError, match="3 sentences"):
        load_misconceptions(path)


def test_every_metric_has_a_check_and_every_misconception_is_reachable():
    keys = {c.metric_key for c in CHECKS}
    assert {m.key for m in METRICS["binary"]} <= keys
    assert {"proxy_pathway", "counterfactual", "mitigation"} <= keys
    reachable = {mid for c in CHECKS for mid in c.misconception_map.values()}
    assert reachable == set(LIBRARY)


def test_check_definitions_are_consistent():
    for c in CHECKS:
        assert c.answer_builder in ANSWER_BUILDERS
        assert set(c.misconception_map) <= set(c.options)
        assert set(c.misconception_map.values()) <= set(LIBRARY)
    # Correct answers are never stored in the JSON.
    raw = json.loads((__import__("config").GUIDANCE_DIR / "checks.json").read_text())
    assert not any("answer" in e for e in raw)


# --- selection and rendering -----------------------------------------------------------

def test_checks_for_expands_pathways_and_optional_results():
    ids = [c.check_id for c in all_checks()]
    assert "check_pathway_proxy" in ids
    assert "check_counterfactual" in ids and "check_mitigation" in ids
    without = [c.check_id for c in checks_for(make_audit(), EXPL, None, None, CHECKS)]
    assert "check_counterfactual" not in without and "check_mitigation" not in without


def test_rendering_fills_every_placeholder():
    ctx = CheckContext(make_audit(), EXPL, CF, make_mitigation(0.85, 0.83))
    for c in all_checks():
        r = render_check(c, ctx, SPEC)
        text = r.prompt + " ".join(t for _, t in r.options)
        assert "{" not in text, (c.check_id, text)
    di = render_check(next(c for c in CHECKS if c.check_id == "check_disparate_impact_meaning"),
                      ctx, SPEC)
    assert "about 31 women" in di.options[0][1]


# --- answers computed from the audit ---------------------------------------------------

@pytest.mark.parametrize("verdicts, di_answer, dp_answer, agree", [
    (("unfair", "unfair", "insufficient"), "unprivileged", "unfair", "no"),
    (("fair", "fair", "fair"), "same", "fair", "yes"),
    (("insufficient", "insufficient", "insufficient"), "unprivileged", "insufficient", "yes"),
])
def test_correct_answers_follow_the_audit(verdicts, di_answer, dp_answer, agree):
    audit = make_audit(verdicts)
    by_id = {c.check_id: c for c in checks_for(audit, EXPL, CF, None, CHECKS)}
    assert correct_answer(by_id["check_disparate_impact"], audit, EXPL) == di_answer
    assert correct_answer(by_id["check_demographic_parity"], audit, EXPL) == dp_answer
    assert correct_answer(by_id["check_all_metrics"], audit, EXPL) == agree


def test_false_rejection_answer_uses_true_positive_rates():
    check = next(c for c in CHECKS if c.check_id == "check_equalized_odds")
    assert correct_answer(check, make_audit(tpr=(0.6, 0.4)), EXPL) == "unprivileged"
    assert correct_answer(check, make_audit(tpr=(0.4, 0.6)), EXPL) == "privileged"


def test_flip_and_mitigation_answers():
    cf_check = next(c for c in CHECKS if c.check_id == "check_counterfactual")
    assert correct_answer(cf_check, make_audit(), EXPL, CF) == "no"
    flips = CounterfactualResult(0.05, {}, [1], 1000)
    assert correct_answer(cf_check, make_audit(), EXPL, flips) == "yes"
    m_check = next(c for c in CHECKS if c.check_id == "check_mitigation")
    audit = make_audit()
    assert correct_answer(m_check, audit, EXPL, CF, make_mitigation(0.85, 0.83)) == "down"
    assert correct_answer(m_check, audit, EXPL, CF, make_mitigation(0.85, 0.86)) == "same_or_up"


# --- grading (FR-26) -------------------------------------------------------------------

def test_every_wrong_option_maps_to_its_intended_misconception():
    mitigation = make_mitigation(0.85, 0.83)
    audit = make_audit()
    for c in all_checks(mitigation):
        right = correct_answer(c, audit, EXPL, CF, mitigation)
        passed, m = grade(c, right, audit, EXPL, CF, mitigation, LIBRARY)
        assert passed and m is None
        for option in c.options:
            if option == right:
                continue
            passed, m = grade(c, option, audit, EXPL, CF, mitigation, LIBRARY)
            assert not passed
            expected = c.misconception_map.get(option)
            assert (m.misconception_id if m else None) == expected, (c.check_id, option)


# --- progress and export gate (FR-27 to FR-29) ------------------------------------------

def test_state_transitions():
    s = update_state({}, "a", passed=False, misconception="M1")
    assert s["a"].status == "failed" and s["a"].attempts == 1
    s = update_state(s, "a", passed=False, misconception="M1")
    assert s["a"].misconceptions_shown == ["M1"] and s["a"].attempts == 2
    s = update_state(s, "a", passed=True)
    assert s["a"].status == "passed" and s["a"].attempts == 3
    s = update_state(s, "a", passed=False)
    assert s["a"].status == "passed"  # passing is permanent


def test_export_gate():
    ids = ["a", "b"]
    assert not export_allowed({}, ids)
    s = update_state({}, "a", True)
    assert not export_allowed(s, ids)
    s = update_state(s, "b", False)
    assert not export_allowed(s, ids)
    s = update_state(s, "b", True)
    assert export_allowed(s, ids)
    assert export_allowed(skip({}, ids), ids)  # expert mode


def test_skip_keeps_passed_and_progress_counts():
    s = skip(update_state({}, "a", True), ["a", "b", "c"])
    assert s["a"].status == "passed" and s["b"].status == "skipped"
    assert progress(s, ["a", "b", "c", "d"]) == {
        "passed": 1, "failed": 0, "skipped": 2, "unseen": 1, "total": 4}


# --- report (FR-23) --------------------------------------------------------------------

def test_report_records_checks_override_and_expert_mode():
    states = {"a": CheckState("a", "passed", 2, ["M1"]), "b": CheckState("b", "skipped")}
    report = build_report(SPEC, "Logistic regression", make_audit(), EXPL, CF,
                          make_mitigation(0.85, 0.83), states, ["a", "b", "c"],
                          expert_mode=True, override=True)
    assert "# Fairness audit report" in report
    assert "Women are approved 69% less often than men." in report
    assert "did not remove the bias" in report
    assert "## Mitigation" in report and "85.0%" in report and "83.0%" in report
    assert "Expert mode was on" in report
    assert "Exported with an override" in report
    assert "| a | passed | 2 | M1 |" in report
    plain = build_report(SPEC, "m", make_audit(), None, None, None, {}, [])
    assert "override" not in plain and "Expert mode" not in plain
