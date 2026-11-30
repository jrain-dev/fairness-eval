"""Comprehension checks: load, select, render, compute answers, and grade (FR-24 to FR-26, FR-30).

Questions and misconceptions live in JSON so they can be edited without code changes.
Correct answers are never stored there: each check names an answer builder that
computes the right option from the live audit, so checks stay valid for any dataset.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import config
from audit.summarize import feature_label, group_label
from audit.types import (
    AuditResult,
    CheckItem,
    CounterfactualResult,
    DatasetSpec,
    ExplanationResult,
    Misconception,
    MitigationResult,
)

CHECKS_PATH = config.GUIDANCE_DIR / "checks.json"
MISCONCEPTIONS_PATH = config.GUIDANCE_DIR / "misconceptions.json"
MAX_LESSON_SENTENCES = 3


@dataclass
class CheckContext:
    """Everything an answer builder or prompt may need."""

    audit: AuditResult
    explanation: ExplanationResult | None = None
    counterfactual: CounterfactualResult | None = None
    mitigation: MitigationResult | None = None


# --- loading ---------------------------------------------------------------------------

def load_checks(path: Path = CHECKS_PATH) -> list[CheckItem]:
    """Load check templates from JSON and validate their structure."""
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    items = []
    for entry in raw:
        options = [o["id"] for o in entry["options"]]
        item = CheckItem(
            check_id=entry["check_id"],
            metric_key=entry["metric_key"],
            prompt=entry["prompt"],
            answer_builder=entry["answer_builder"],
            options=options,
            option_text={o["id"]: o["text"] for o in entry["options"]},
            misconception_map=dict(entry.get("misconception_map", {})),
            per_pathway=bool(entry.get("per_pathway", False)),
        )
        if item.answer_builder not in ANSWER_BUILDERS:
            raise ValueError(f"{item.check_id}: unknown answer_builder '{item.answer_builder}'.")
        unknown = set(item.misconception_map) - set(options)
        if unknown:
            raise ValueError(f"{item.check_id}: misconception_map names unknown options {unknown}.")
        items.append(item)
    return items


def _sentences(text: str) -> int:
    return len([s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s])


def load_misconceptions(path: Path = MISCONCEPTIONS_PATH) -> dict[str, Misconception]:
    """Load the misconception library, keyed by id. Lessons must be at most 3 sentences."""
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    out = {}
    for entry in raw:
        m = Misconception(**entry)
        if _sentences(m.micro_lesson) > MAX_LESSON_SENTENCES:
            raise ValueError(f"{m.misconception_id}: micro-lesson is longer than 3 sentences.")
        out[m.misconception_id] = m
    return out


# --- answer builders -------------------------------------------------------------------
# Each takes (check, context) and returns the id of the correct option.

def _less_often_group(check: CheckItem, ctx: CheckContext) -> str:
    di = ctx.audit.metric("disparate_impact")
    return "same" if di.verdict == "fair" else "unprivileged"


def _ratio_reading(check: CheckItem, ctx: CheckContext) -> str:
    return "ratio"


def _metric_verdict(check: CheckItem, ctx: CheckContext) -> str:
    return ctx.audit.metric(check.metric_key).verdict


def _more_false_rejections(check: CheckItem, ctx: CheckContext) -> str:
    a = ctx.audit
    tpr_p = a.group(a.privileged).values["tpr"]
    tpr_u = a.group(a.unprivileged).values["tpr"]
    # A lower true positive rate means more deserving people are turned down.
    return "unprivileged" if tpr_u <= tpr_p else "privileged"


def _metrics_agree(check: CheckItem, ctx: CheckContext) -> str:
    return "yes" if len({m.verdict for m in ctx.audit.metrics}) == 1 else "no"


def _pathway_carries_bias(check: CheckItem, ctx: CheckContext) -> str:
    # A pathway exists only when the feature is linked to the attribute AND drives the gap.
    return "yes"


def _any_flips(check: CheckItem, ctx: CheckContext) -> str:
    if ctx.counterfactual is None:
        raise ValueError("This check needs a counterfactual result.")
    return "yes" if ctx.counterfactual.flip_rate > 0 else "no"


def _accuracy_change(check: CheckItem, ctx: CheckContext) -> str:
    if ctx.mitigation is None:
        raise ValueError("This check needs a mitigation result.")
    m = ctx.mitigation
    fell = m.performance_after["accuracy"] < m.performance_before["accuracy"]
    return "down" if fell else "same_or_up"


ANSWER_BUILDERS: dict[str, Callable[[CheckItem, CheckContext], str]] = {
    "less_often_group": _less_often_group,
    "ratio_reading": _ratio_reading,
    "metric_verdict": _metric_verdict,
    "more_false_rejections": _more_false_rejections,
    "metrics_agree": _metrics_agree,
    "pathway_carries_bias": _pathway_carries_bias,
    "any_flips": _any_flips,
    "accuracy_change": _accuracy_change,
}


# --- selection -------------------------------------------------------------------------

def checks_for(audit: AuditResult, explanation: ExplanationResult | None = None,
               counterfactual: CounterfactualResult | None = None,
               mitigation: MitigationResult | None = None,
               checks: list[CheckItem] | None = None) -> list[CheckItem]:
    """The checks that apply to this audit: one or more per metric shown, one per proxy
    pathway card, plus the flip-test and mitigation checks when those results exist."""
    checks = load_checks() if checks is None else checks
    metric_keys = {m.key for m in audit.metrics}
    out: list[CheckItem] = []
    for c in checks:
        if c.per_pathway:
            for p in (explanation.pathways if explanation else []):
                out.append(replace(c, check_id=f"{c.check_id}_{p.feature}",
                                   pathway_feature=p.feature))
        elif c.metric_key in metric_keys or c.metric_key == "all_metrics":
            out.append(c)
        elif c.metric_key == "counterfactual" and counterfactual is not None:
            out.append(c)
        elif c.metric_key == "mitigation" and mitigation is not None:
            out.append(c)
    return out


# --- rendering -------------------------------------------------------------------------

class _Blank(dict):
    def __missing__(self, key: str) -> str:
        return "{" + key + "}"


def _cap(text: str) -> str:
    return text[:1].upper() + text[1:]


def placeholders(check: CheckItem, ctx: CheckContext, spec: DatasetSpec) -> dict[str, str]:
    """Values for every {placeholder} a prompt or option may use."""
    a = ctx.audit
    priv, unpriv = group_label(spec, a.privileged), group_label(spec, a.unprivileged)
    attr = feature_label(spec, a.sensitive_attr)
    values = {
        "priv": priv, "Priv": _cap(priv), "unpriv": unpriv, "Unpriv": _cap(unpriv),
        "fav": spec.favorable_text, "attr": attr, "Attr": _cap(attr),
        "n": f"{min(g.n for g in a.per_group):,}",
        "acc_priv": f"{a.group(a.privileged).values['accuracy'] * 100:.0f}%",
        "acc_unpriv": f"{a.group(a.unprivileged).values['accuracy'] * 100:.0f}%",
    }
    keys = {m.key for m in a.metrics}
    if "disparate_impact" in keys:
        di = a.metric("disparate_impact").value
        values.update(di=f"{di:.2f}", di_pct=f"{di * 100:.0f}%", di_per100=f"{di * 100:.0f}")
    if "demographic_parity" in keys:
        dp = a.metric("demographic_parity")
        def pts(x: float) -> str:
            return f"{x * 100:.0f} percentage points"
        values.update(dp_gap=pts(dp.value), dp_lo=pts(dp.ci_low), dp_hi=pts(dp.ci_high),
                      dp_threshold=pts(dp.threshold))
    in_model = ctx.explanation.sensitive_in_model if ctx.explanation else True
    values["in_model_phrase"] = (
        "is one of the model's inputs" if in_model else "was removed from the model's inputs")
    if check.pathway_feature:
        values["feature"] = feature_label(spec, check.pathway_feature)
    if ctx.mitigation is not None:
        values["method"] = ctx.mitigation.method.split(" (")[0].replace("_", " ")
    return values


@dataclass
class RenderedCheck:
    """A check with its placeholders filled in, ready to display."""

    check: CheckItem
    prompt: str
    options: list[tuple[str, str]]  # (option id, display text)


def render_check(check: CheckItem, ctx: CheckContext, spec: DatasetSpec) -> RenderedCheck:
    """Fill a check's prompt and options from the live audit."""
    values = _Blank(placeholders(check, ctx, spec))
    return RenderedCheck(
        check=check,
        prompt=check.prompt.format_map(values),
        options=[(o, _cap(check.option_text[o].format_map(values))) for o in check.options],
    )


# --- answers and grading ---------------------------------------------------------------

def correct_answer(check: CheckItem, audit: AuditResult,
                   explanation: ExplanationResult | None = None,
                   counterfactual: CounterfactualResult | None = None,
                   mitigation: MitigationResult | None = None) -> str:
    """The id of the correct option, computed from the current audit."""
    ctx = CheckContext(audit, explanation, counterfactual, mitigation)
    answer = ANSWER_BUILDERS[check.answer_builder](check, ctx)
    if answer not in check.options:
        raise ValueError(f"{check.check_id}: builder returned unknown option '{answer}'.")
    return answer


def grade(check: CheckItem, answer: str, audit: AuditResult,
          explanation: ExplanationResult | None = None,
          counterfactual: CounterfactualResult | None = None,
          mitigation: MitigationResult | None = None,
          misconceptions: dict[str, Misconception] | None = None,
          ) -> tuple[bool, Misconception | None]:
    """(passed, misconception signalled by a wrong answer, if any) (FR-26)."""
    if answer == correct_answer(check, audit, explanation, counterfactual, mitigation):
        return True, None
    mid = check.misconception_map.get(answer)
    if mid is None:
        return False, None
    library = load_misconceptions() if misconceptions is None else misconceptions
    return False, library[mid]
