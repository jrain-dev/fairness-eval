"""Markdown audit report (FR-23), including the comprehension-check record (FR-28, FR-29).

Pure text generation: no Streamlit, so the same report can be built in tests.
"""

from __future__ import annotations

from audit.summarize import (
    METRIC_TITLES,
    VERDICT_WORDS,
    feature_label,
    group_label,
    metric_conflict,
    removal_disclosure,
    summarize,
    summarize_counterfactual,
    summarize_explanation,
)
from audit.types import (
    AuditResult,
    CheckState,
    CounterfactualResult,
    DatasetSpec,
    ExplanationResult,
    MitigationResult,
)
from guidance.progress import get_state, progress

_ICONS = {"fair": "✅", "unfair": "❌", "insufficient": "❔"}


def _fmt(value: float, unit: str) -> str:
    return f"{value:.2f}" if unit == "ratio" else f"{value * 100:.1f} pts"


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return lines


def build_report(spec: DatasetSpec, model_label: str, audit: AuditResult,
                 explanation: ExplanationResult | None,
                 counterfactual: CounterfactualResult | None,
                 mitigation: MitigationResult | None,
                 states: dict[str, CheckState], check_ids: list[str],
                 expert_mode: bool = False, override: bool = False,
                 generated_on: str = "") -> str:
    """The full audit report as Markdown."""
    attr = feature_label(spec, audit.sensitive_attr)
    out = [
        "# Fairness audit report",
        "",
        f"- **Dataset:** {spec.name}",
        f"- **Model:** {model_label}",
        f"- **Groups compared by:** {attr}",
        f"- **Favorable outcome:** {spec.favorable_text}",
        f"- **Uncertainty:** 95% bootstrap ranges from {audit.n_boot:,} resamples, "
        f"seed {audit.seed}",
    ]
    if generated_on:
        out.append(f"- **Generated:** {generated_on}")

    out += ["", "## Findings", ""]
    for f in summarize(audit, spec):
        out += [f"### {_ICONS[f.severity]} {f.headline}", "",
                f"**Verdict: {VERDICT_WORDS[f.severity]}.** {f.detail}", ""]
    conflict = metric_conflict(audit)
    if conflict:
        out += [f"> **Measures disagree.** {conflict}", ""]
    for w in audit.small_group_warnings:
        out += [f"> ⚠️ {w}", ""]

    out += ["## Fairness measures", ""]
    out += _table(
        ["Measure", "Value", "Plausible range (95%)", "Limit", "Verdict"],
        [[METRIC_TITLES.get(m.key, m.name) + f" ({m.name.lower()})", _fmt(m.value, m.unit),
          f"{_fmt(m.ci_low, m.unit)} to {_fmt(m.ci_high, m.unit)}", _fmt(m.threshold, m.unit),
          f"{_ICONS[m.verdict]} {VERDICT_WORDS[m.verdict]}"] for m in audit.metrics],
    )

    out += ["", "## Results by group", ""]
    out += _table(
        ["Group", "People", "Favorable rate", "Accuracy", "True positive rate",
         "False positive rate", "Precision"],
        [[group_label(spec, g.group), f"{g.n:,}"]
         + [f"{g.values[k] * 100:.1f}%" for k in
            ("selection_rate", "accuracy", "tpr", "fpr", "precision")]
         for g in audit.per_group],
    )

    if explanation is not None:
        out += ["", "## Why the gap exists", ""]
        disclosure = removal_disclosure(explanation, spec)
        if disclosure:
            out += [f"> ⚠️ **{disclosure}**", ""]
        cards = summarize_explanation(explanation, spec)
        if cards:
            for card in cards:
                out += [f"### {card.headline}", "", card.detail, ""]
        else:
            out += ["No feature is both strongly linked to the sensitive attribute and a top "
                    "driver of the gap.", ""]
        out += ["Features most linked to the sensitive attribute (Cramér's V):", ""]
        out += _table(["Feature", "Association"],
                      [[feature_label(spec, f), f"{v:.2f}"] for f, v in explanation.proxies])
        out.append("")

    if counterfactual is not None:
        f = summarize_counterfactual(counterfactual, spec, audit.sensitive_attr)
        out += ["## Flip test", "", f"**{f.headline}** {f.detail}", ""]

    if mitigation is not None:
        out += [f"## Mitigation: {mitigation.method}", ""]
        rows = [["Accuracy", f"{mitigation.performance_before['accuracy'] * 100:.1f}%",
                 f"{mitigation.performance_after['accuracy'] * 100:.1f}%"]]
        for b, a in zip(mitigation.before.metrics, mitigation.after.metrics, strict=True):
            rows.append([METRIC_TITLES.get(b.key, b.name),
                         f"{_fmt(b.value, b.unit)} ({VERDICT_WORDS[b.verdict]})",
                         f"{_fmt(a.value, a.unit)} ({VERDICT_WORDS[a.verdict]})"])
        out += _table(["", "Before", "After"], rows)
        out.append("")

    counts = progress(states, check_ids)
    out += ["## Comprehension checks", "",
            f"{counts['passed']} of {counts['total']} passed, {counts['skipped']} skipped, "
            f"{counts['failed']} not yet passed, {counts['unseen']} not attempted.", ""]
    if expert_mode:
        out += ["> Expert mode was on: comprehension checks were skipped by choice.", ""]
    if override:
        out += ["> **Exported with an override:** not every comprehension check guarding this "
                "report was passed.", ""]
    rows = []
    for cid in check_ids:
        s = get_state(states, cid)
        rows.append([cid, s.status, str(s.attempts), ", ".join(s.misconceptions_shown) or "-"])
    out += _table(["Check", "Status", "Attempts", "Lessons shown"], rows)
    out += ["", "---", "Generated by the Explainable Fairness Audit Dashboard (EFAD)."]
    return "\n".join(out) + "\n"
