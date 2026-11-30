"""Deterministic plain-language findings, pathway text, and metric help (FR-20 to FR-22).

All text comes from fixed templates keyed by (task_type, metric_key, verdict), so the
same audit result always yields the same words (FR-21).
"""

from __future__ import annotations

from audit.types import (
    AuditResult,
    CounterfactualResult,
    DatasetSpec,
    ExplanationResult,
    FairnessMetric,
    Finding,
    ProxyPathway,
)


def group_label(spec: DatasetSpec, group: str) -> str:
    """Plain-language name for a group, e.g. 'Female' -> 'women'."""
    return spec.group_labels.get(group, f"people in group '{group}'")


def feature_label(spec: DatasetSpec, feature: str) -> str:
    """Plain-language name for a feature, e.g. 'hours-per-week' -> 'hours worked per week'."""
    return spec.feature_labels.get(feature, feature.replace("_", " ").replace("-", " "))


def _cap(text: str) -> str:
    return text[:1].upper() + text[1:]


# Below this many people, summaries say "only N people" to flag a small group.
SMALL_GROUP_WORDING = 1000

# Plain-language titles for the primary view (NFR-8); technical names go in captions.
METRIC_TITLES: dict[str, str] = {
    "disparate_impact": "Rate ratio: how often each group gets the favorable outcome",
    "demographic_parity": "Rate gap: the difference in how often groups get it",
    "equalized_odds": "Mistake gap: whether wrong decisions fall evenly",
}

_METRIC_SHORT: dict[str, str] = {
    "disparate_impact": "the rate ratio",
    "demographic_parity": "the rate gap",
    "equalized_odds": "the mistake gap",
}

VERDICT_WORDS: dict[str, str] = {
    "fair": "Fair",
    "unfair": "Unfair",
    "insufficient": "Not enough evidence",
}


def metric_conflict(audit: AuditResult) -> str | None:
    """FR-9: plain-language note when one metric looks fair and another unfair."""
    fair = [_METRIC_SHORT.get(m.key, m.name) for m in audit.metrics if m.verdict == "fair"]
    unfair = [_METRIC_SHORT.get(m.key, m.name) for m in audit.metrics if m.verdict == "unfair"]
    if not fair or not unfair:
        return None
    looks = "looks" if len(fair) == 1 else "look"
    does = "does" if len(unfair) == 1 else "do"
    return (
        f"The measures disagree: {' and '.join(fair)} {looks} fair, but "
        f"{' and '.join(unfair)} {does} not. They answer different questions. "
        "The rate measures ask whether groups get "
        "the favorable outcome equally often; the mistake gap asks whether the model's errors "
        "fall evenly. A model can pass one and fail another, so each needs its own check."
    )


def _pct(x: float) -> str:
    return f"{x * 100:.0f}%"


def _pts(x: float) -> str:
    return f"{x * 100:.0f} percentage points"


# Templates: (task_type, metric_key, verdict) -> (headline, detail).
# Placeholders: priv, unpriv, fav, value/lo/hi in display form, n, rate_priv, rate_unpriv.
_TEMPLATES: dict[tuple[str, str, str], tuple[str, str]] = {
    ("binary", "disparate_impact", "unfair"): (
        "{Unpriv} are {fav} {less} less often than {priv}.",
        "For every 100 {priv} {fav}, only about {per100} {unpriv} are. This is below the "
        "four-fifths (80%) rule of thumb, and the whole plausible range ({lo_less} to "
        "{hi_less} less often) is on the unfair side.",
    ),
    ("binary", "disparate_impact", "fair"): (
        "{Unpriv} and {priv} are {fav} at similar rates.",
        "{Unpriv} are {fav} at {ratio} of the rate for {priv}, and the whole plausible "
        "range ({lo_ratio} to {hi_ratio}) meets the four-fifths (80%) rule of thumb.",
    ),
    ("binary", "disparate_impact", "insufficient"): (
        "Not enough evidence to say whether {unpriv} are {fav} less often than {priv}.",
        "It looks like {unpriv} are {fav} {less} less often, but it could be anywhere from "
        "{lo_less} to {hi_less} less often ({n_phrase}).",
    ),
    ("binary", "demographic_parity", "unfair"): (
        "{Priv} are {fav} {gap} more often than {unpriv}.",
        "{Rate_priv} of {priv} are {fav}, compared with {rate_unpriv} of {unpriv}. Even the "
        "low end of the plausible range ({lo_gap}) is above the limit of {threshold}.",
    ),
    ("binary", "demographic_parity", "fair"): (
        "{Priv} and {unpriv} are {fav} at close to the same rate.",
        "The gap is {gap} ({rate_priv} vs. {rate_unpriv}), and even the high end of the "
        "plausible range ({hi_gap}) is within the limit of {threshold}.",
    ),
    ("binary", "demographic_parity", "insufficient"): (
        "Not enough evidence to say whether the gap in who is {fav} is too large.",
        "The gap looks like {gap}, but it could be anywhere from {lo_gap} to {hi_gap} ("
        "{n_phrase}). The limit is {threshold}.",
    ),
    ("binary", "equalized_odds", "unfair"): (
        "The model makes mistakes at different rates for different groups.",
        "Among people with the same true outcome, the chance of a wrong decision differs by "
        "up to {gap} between groups. Even the low end of the plausible range ({lo_gap}) is "
        "above the limit of {threshold}.",
    ),
    ("binary", "equalized_odds", "fair"): (
        "The model makes mistakes at similar rates for every group.",
        "Among people with the same true outcome, error rates differ by at most {gap}, and "
        "even the high end of the plausible range ({hi_gap}) is within the limit of {threshold}.",
    ),
    ("binary", "equalized_odds", "insufficient"): (
        "Not enough evidence to say whether the model's mistakes fall evenly across groups.",
        "Error rates look like they differ by up to {gap}, but it could be anywhere from "
        "{lo_gap} to {hi_gap} ({n_phrase}). The limit is {threshold}.",
    ),
}

_METRIC_HELP: dict[str, str] = {
    "disparate_impact": (
        "Disparate impact compares how often two groups get the favorable outcome. It divides "
        "the lower group's rate by the higher group's rate. A value of 1.0 means equal rates; "
        "0.8 means the lower group gets the outcome 80% as often. Below 0.8 is the common "
        "'four-fifths rule' warning sign."
    ),
    "demographic_parity": (
        "Demographic parity difference is the gap, in percentage points, between the group "
        "most often given the favorable outcome and the group least often given it. Zero means "
        "every group gets the outcome at the same rate. It ignores whether the decisions were "
        "correct."
    ),
    "equalized_odds": (
        "Equalized odds difference looks at mistakes. Among people who truly deserved the "
        "favorable outcome, and separately among those who did not, it compares how often the "
        "model got it wrong for each group. It reports the largest gap. Zero means the model's "
        "mistakes fall equally on every group."
    ),
    "verdict": (
        "Each result gets one of three verdicts. 'Fair' and 'Unfair' mean the whole plausible "
        "range is on one side of the limit. 'Not enough evidence' means the range crosses the "
        "limit, so the data cannot settle the question, usually because a group is small. "
        "Any group with fewer than 50 people always gets 'Not enough evidence'."
    ),
    "proxy_pathway": (
        "A proxy pathway is a feature that is closely linked to the sensitive attribute and "
        "also drives the gap. The model can treat groups differently through it even if it "
        "never sees the sensitive attribute itself."
    ),
    "counterfactual": (
        "The flip test changes only a person's group (for example, from woman to man) and "
        "asks the model again. If the decision changes, the model is using group membership "
        "directly."
    ),
}


def _fill(metric: FairnessMetric, audit: AuditResult, spec: DatasetSpec) -> dict[str, str]:
    priv = group_label(spec, audit.privileged)
    unpriv = group_label(spec, audit.unprivileged)
    rate_p = audit.group(audit.privileged).values["selection_rate"]
    rate_u = audit.group(audit.unprivileged).values["selection_rate"]
    f = {
        "priv": priv, "Priv": _cap(priv),
        "unpriv": unpriv, "Unpriv": _cap(unpriv),
        "fav": spec.favorable_text,
        "n": f"{metric.min_group_n:,}",
        "n_phrase": (f"only {metric.min_group_n:,} people in the smallest group"
                     if metric.min_group_n < SMALL_GROUP_WORDING
                     else f"the smallest group has {metric.min_group_n:,} people"),
        "rate_priv": _pct(rate_p), "Rate_priv": _cap(_pct(rate_p)),
        "rate_unpriv": _pct(rate_u),
    }
    if metric.unit == "ratio":
        f.update(
            ratio=_pct(metric.value), lo_ratio=_pct(metric.ci_low), hi_ratio=_pct(metric.ci_high),
            less=_pct(1 - metric.value), lo_less=_pct(1 - metric.ci_high),
            hi_less=_pct(1 - metric.ci_low), per100=f"{metric.value * 100:.0f}",
            threshold=_pct(metric.threshold),
        )
    else:
        f.update(
            gap=_pts(metric.value), lo_gap=_pts(metric.ci_low), hi_gap=_pts(metric.ci_high),
            threshold=_pts(metric.threshold),
        )
    return f


def summarize_metric(metric: FairnessMetric, audit: AuditResult, spec: DatasetSpec) -> Finding:
    """One finding for one metric."""
    key = (audit.task_type, metric.key, metric.verdict)
    if key not in _TEMPLATES:
        raise NotImplementedError(f"No summary template for {key}.")
    headline, detail = _TEMPLATES[key]
    fields = _fill(metric, audit, spec)
    return Finding(
        severity=metric.verdict,
        headline=headline.format(**fields),
        detail=detail.format(**fields),
        metric_key=metric.key,
        check_id=f"check_{metric.key}",
    )


def summarize(audit: AuditResult, spec: DatasetSpec) -> list[Finding]:
    """Findings for every metric, in the audit's metric order (FR-20, FR-21)."""
    return [summarize_metric(m, audit, spec) for m in audit.metrics]


def summarize_pathway(p: ProxyPathway, spec: DatasetSpec, sensitive_attr: str = "",
                      privileged: str = "") -> Finding:
    """Plain-language proxy pathway card (FR-13a), including the FR-13b disclosure."""
    feat = _cap(feature_label(spec, p.feature))
    attr = feature_label(spec, sensitive_attr) if sensitive_attr else "the sensitive attribute"
    strength = "very strongly" if p.association >= 0.5 else "strongly"
    favors = f" in favor of {group_label(spec, privileged)}" if privileged else ""
    headline = f"{feat} carries part of the gap between groups."
    detail = (
        f"{feat} is {strength} linked to {attr} (association {p.association:.2f} on a 0-1 "
        f"scale) and accounts for about {_pct(p.gap_share)} of the gap{favors}. "
        f"The model can carry this bias without seeing {attr} directly."
    )
    if not p.sensitive_in_model:
        detail += (
            f" {_cap(attr)} was removed from the model's inputs, but removing it did not "
            "remove the bias."
        )
    return Finding(
        severity="unfair",
        headline=headline,
        detail=detail,
        metric_key="proxy_pathway",
        check_id=f"check_pathway_{p.feature}",
    )


def summarize_explanation(explanation: ExplanationResult, spec: DatasetSpec) -> list[Finding]:
    """Pathway cards for every proxy pathway, in gap order."""
    return [
        summarize_pathway(p, spec, explanation.sensitive_attr, explanation.privileged)
        for p in explanation.pathways
    ]


def removal_disclosure(explanation: ExplanationResult, spec: DatasetSpec) -> str | None:
    """FR-13b: the prominent warning shown when dropping the attribute did not remove the bias."""
    if not explanation.bias_survives_removal:
        return None
    attr = feature_label(spec, explanation.sensitive_attr)
    feats = ", ".join(feature_label(spec, p.feature) for p in explanation.pathways)
    return (
        f"Removing {attr} from the model did not remove the bias. "
        f"The model still reaches it through {feats}."
    )


def summarize_counterfactual(cf: CounterfactualResult, spec: DatasetSpec,
                             sensitive_attr: str) -> Finding:
    """Plain-language flip-test result (FR-14)."""
    attr = feature_label(spec, sensitive_attr)
    if cf.flip_rate == 0:
        headline = f"Changing only {attr} never changes the decision."
        severity = "fair"
    else:
        headline = (
            f"Changing only {attr} changes the decision for {cf.flip_rate * 100:.1f}% of people."
        )
        severity = "unfair"
    detail = (
        f"We re-ran the model for {cf.n:,} people with only their {attr} changed. "
        "A non-zero rate means the model uses group membership directly."
    )
    return Finding(severity, headline, detail, "counterfactual", "check_counterfactual")


def explain_metric(metric_key: str) -> str:
    """The expandable 'What does this mean?' text for a metric (FR-22)."""
    if metric_key not in _METRIC_HELP:
        raise KeyError(f"No explanation for metric '{metric_key}'.")
    return _METRIC_HELP[metric_key]
