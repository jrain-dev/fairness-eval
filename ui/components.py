from __future__ import annotations

from collections.abc import Callable

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from audit.data_loader import ValidationError
from audit.summarize import (
    METRIC_TITLES,
    VERDICT_WORDS,
    explain_metric,
    feature_label,
    group_label,
)
from audit.types import AuditResult, ExplanationResult, FairnessMetric, Finding
from guidance.checks import correct_answer, grade, render_check
from guidance.progress import get_state, update_state
from ui.data import (
    AuditConfig,
    check_context,
    get_bundle,
    get_check_library,
    get_states,
    save_states,
)

OKABE_ITO = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#F0E442"]
PATTERNS = ["", "/", ".", "x", "-", "\\", "+"]
VERDICT_ICONS = {"fair": "✅", "unfair": "❌", "insufficient": "❔"}


def cap(text: str) -> str:
    return text[:1].upper() + text[1:]


# --- errors ----------------------------------------------------------------------------

def run_page(body: Callable[[], None]) -> None:
    try:
        body()
    except (ValidationError, NotImplementedError) as exc:
        st.error(str(exc), icon="🚫")
    except Exception as exc:
        if type(exc).__module__.startswith("streamlit"):
            raise  # st.rerun / st.stop control flow
        st.error(
            "Something went wrong while preparing this page. Try a different dataset, "
            f"attribute, or model in the sidebar.\n\nDetails: {exc}",
            icon="🚫",
        )


# --- formatting ------------------------------------------------------------------------

def fmt_metric(value: float, unit: str) -> str:
    return f"{value:.2f}" if unit == "ratio" else f"{value * 100:.1f} percentage points"


def verdict_box(metric: FairnessMetric, finding: Finding) -> None:
    show = {"fair": st.success, "unfair": st.error, "insufficient": st.info}[metric.verdict]
    def f(x: float) -> str:
        return fmt_metric(x, metric.unit)

    rng = (f"Measured value {f(metric.value)}; plausible range {f(metric.ci_low)} to "
           f"{f(metric.ci_high)}; limit {f(metric.threshold)}.")
    show(f"**{VERDICT_WORDS[metric.verdict]}.** {finding.headline}\n\n{finding.detail}\n\n{rng}",
         icon=VERDICT_ICONS[metric.verdict])


def what_does_this_mean(key: str) -> None:
    with st.expander("What does this mean?"):
        st.write(explain_metric(key))


def metric_header(metric: FairnessMetric) -> None:
    st.subheader(METRIC_TITLES.get(metric.key, metric.name))
    st.caption(f"Technical name: {metric.name}")


# --- comprehension checks --------------------------------------------------------------

def check_gate(cfg: AuditConfig, check_id: str) -> bool:
    from ui.data import active_checks

    check = next((c for c in active_checks(cfg) if c.check_id == check_id), None)
    if check is None:
        return True  # nothing guards this result in the current configuration
    states = get_states(cfg)
    state = get_state(states, check_id)
    if state.status in ("passed", "skipped"):
        if state.status == "passed":
            st.caption("✔️ Quick check passed.")
        return True

    ctx = check_context(cfg)
    spec = get_bundle(cfg).spec
    rendered = render_check(check, ctx, spec)
    labels = dict(rendered.options)
    _, library = get_check_library()
    with st.container(border=True):
        st.markdown(f"**🧠 Quick check before the result.** {rendered.prompt}")
        choice = st.radio(
            "Your answer", [o for o, _ in rendered.options], format_func=labels.get,
            index=None, key=f"answer-{cfg.key}-{check_id}", label_visibility="collapsed",
        )
        if st.button("Check my answer", key=f"submit-{cfg.key}-{check_id}",
                     disabled=choice is None):
            passed, mc = grade(check, choice, ctx.audit, ctx.explanation, ctx.counterfactual,
                               ctx.mitigation, library)
            save_states(cfg, update_state(states, check_id, passed,
                                          mc.misconception_id if mc else None))
            st.session_state[f"feedback-{cfg.key}-{check_id}"] = mc.misconception_id if mc else ""
            st.rerun()

        if state.status == "failed":
            mid = st.session_state.get(f"feedback-{cfg.key}-{check_id}", "")
            if mid and mid in library:
                m = library[mid]
                st.warning(f"**A common mix-up:** {m.wrong_belief}\n\n{m.micro_lesson}\n\n"
                           "Have another go.", icon="💡")
            else:
                st.warning("Not quite. Have another look and try again.", icon="💡")
            if state.attempts >= 2:
                answer = correct_answer(check, ctx.audit, ctx.explanation, ctx.counterfactual,
                                        ctx.mitigation)
                st.info(f"The answer is: **{labels[answer]}**. Select it to continue.")
    return False


# --- cards -----------------------------------------------------------------------------

def pathway_card(finding: Finding) -> None:
    with st.container(border=True):
        st.markdown(f"#### 🔗 {finding.headline}")
        st.write(finding.detail)


# --- charts ----------------------------------------------------------------------------

def _layout(fig: go.Figure, height: int = 360) -> go.Figure:
    fig.update_layout(height=height, margin={"l": 10, "r": 10, "t": 30, "b": 10},
                      font={"size": 14})
    return fig


def group_rate_chart(audit: AuditResult, spec) -> None:
    groups = audit.per_group
    names = [cap(group_label(spec, g.group)) for g in groups]
    rates = [g.values["selection_rate"] for g in groups]
    lo = [r - g.values["selection_rate_ci_low"] for r, g in zip(rates, groups, strict=True)]
    hi = [g.values["selection_rate_ci_high"] - r for r, g in zip(rates, groups, strict=True)]
    fig = go.Figure(go.Bar(
        x=names, y=rates,
        marker={"color": OKABE_ITO[: len(names)],
                "pattern": {"shape": PATTERNS[: len(names)]}},
        error_y={"type": "data", "symmetric": False, "array": hi, "arrayminus": lo,
                 "color": "#333"},
        text=[f"{r * 100:.1f}%" for r in rates], textposition="outside",
        hovertemplate="%{x}: %{y:.1%}<extra></extra>",
    ))
    line = 0.8 * max(rates)
    fig.add_hline(y=line, line_dash="dash", line_color="#555",
                  annotation_text="four-fifths line (80% of the highest rate)",
                  annotation_position="top left")
    fig.update_yaxes(tickformat=".0%", title=f"Share {spec.favorable_text}", rangemode="tozero")
    alt = "; ".join(f"{n}: {r * 100:.1f}%" for n, r in zip(names, rates, strict=True))
    st.plotly_chart(_layout(fig), alt=f"Bar chart of favorable-outcome rates. {alt}")


def shap_group_chart(explanation: ExplanationResult, spec, top: int = 10) -> None:
    table = explanation.shap_by_group.head(top)
    labels = [cap(feature_label(spec, f)) for f in table.index][::-1]
    fig = go.Figure()
    for i, g in enumerate(table.columns):
        fig.add_bar(y=labels, x=table[g].to_numpy()[::-1], orientation="h",
                    name=cap(group_label(spec, g)),
                    marker={"color": OKABE_ITO[i % 7], "pattern": {"shape": PATTERNS[i % 7]}})
    fig.update_layout(barmode="group", showlegend=True, legend_title_text="Group")
    fig.update_xaxes(title="Average influence on the decision")
    st.plotly_chart(_layout(fig, 60 + 34 * len(labels) * max(1, len(table.columns) // 2)),
                    alt="Grouped bar chart of each feature's average influence, per group.")


def gap_chart(explanation: ExplanationResult, spec, top: int = 8) -> None:
    total = explanation.total_gap
    items = list(explanation.gap_contrib.items())[:top]
    proxies = {p.feature for p in explanation.pathways}
    attr = feature_label(spec, explanation.sensitive_attr)
    labels = [cap(feature_label(spec, f)) + (f" (linked to {attr})" if f in proxies else "")
              for f, _ in items][::-1]
    shares = [(v / total if total else 0.0) for _, v in items][::-1]
    is_proxy = [f in proxies for f, _ in items][::-1]
    fig = go.Figure(go.Bar(
        y=labels, x=shares, orientation="h",
        marker={"color": [OKABE_ITO[5] if p else OKABE_ITO[0] for p in is_proxy],
                "pattern": {"shape": ["x" if p else "" for p in is_proxy]}},
        text=[f"{s * 100:.0f}%" for s in shares], textposition="outside",
    ))
    fig.update_xaxes(tickformat=".0%", title="Share of the gap")
    st.plotly_chart(_layout(fig, 80 + 34 * len(labels)),
                    alt="Bar chart of each feature's share of the gap between groups.")


def tradeoff_chart(curve: pd.DataFrame) -> None:
    fig = go.Figure(go.Scatter(
        x=curve["disparate_impact"], y=curve["accuracy"], mode="lines+markers+text",
        text=curve["setting"], textposition="top center",
        marker={"size": 10, "color": OKABE_ITO[0], "symbol": "circle"},
        line={"color": OKABE_ITO[0]},
    ))
    fig.add_vline(x=0.8, line_dash="dash", line_color="#555",
                  annotation_text="four-fifths line", annotation_position="top right")
    fig.update_xaxes(title="Rate ratio (higher is fairer)", range=[0, 1.05])
    fig.update_yaxes(title="Accuracy", tickformat=".1%")
    st.plotly_chart(_layout(fig, 420),
                    alt="Line chart of accuracy against the rate ratio for each setting.")
