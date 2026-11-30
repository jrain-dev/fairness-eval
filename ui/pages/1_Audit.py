"""Page 1: who is disadvantaged, and by how much? (FR-6 to FR-10b, FR-20, FR-22, FR-24)"""

import pandas as pd
import streamlit as st

from audit.summarize import feature_label, group_label, metric_conflict, summarize
from ui.components import (
    cap,
    check_gate,
    group_rate_chart,
    metric_header,
    run_page,
    verdict_box,
    what_does_this_mean,
)
from ui.data import DATASET_LABELS, MODEL_LABELS, current_config, get_bundle

# Checks shown before each metric's verdict, in order.
METRIC_CHECKS = {
    "disparate_impact": ["check_disparate_impact_meaning"],
    "demographic_parity": ["check_demographic_parity"],
    "equalized_odds": ["check_equalized_odds"],
}


def body() -> None:
    cfg = current_config()
    b = get_bundle(cfg)
    spec, audit = b.spec, b.audit
    attr = feature_label(spec, audit.sensitive_attr)

    st.title("Who is disadvantaged, and by how much?")
    st.caption(f"{DATASET_LABELS[cfg.dataset]} · {MODEL_LABELS[cfg.model]} · groups compared "
               f"by {attr} · {len(b.split.X_test):,} people in the test set")
    for w in audit.small_group_warnings:
        st.warning(w, icon="⚠️")

    st.header(f"How often is each group {spec.favorable_text}?")
    if check_gate(cfg, "check_disparate_impact"):
        group_rate_chart(audit, spec)
        st.caption("Bars show each group's rate; the black lines show the plausible range. "
                   "Groups below the dashed line get the outcome less than 80% as often as "
                   "the best-off group.")

    findings = {f.metric_key: f for f in summarize(audit, spec)}
    for metric in audit.metrics:
        st.divider()
        metric_header(metric)
        if all(check_gate(cfg, cid) for cid in METRIC_CHECKS.get(metric.key, [])):
            verdict_box(metric, findings[metric.key])
        what_does_this_mean(metric.key)

    st.divider()
    st.subheader("Do the measures agree?")
    if check_gate(cfg, "check_all_metrics"):
        conflict = metric_conflict(audit)
        if conflict:
            st.warning(conflict, icon="⚖️")
        else:
            st.success("The measures do not contradict each other for this model.", icon="✅")
        what_does_this_mean("verdict")

    with st.expander("Details for data scientists: results by group"):
        rows = [{
            "Group": cap(group_label(spec, g.group)),
            "People": g.n,
            "Favorable rate": g.values["selection_rate"],
            "Accuracy": g.values["accuracy"],
            "True positive rate": g.values["tpr"],
            "False positive rate": g.values["fpr"],
            "Precision": g.values["precision"],
        } for g in audit.per_group]
        st.dataframe(
            pd.DataFrame(rows), hide_index=True,
            column_config={c: st.column_config.NumberColumn(format="percent")
                           for c in ("Favorable rate", "Accuracy", "True positive rate",
                                     "False positive rate", "Precision")},
        )
        st.caption(f"Confidence intervals: {audit.n_boot:,} bootstrap resamples within each "
                   f"group, seed {audit.seed}.")


run_page(body)
