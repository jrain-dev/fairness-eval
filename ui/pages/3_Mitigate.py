"""Page 3: can we fix it, and what does it cost? (FR-16 to FR-18)"""

import pandas as pd
import streamlit as st

from audit.summarize import METRIC_TITLES, VERDICT_WORDS
from ui.components import VERDICT_ICONS, check_gate, fmt_metric, run_page, tradeoff_chart
from ui.data import (
    MITIGATION_LABELS,
    current_config,
    get_mitigation,
    get_tradeoff,
    mitigation_method,
    set_mitigation_method,
)


def body() -> None:
    cfg = current_config()
    st.title("Can we fix it, and what does it cost?")
    st.write("Pick a fix and apply it. You will see fairness and accuracy before and after.")

    current = mitigation_method(cfg)
    choice = st.radio("Fix to try", list(MITIGATION_LABELS), format_func=MITIGATION_LABELS.get,
                      index=list(MITIGATION_LABELS).index(current) if current else 0)
    if st.button("Apply this fix", type="primary"):
        with st.spinner("Applying the fix…"):
            get_mitigation(cfg, choice)
        set_mitigation_method(cfg, choice)
        st.rerun()

    if current:
        st.divider()
        st.header(f"Before and after: {MITIGATION_LABELS[current]}")
        result = get_mitigation(cfg, current)
        if check_gate(cfg, "check_mitigation"):
            acc_b = result.performance_before["accuracy"]
            acc_a = result.performance_after["accuracy"]
            rows = [{"Measure": "Accuracy", "Before": f"{acc_b * 100:.1f}%",
                     "After": f"{acc_a * 100:.1f}%"}]
            for b, a in zip(result.before.metrics, result.after.metrics, strict=True):
                rows.append({
                    "Measure": METRIC_TITLES.get(b.key, b.name),
                    "Before": f"{VERDICT_ICONS[b.verdict]} {fmt_metric(b.value, b.unit)} "
                              f"({VERDICT_WORDS[b.verdict]})",
                    "After": f"{VERDICT_ICONS[a.verdict]} {fmt_metric(a.value, a.unit)} "
                             f"({VERDICT_WORDS[a.verdict]})",
                })
            st.dataframe(pd.DataFrame(rows), hide_index=True)
            change = (acc_a - acc_b) * 100
            st.info(f"Accuracy {'fell' if change < 0 else 'rose'} by {abs(change):.1f} "
                    "percentage points. Whether that trade is worth it is a judgment for people, "
                    "not the tool.", icon="⚖️")

    st.divider()
    st.header("Explore the trade-off")
    st.write("Group-specific thresholds can be applied more or less strictly. Stricter settings "
             "move the rate ratio toward 1.0 (equal rates) but usually cost some accuracy.")
    with st.spinner("Computing the trade-off curve…"):
        curve = get_tradeoff(cfg)
    tradeoff_chart(curve)
    with st.expander("Table version of this chart"):
        table = curve[["setting", "accuracy", "disparate_impact", "demographic_parity"]].copy()
        table.columns = ["Setting", "Accuracy", "Rate ratio", "Rate gap"]
        st.dataframe(table.round(3), hide_index=True)
        st.caption("'Tolerance' is how far the groups' rates may differ; 0 forces equal rates.")


run_page(body)
