"""Page 4: export the audit report, gated on comprehension checks (FR-23, FR-27 to FR-29)."""

from datetime import date

import pandas as pd
import streamlit as st

from guidance.progress import export_allowed, get_state, progress
from guidance.report import build_report
from ui.components import run_page
from ui.data import (
    DATASET_LABELS,
    MODEL_LABELS,
    active_checks,
    current_config,
    get_bundle,
    get_mitigation,
    get_states,
    mitigation_method,
)

PAGE_OF = {
    "disparate_impact": "1. Who is affected?", "demographic_parity": "1. Who is affected?",
    "equalized_odds": "1. Who is affected?", "all_metrics": "1. Who is affected?",
    "proxy_pathway": "2. Why?", "counterfactual": "2. Why?", "mitigation": "3. Can we fix it?",
}


def body() -> None:
    cfg = current_config()
    b = get_bundle(cfg)
    states = get_states(cfg)
    checks = active_checks(cfg)
    ids = [c.check_id for c in checks]
    counts = progress(states, ids)

    st.title("Audit report")
    st.write(f"{counts['passed']} of {counts['total']} quick checks passed, "
             f"{counts['skipped']} skipped.")
    st.dataframe(pd.DataFrame([{
        "Check": c.check_id, "Page": PAGE_OF.get(c.metric_key, ""),
        "Status": get_state(states, c.check_id).status,
        "Attempts": get_state(states, c.check_id).attempts,
    } for c in checks]), hide_index=True)

    allowed = export_allowed(states, ids)
    override = False
    if not allowed:
        st.warning("Answer the remaining quick checks before exporting, so the report reflects "
                   "results you have read correctly.", icon="🔒")
        override = st.checkbox("Export anyway. The report will record that some checks were "
                               "not passed.")

    method = mitigation_method(cfg)
    report = build_report(
        b.spec, MODEL_LABELS[cfg.model], b.audit, b.explanation, b.counterfactual,
        get_mitigation(cfg, method) if method else None, states, ids,
        expert_mode=bool(st.session_state.get("expert_mode")), override=override and not allowed,
        generated_on=date.today().isoformat(),
    )
    st.download_button(
        "Download report (Markdown)", report, file_name=f"fairness-audit-{cfg.key}.md",
        mime="text/markdown", type="primary", disabled=not (allowed or override),
    )
    st.caption(f"Dataset: {DATASET_LABELS[cfg.dataset]}.")
    if allowed or override:
        with st.expander("Preview the report"):
            st.markdown(report)


run_page(body)
