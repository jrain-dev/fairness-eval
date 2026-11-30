"""EFAD entry point: streamlit run app.py

Holds the sidebar (dataset, attribute, model, settings), runs the cached audit, shows
check progress, and routes to the four pages.
"""

from __future__ import annotations

import streamlit as st

from audit.data_loader import DATASET_NAMES, ValidationError
from guidance.progress import progress
from ui.data import (
    DATASET_LABELS,
    MODEL_LABELS,
    active_checks,
    apply_expert_mode,
    current_config,
    get_bundle,
    get_dataset,
    get_states,
)

st.set_page_config(page_title="Fairness Audit Dashboard", page_icon="⚖️", layout="wide")

pages = st.navigation([
    st.Page("ui/pages/1_Audit.py", title="1. Who is affected?", icon="📊", default=True),
    st.Page("ui/pages/2_Explain.py", title="2. Why?", icon="🔍"),
    st.Page("ui/pages/3_Mitigate.py", title="3. Can we fix it?", icon="🛠️"),
    st.Page("ui/pages/4_Report.py", title="4. Report", icon="📄"),
])

with st.sidebar:
    st.title("⚖️ Fairness audit")
    st.selectbox("Dataset", DATASET_NAMES, format_func=DATASET_LABELS.get, key="dataset")
    try:
        _, spec = get_dataset(st.session_state["dataset"])
    except ValidationError as exc:
        st.error(str(exc), icon="🚫")
        st.stop()
    attrs = spec.sensitive_attrs
    if st.session_state.get("sensitive") not in attrs:
        st.session_state["sensitive"] = attrs[0]
    st.selectbox("Compare groups by", attrs,
                 format_func=lambda a: spec.feature_labels.get(a, a).capitalize(),
                 key="sensitive")
    st.selectbox("Model", list(MODEL_LABELS), format_func=MODEL_LABELS.get, key="model")
    chosen = st.session_state["sensitive"]
    attr_label = spec.feature_labels.get(chosen, chosen)
    st.toggle(f"Let the model see {attr_label}", value=True, key="sensitive_in_model",
              help="Turn this off to train the model without the attribute and see whether "
                   "the bias survives through other features.")
    st.divider()
    st.toggle("Expert mode: skip the quick checks", value=False, key="expert_mode",
              help="Skipped checks are noted in the exported report.")

cfg = current_config()
try:
    with st.spinner("Running the audit. The first run for a setting can take up to 30 seconds…"):
        bundle = get_bundle(cfg)
except (ValidationError, NotImplementedError) as exc:
    st.error(str(exc), icon="🚫")
    st.stop()
except Exception as exc:  # never show a raw stack trace (NFR-15)
    st.error(f"The audit could not be run for this setting. Details: {exc}", icon="🚫")
    st.stop()

apply_expert_mode(cfg)
with st.sidebar:
    ids = [c.check_id for c in active_checks(cfg)]
    counts = progress(get_states(cfg), ids)
    done = counts["passed"] + counts["skipped"]
    st.markdown("**Quick checks**")
    st.progress(done / counts["total"] if counts["total"] else 1.0,
                text=f"{counts['passed']} passed, {counts['skipped']} skipped, "
                     f"{counts['total'] - done} to go")

pages.run()
