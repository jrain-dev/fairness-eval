"""Page 2: why does the gap exist? (FR-11 to FR-15)"""

import pandas as pd
import streamlit as st

from audit.summarize import (
    feature_label,
    group_label,
    removal_disclosure,
    summarize_counterfactual,
    summarize_explanation,
)
from ui.components import (
    cap,
    check_gate,
    gap_chart,
    pathway_card,
    run_page,
    shap_group_chart,
    what_does_this_mean,
)
from ui.data import current_config, get_bundle, get_individual


def body() -> None:
    cfg = current_config()
    b = get_bundle(cfg)
    spec, expl, cf = b.spec, b.explanation, b.counterfactual
    attr = feature_label(spec, expl.sensitive_attr)

    st.title("Why does the gap exist?")
    st.caption(
        f"The model {'sees' if b.sensitive_in_model else 'does not see'} {attr}. "
        f"Explanations use a sample of up to 1,000 people from the test set."
    )

    # Proxy pathways (FR-13a, FR-13b).
    st.header(f"Features that stand in for {attr}")
    disclosure_slot = st.container()
    cards = summarize_explanation(expl, spec)
    if not cards:
        st.success(f"No feature is both strongly linked to {attr} and a top driver of the gap.",
                   icon="✅")
    any_revealed = False
    for card in cards:
        if check_gate(cfg, card.check_id):
            pathway_card(card)
            any_revealed = True
    disclosure = removal_disclosure(expl, spec)
    if disclosure and any_revealed:
        disclosure_slot.error(f"**{disclosure}**", icon="⚠️")
    what_does_this_mean("proxy_pathway")

    st.divider()
    st.header("Which features drive the gap?")
    st.write(
        f"Each bar shows how much of the difference between {group_label(spec, expl.privileged)} "
        f"and {group_label(spec, expl.unprivileged)} a feature accounts for. Features marked "
        f"'linked to {attr}' are proxy pathways."
    )
    gap_chart(expl, spec)
    with st.expander(f"Features most closely linked to {attr}"):
        st.dataframe(pd.DataFrame(
            [{"Feature": cap(feature_label(spec, f)), "Association (0 to 1)": round(v, 2)}
             for f, v in expl.proxies]), hide_index=True)
        st.caption("Association is Cramér's V; 0.3 or more counts as strongly linked.")

    st.divider()
    st.header("What the model pays attention to for each group")
    shap_group_chart(expl, spec)
    with st.expander("Table version of this chart"):
        table = expl.shap_by_group.head(10).copy()
        table.index = [cap(feature_label(spec, f)) for f in table.index]
        table.columns = [cap(group_label(spec, g)) for g in table.columns]
        st.dataframe(table.round(4))
        st.caption("Mean absolute SHAP value per feature (log-odds for logistic regression, "
                   "probability for random forests).")

    # Counterfactual flip test (FR-14).
    st.divider()
    st.header(f"The flip test: change only {attr}")
    if check_gate(cfg, "check_counterfactual"):
        f = summarize_counterfactual(cf, spec, expl.sensitive_attr)
        (st.warning if cf.flip_rate > 0 else st.success)(
            f"**{f.headline}** {f.detail}", icon="🔁")
        if cf.flips_by_direction:
            st.dataframe(pd.DataFrame(
                [{"Change": " → ".join(cap(group_label(spec, g)) for g in k.split("→")),
                  "Share whose decision changes": v} for k, v in cf.flips_by_direction.items()]),
                hide_index=True,
                column_config={"Share whose decision changes":
                               st.column_config.NumberColumn(format="percent")})
    what_does_this_mean("counterfactual")

    # One individual (FR-15).
    st.divider()
    st.header("Look at one person")
    ids = list(b.split.X_test.index)
    suggested = cf.example_ids[0] if cf.example_ids else ids[0]
    row_id = st.selectbox(
        "Person (row id in the test set)", ids, index=ids.index(suggested),
        help="Starts on someone whose decision changes in the flip test, when there is one.",
    )
    person = get_individual(cfg, row_id)
    decision = "favorable" if person["prediction"] == 1 else "not favorable"
    st.write(f"This person is in the group **{cap(group_label(spec, person['group']))}**. "
             f"The model's decision is **{decision}** "
             f"(estimated chance {person['probability'] * 100:.0f}%).")
    st.dataframe(pd.DataFrame([
        {"Feature": cap(feature_label(spec, feat)), "This person's value": str(val),
         "Pushes the decision": "toward favorable" if contrib > 0 else "away from favorable"}
        for feat, contrib, val in person["top_features"]]), hide_index=True)
    for g, alt in person["flipped"].items():
        same = alt["prediction"] == person["prediction"]
        st.write(f"If this person were in the group **{cap(group_label(spec, g))}** instead, the "
                 f"decision would {'stay the same' if same else '**change**'} "
                 f"(estimated chance {alt['probability'] * 100:.0f}%).")


run_page(body)
