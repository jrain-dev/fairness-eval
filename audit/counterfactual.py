"""Counterfactual flip test and single-individual explanations (FR-14, FR-15)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from audit.explain import compute_shap
from audit.types import CounterfactualResult


def flip_rate(model: Pipeline, X: pd.DataFrame, sensitive_col: str,
              max_examples: int = 10) -> CounterfactualResult:
    """Share of people whose prediction changes when only the sensitive attribute changes.

    Each person is re-predicted with every other observed group value; they count as
    flipped if any of those changes their prediction. `flips_by_direction["A→B"]` is
    the share of group A whose prediction changes when set to B.
    """
    groups = sorted(X[sensitive_col].astype(str).unique())
    original = model.predict(X)
    current = X[sensitive_col].astype(str).to_numpy()
    flipped = np.zeros(len(X), dtype=bool)
    by_direction: dict[str, float] = {}
    for target in groups:
        X_cf = X.copy()
        X_cf[sensitive_col] = target
        changed = model.predict(X_cf) != original
        for source in groups:
            if source == target:
                continue
            members = current == source
            if members.any():
                by_direction[f"{source}→{target}"] = float(changed[members].mean())
                flipped |= changed & members
    ids = [int(i) for i in X.index[flipped][:max_examples]]
    return CounterfactualResult(
        flip_rate=float(flipped.mean()) if len(X) else 0.0,
        flips_by_direction=by_direction,
        example_ids=ids,
        n=len(X),
    )


def explain_individual(model: Pipeline, X: pd.DataFrame, row_id: int, sensitive_col: str,
                       background: pd.DataFrame | None = None, top_n: int = 5) -> dict:
    """Prediction, top SHAP features, and the prediction under each other group (FR-15).

    `row_id` is an index label of X.
    """
    row = X.loc[[row_id]]
    proba = float(model.predict_proba(row)[0, 1])
    values = compute_shap(model, row, background=background if background is not None else X,
                          sample=None).iloc[0]
    top = values.reindex(values.abs().sort_values(ascending=False).index)[:top_n]
    own_group = str(row[sensitive_col].iloc[0])
    flipped = {}
    for g in sorted(X[sensitive_col].astype(str).unique()):
        if g == own_group:
            continue
        alt = row.copy()
        alt[sensitive_col] = g
        flipped[g] = {
            "prediction": int(model.predict(alt)[0]),
            "probability": float(model.predict_proba(alt)[0, 1]),
        }
    def plain(x):
        return x.item() if isinstance(x, np.generic) else x

    return {
        "row_id": plain(row_id),
        "group": own_group,
        "prediction": int(model.predict(row)[0]),
        "probability": proba,
        "top_features": [(str(f), float(v), plain(row[f].iloc[0])) for f, v in top.items()],
        "flipped": flipped,
    }
