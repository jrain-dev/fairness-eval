from __future__ import annotations

import numpy as np
import pandas as pd
import shap
from scipy.stats.contingency import association
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

import config
from audit.types import ExplanationResult, ProxyPathway


def _encoded_to_original(pipeline: Pipeline) -> list[str]:
    prep = pipeline.named_steps["prep"]
    owners: list[str] = []
    for name, trans, cols in prep.transformers_:
        if name == "remainder" or trans == "drop":
            continue
        if hasattr(trans, "categories_"):
            for col, cats in zip(cols, trans.categories_, strict=True):
                owners += [col] * len(cats)
        else:
            owners += list(cols)
    return owners


def _sample(X: pd.DataFrame, n: int | None, seed: int) -> pd.DataFrame:
    if n is None or len(X) <= n:
        return X
    return X.sample(n=n, random_state=seed)


def compute_shap(model: Pipeline, X: pd.DataFrame, background: pd.DataFrame | None = None,
                 sample: int | None = config.SHAP_SAMPLE, seed: int = config.SEED) -> pd.DataFrame:
    Xs = _sample(X, sample, seed)
    prep, clf = model.named_steps["prep"], model.named_steps["clf"]
    Xt = prep.transform(Xs)
    if isinstance(clf, LogisticRegression):
        bg = _sample(background if background is not None else X, 1000, seed)
        masker = shap.maskers.Independent(prep.transform(bg), max_samples=len(bg))
        explainer = shap.LinearExplainer(clf, masker)
        values = np.asarray(explainer.shap_values(Xt))
    elif isinstance(clf, RandomForestClassifier):
        explainer = shap.TreeExplainer(clf)
        values = np.asarray(explainer.shap_values(Xt, check_additivity=False))
        if values.ndim == 3:  # (rows, features, classes): keep the favorable class
            values = values[:, :, 1]
    else:
        raise NotImplementedError(f"SHAP explanations are not set up for {type(clf).__name__}.")
    encoded = pd.DataFrame(values, index=Xs.index, columns=_encoded_to_original(model))
    return encoded.T.groupby(level=0, sort=False).sum().T


def summarize_shap_by_group(shap_values: pd.DataFrame, sensitive) -> pd.DataFrame:
    s = pd.Series(sensitive).astype(str).reindex(shap_values.index)
    table = shap_values.abs().groupby(s.values).mean().T
    table = table.loc[table.mean(axis=1).sort_values(ascending=False).index]
    table.columns = [str(c) for c in table.columns]
    return table


def shap_by_group(model: Pipeline, X: pd.DataFrame, sensitive, sample: int = config.SHAP_SAMPLE,
                  background: pd.DataFrame | None = None, seed: int = config.SEED) -> pd.DataFrame:
    values = compute_shap(model, X, background=background, sample=sample, seed=seed)
    return summarize_shap_by_group(values, pd.Series(np.asarray(sensitive), index=X.index))


def _as_categories(col: pd.Series, bins: int = 5) -> pd.Series:
    if pd.api.types.is_numeric_dtype(col) and col.nunique() > bins:
        binned = pd.qcut(col, q=bins, duplicates="drop").astype(str)
        if binned.nunique() >= 2:
            return binned
        return (col != col.mode().iloc[0]).map({True: "other", False: "most common"})
    return col.astype(str)


def cramers_v(a: pd.Series, b: pd.Series) -> float:
    ca, levels_a = pd.factorize(_as_categories(a))
    cb, levels_b = pd.factorize(_as_categories(b))
    ka, kb = len(levels_a), len(levels_b)
    if min(ka, kb) < 2:
        return 0.0
    table = np.bincount(ca * kb + cb, minlength=ka * kb).reshape(ka, kb)
    return float(association(table, method="cramer"))


def detect_proxies(X: pd.DataFrame, sensitive, top_k: int | None = config.TOP_K,
                   exclude: list[str] | None = None) -> list[tuple[str, float]]:
    s = pd.Series(np.asarray(sensitive), index=X.index).astype(str)
    exclude = set(exclude or [])
    scores = [(c, cramers_v(X[c], s)) for c in X.columns if c not in exclude]
    scores.sort(key=lambda t: (-t[1], t[0]))
    return scores if top_k is None else scores[:top_k]


def rank_groups(shap_values: pd.DataFrame, sensitive) -> tuple[str, str]:
    s = pd.Series(sensitive).astype(str).reindex(shap_values.index)
    means = shap_values.sum(axis=1).groupby(s.values).mean().sort_index()
    return str(means.idxmax()), str(means.idxmin())


def gap_contribution(shap_values: pd.DataFrame, sensitive, privileged: str | None = None,
                     unprivileged: str | None = None) -> dict[str, float]:
    s = pd.Series(sensitive).astype(str).reindex(shap_values.index)
    if privileged is None or unprivileged is None:
        privileged, unprivileged = rank_groups(shap_values, s)
    diff = shap_values[s == privileged].mean() - shap_values[s == unprivileged].mean()
    diff = diff.fillna(0.0)
    return {str(k): float(v) for k, v in diff.sort_values(ascending=False).items()}


def proxy_pathways(proxies: list[tuple[str, float]], gap_contrib: dict[str, float],
                   sensitive_in_model: bool, min_assoc: float = config.PROXY_MIN_ASSOC,
                   top_n: int = config.TOP_K, privileged: str = "") -> list[ProxyPathway]:
    total = sum(gap_contrib.values())
    widening = [(f, v) for f, v in gap_contrib.items() if v > 0][:top_n]
    assoc = dict(proxies)
    pathways = []
    for feature, contrib in widening:
        a = assoc.get(feature)
        if a is None or a < min_assoc:
            continue
        pathways.append(ProxyPathway(
            feature=feature,
            association=a,
            gap_share=float(contrib / total) if total > 0 else 0.0,
            direction=f"favors {privileged}" if privileged else "widens the gap",
            sensitive_in_model=sensitive_in_model,
        ))
    return pathways


def explain_model(model: Pipeline, X: pd.DataFrame, sensitive_col: str,
                  sensitive_in_model: bool, background: pd.DataFrame | None = None,
                  privileged: str | None = None, unprivileged: str | None = None,
                  sample: int = config.SHAP_SAMPLE, seed: int = config.SEED,
                  min_assoc: float = config.PROXY_MIN_ASSOC) -> ExplanationResult:
    sensitive = X[sensitive_col].astype(str)
    values = compute_shap(model, X, background=background, sample=sample, seed=seed)
    s_sample = sensitive.reindex(values.index)
    if privileged is None or unprivileged is None:
        privileged, unprivileged = rank_groups(values, s_sample)
    contrib = gap_contribution(values, s_sample, privileged, unprivileged)
    all_proxies = detect_proxies(X, sensitive, top_k=None, exclude=[sensitive_col])
    pathways = proxy_pathways(all_proxies, contrib, sensitive_in_model, min_assoc,
                              privileged=privileged)
    return ExplanationResult(
        shap_by_group=summarize_shap_by_group(values, s_sample),
        proxies=all_proxies[: config.TOP_K],
        gap_contrib=contrib,
        pathways=pathways,
        sensitive_attr=sensitive_col,
        sensitive_in_model=sensitive_in_model,
        privileged=privileged,
        unprivileged=unprivileged,
        total_gap=float(sum(contrib.values())),
    )
