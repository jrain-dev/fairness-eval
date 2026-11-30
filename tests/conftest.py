"""Shared fixtures: a small synthetic dataset with a planted proxy, and UCI Adult."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from audit.data_loader import load_dataset, split
from audit.types import DatasetSpec, Split
from models.train_models import build_pipeline


def make_synthetic(n: int = 3000, seed: int = 0, proxy_strength: float = 0.9,
                   direct: float = 0.0) -> tuple[pd.DataFrame, DatasetSpec]:
    """Binary data where `proxy` tracks `sex` and drives the label.

    `direct` adds a bias that uses `sex` itself.
    """
    rng = np.random.default_rng(seed)
    sex = rng.choice(["F", "M"], size=n)
    follows = rng.random(n) < proxy_strength
    proxy = np.where(follows, np.where(sex == "M", "a", "b"), rng.choice(["a", "b"], size=n))
    x1 = rng.normal(size=n)
    logit = 1.5 * x1 + 1.5 * (proxy == "a") - 0.75 + direct * (sex == "M")
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    df = pd.DataFrame({
        "x1": x1,
        "x2": rng.normal(size=n),
        "proxy": proxy,
        "other": rng.choice(["p", "q", "r"], size=n),
        "sex": sex,
        "y": y,
    })
    spec = DatasetSpec(
        name="synthetic", target="y", sensitive_attrs=["sex"],
        categorical=["proxy", "other", "sex"], numeric=["x1", "x2"],
        favorable_text="approved", group_labels={"F": "women", "M": "men"},
    )
    return df, spec


@pytest.fixture(scope="session")
def synthetic() -> tuple[pd.DataFrame, DatasetSpec, Split]:
    df, spec = make_synthetic()
    return df, spec, split(df, spec, seed=42)


@pytest.fixture(scope="session")
def synthetic_models(synthetic):
    """Logistic regression with and without the sensitive column."""
    _, spec, sp = synthetic
    with_s = build_pipeline(spec, "logreg").fit(sp.X_train, sp.y_train)
    without_s = build_pipeline(spec, "logreg", exclude=["sex"]).fit(sp.X_train, sp.y_train)
    return with_s, without_s


@pytest.fixture(scope="session")
def adult():
    """UCI Adult split on sex, with a fitted logistic regression."""
    df, spec = load_dataset("adult")
    sp = split(df, spec, sensitive="sex")
    model = build_pipeline(spec, "logreg").fit(sp.X_train, sp.y_train)
    return spec, sp, model
