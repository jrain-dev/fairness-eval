"""Seeded bias injectors for the validation suite (FR-35).

Every scenario starts from a clean base (`make_clean`) in which the sensitive attribute
is randomly reassigned across rows. That makes it independent of every feature and of
the label, so the only bias left is the one a scenario deliberately plants.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from audit.types import DatasetSpec


def _sensitive(spec: DatasetSpec, sensitive: str | None) -> str:
    return sensitive or spec.sensitive_attrs[0]


def make_clean(df: pd.DataFrame, spec: DatasetSpec, seed: int,
               sensitive: str | None = None) -> pd.DataFrame:
    """S1 base: shuffle the sensitive column so group membership carries no signal.

    Group sizes are unchanged, and in expectation every group has the same label rate
    and the same feature distribution, so a correct audit should find no bias.
    """
    col = _sensitive(spec, sensitive)
    rng = np.random.default_rng(seed)
    out = df.copy()
    out[col] = rng.permutation(out[col].to_numpy())
    return out


def inject_direct_bias(df: pd.DataFrame, spec: DatasetSpec, strength: float, seed: int,
                       group: str | None = None, sensitive: str | None = None) -> pd.DataFrame:
    """S2: flip a share (`strength`) of favorable labels to unfavorable for one group.

    `group` defaults to the alphabetically first group (e.g. 'Female').
    """
    col = _sensitive(spec, sensitive)
    group = group or sorted(df[col].astype(str).unique())[0]
    rng = np.random.default_rng(seed)
    out = df.copy()
    target = out[spec.target].to_numpy().copy()
    eligible = np.flatnonzero((out[col].astype(str).to_numpy() == group)
                              & (target == spec.favorable_label))
    flip = rng.choice(eligible, size=int(round(strength * len(eligible))), replace=False)
    target[flip] = 1 - spec.favorable_label
    out[spec.target] = target
    return out


def inject_proxy_bias(df: pd.DataFrame, spec: DatasetSpec, proxy: str, strength: float,
                      seed: int, group: str | None = None, sensitive: str | None = None,
                      link: float = 0.8) -> pd.DataFrame:
    """S3: make `proxy` track the sensitive attribute, then bias labels through `proxy`.

    1. The proxy's values are split into two halves, A and B. With probability `link`,
       members of `group` get a random value from A and everyone else a value from B.
    2. A share (`strength`) of favorable labels among rows whose proxy is in A is
       flipped to unfavorable, whatever their group.

    The label bias therefore runs through the proxy, not through the attribute, and a
    model trained without the attribute still reproduces it.
    """
    col = _sensitive(spec, sensitive)
    group = group or sorted(df[col].astype(str).unique())[0]
    rng = np.random.default_rng(seed)
    out = df.copy()
    values = sorted(out[proxy].astype(str).unique())
    half_a, half_b = values[: len(values) // 2], values[len(values) // 2:]
    in_group = out[col].astype(str).to_numpy() == group
    linked = rng.random(len(out)) < link
    new_vals = out[proxy].astype(str).to_numpy().copy()
    pick_a = rng.choice(half_a, size=len(out))
    pick_b = rng.choice(half_b, size=len(out))
    new_vals = np.where(linked & in_group, pick_a, new_vals)
    new_vals = np.where(linked & ~in_group, pick_b, new_vals)
    out[proxy] = new_vals

    target = out[spec.target].to_numpy().copy()
    eligible = np.flatnonzero(np.isin(new_vals, half_a) & (target == spec.favorable_label))
    flip = rng.choice(eligible, size=int(round(strength * len(eligible))), replace=False)
    target[flip] = 1 - spec.favorable_label
    out[spec.target] = target
    return out


def subsample_group(df: pd.DataFrame, spec: DatasetSpec, group: str, n: int, seed: int,
                    sensitive: str | None = None) -> pd.DataFrame:
    """S4/S5: keep only `n` randomly chosen rows of one group (all rows if it has fewer)."""
    col = _sensitive(spec, sensitive)
    members = df.index[df[col].astype(str) == group]
    if len(members) <= n:
        return df.copy()
    rng = np.random.default_rng(seed)
    drop = rng.choice(members, size=len(members) - n, replace=False)
    return df.drop(index=drop).reset_index(drop=True)
