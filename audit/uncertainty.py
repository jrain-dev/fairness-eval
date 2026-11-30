"""Bootstrap confidence intervals, three-state verdicts, and small-group warnings
(FR-8, FR-10, FR-10b, NFR-11)."""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable

import numpy as np
import pandas as pd

import config
from audit.metrics import Counts, MetricDef, confusion_counts, encode_groups


def bootstrap_counts(y_true, y_pred, codes: np.ndarray, n_groups: int,
                     n_boot: int = config.N_BOOT, seed: int = config.SEED) -> Counts:
    """Stratified bootstrap: resample rows within each group, keeping group sizes fixed.

    Every binary metric depends only on each group's four confusion cells (TN, FP, FN,
    TP). Resampling n_g rows with replacement gives cell counts that follow a
    multinomial distribution with the observed cell shares, so we draw those counts
    directly. The result has the same distribution as row resampling, without building
    n_boot x n_g index arrays.

    Returns counts with shape (n_boot, n_groups), ready for any metric's `from_counts`.
    """
    rng = np.random.default_rng(seed)
    yt = np.asarray(y_true).astype(bool)
    yp = np.asarray(y_pred).astype(bool)
    keys = ("n", "sel", "tp", "fp", "pos", "neg", "correct")
    out = {k: np.zeros((n_boot, n_groups)) for k in keys}
    for g in range(n_groups):
        members = codes == g
        n_g = int(members.sum())
        if n_g == 0:
            continue
        t, p = yt[members], yp[members]
        cells = np.array([(~t & ~p).sum(), (~t & p).sum(), (t & ~p).sum(), (t & p).sum()])
        tn, fp, fn, tp = rng.multinomial(n_g, cells / n_g, size=n_boot).T
        out["n"][:, g] = n_g
        out["sel"][:, g] = fp + tp
        out["tp"][:, g] = tp
        out["fp"][:, g] = fp
        out["pos"][:, g] = fn + tp
        out["neg"][:, g] = tn + fp
        out["correct"][:, g] = tn + tp
    return out


def percentile_ci(samples: np.ndarray, level: float = config.CI_LEVEL) -> tuple[float, float]:
    """Percentile interval of bootstrap samples, ignoring undefined (NaN) resamples."""
    samples = np.asarray(samples, dtype=float)
    samples = samples[~np.isnan(samples)]
    if samples.size == 0:
        return (math.nan, math.nan)
    alpha = (1 - level) / 2 * 100
    lo, hi = np.percentile(samples, [alpha, 100 - alpha])
    return float(lo), float(hi)


def bootstrap_ci(metric_fn: MetricDef | Callable, y_true, y_pred, sensitive,
                 n_boot: int = config.N_BOOT, seed: int = config.SEED,
                 level: float = config.CI_LEVEL) -> tuple[float, float]:
    """95% bootstrap CI for a metric, resampling within groups.

    A registered MetricDef uses the fast vectorized path; any other callable
    `(y_true, y_pred, sensitive) -> float` is resampled one draw at a time.
    """
    codes, groups = encode_groups(sensitive)
    if isinstance(metric_fn, MetricDef):
        counts = bootstrap_counts(y_true, y_pred, codes, len(groups), n_boot, seed)
        return percentile_ci(metric_fn.from_counts(counts), level)

    rng = np.random.default_rng(seed)
    yt, yp = np.asarray(y_true), np.asarray(y_pred)
    s = np.asarray(sensitive)
    members = [np.flatnonzero(codes == g) for g in range(len(groups))]
    vals = []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(m, size=len(m)) for m in members])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            vals.append(metric_fn(yt[idx], yp[idx], s[idx]))
    return percentile_ci(np.array(vals, dtype=float), level)


def verdict(value: float, ci: tuple[float, float], threshold: float,
            higher_is_fairer: bool, group_n: int | None = None,
            min_n: int = config.MIN_GROUP_N) -> str:
    """Three-state verdict from a confidence interval (FR-8).

    fair: the whole interval is on the fair side of the threshold (the boundary counts as fair).
    unfair: the whole interval is on the unfair side.
    insufficient: the interval crosses the threshold, or is undefined, or the smallest
    group has fewer than `min_n` people. Percentile bootstrap intervals are too narrow for
    tiny groups, so they are never trusted for a Fair or Unfair verdict (validation S4).
    Never returns "fair" when the interval crosses the threshold (NFR-11).
    """
    lo, hi = ci
    if any(math.isnan(x) for x in (value, lo, hi)):
        return "insufficient"
    if group_n is not None and group_n < min_n:
        return "insufficient"
    if higher_is_fairer:
        if lo >= threshold:
            return "fair"
        if hi < threshold:
            return "unfair"
    else:
        if hi <= threshold:
            return "fair"
        if lo > threshold:
            return "unfair"
    return "insufficient"


def small_group_warnings(sensitive, min_n: int = config.MIN_GROUP_N) -> list[str]:
    """Plain-language warnings for groups smaller than `min_n` in the test set (FR-10b)."""
    counts = pd.Series(sensitive).astype(str).value_counts()
    return [
        f"Only {n} people in group '{g}' (fewer than {min_n}); "
        "results for this group are uncertain."
        for g, n in sorted(counts.items())
        if n < min_n
    ]


__all__ = [
    "bootstrap_ci",
    "bootstrap_counts",
    "confusion_counts",
    "percentile_ci",
    "small_group_warnings",
    "verdict",
]
