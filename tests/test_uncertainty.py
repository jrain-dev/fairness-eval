"""Tests for bootstrap CIs, three-state verdicts, and small-group warnings."""

import math

import numpy as np
import pytest

from audit.metrics import METRICS
from audit.uncertainty import bootstrap_ci, small_group_warnings, verdict

DI = next(m for m in METRICS["binary"] if m.key == "disparate_impact")
DP = next(m for m in METRICS["binary"] if m.key == "demographic_parity")


@pytest.mark.parametrize("ci, expected", [
    ((0.85, 0.95), "fair"),          # entirely above 0.8
    ((0.80, 0.95), "fair"),          # touching the threshold counts as fair
    ((0.50, 0.70), "unfair"),        # entirely below
    ((0.70, 0.90), "insufficient"),  # crosses
])
def test_verdict_ratio_higher_is_fairer(ci, expected):
    assert verdict(sum(ci) / 2, ci, 0.8, higher_is_fairer=True) == expected


@pytest.mark.parametrize("ci, expected", [
    ((0.01, 0.05), "fair"),          # entirely below 0.1
    ((0.15, 0.30), "unfair"),        # entirely above
    ((0.05, 0.20), "insufficient"),  # crosses
])
def test_verdict_difference_lower_is_fairer(ci, expected):
    assert verdict(sum(ci) / 2, ci, 0.1, higher_is_fairer=False) == expected


def test_verdict_undefined_interval_is_insufficient():
    assert verdict(0.9, (math.nan, math.nan), 0.8, True) == "insufficient"


def test_never_fair_when_interval_crosses_threshold():
    """NFR-11, checked on many random intervals."""
    rng = np.random.default_rng(0)
    for _ in range(2000):
        lo, hi = sorted(rng.uniform(0, 1.2, size=2))
        for higher in (True, False):
            if lo < 0.8 < hi:
                assert verdict((lo + hi) / 2, (lo, hi), 0.8, higher) == "insufficient"


def _data(n_per_group, rate_a, rate_b, seed=0):
    rng = np.random.default_rng(seed)
    groups = np.array(["A"] * n_per_group + ["B"] * n_per_group)
    y_pred = np.concatenate([rng.random(n_per_group) < rate_a, rng.random(n_per_group) < rate_b])
    y_true = rng.random(2 * n_per_group) < 0.5
    return y_true.astype(int), y_pred.astype(int), groups


def test_bootstrap_is_deterministic_and_contains_point_value():
    y_true, y_pred, s = _data(500, 0.5, 0.3)
    ci1 = bootstrap_ci(DI, y_true, y_pred, s, n_boot=300, seed=7)
    ci2 = bootstrap_ci(DI, y_true, y_pred, s, n_boot=300, seed=7)
    assert ci1 == ci2
    assert ci1[0] <= DI(y_true, y_pred, s) <= ci1[1]


def test_interval_narrows_with_more_data():
    small = bootstrap_ci(DP, *_data(50, 0.5, 0.4), n_boot=300)
    large = bootstrap_ci(DP, *_data(5000, 0.5, 0.4), n_boot=300)
    assert (large[1] - large[0]) < (small[1] - small[0]) / 3


def test_vectorized_and_generic_paths_agree():
    y_true, y_pred, s = _data(1000, 0.5, 0.35)
    fast = bootstrap_ci(DI, y_true, y_pred, s, n_boot=500)
    slow = bootstrap_ci(lambda t, p, g: DI(t, p, g), y_true, y_pred, s, n_boot=500)
    assert fast == pytest.approx(slow, abs=0.02)


def test_small_group_warnings():
    s = ["A"] * 100 + ["B"] * 30
    warnings = small_group_warnings(s, min_n=50)
    assert len(warnings) == 1
    assert "'B'" in warnings[0] and "30" in warnings[0]
    assert small_group_warnings(s, min_n=20) == []


def test_tiny_groups_never_get_a_fair_or_unfair_verdict():
    assert verdict(0.3, (0.1, 0.5), 0.8, True, group_n=30) == "insufficient"
    assert verdict(0.95, (0.9, 1.0), 0.8, True, group_n=30) == "insufficient"
    assert verdict(0.3, (0.1, 0.5), 0.8, True, group_n=50) == "unfair"


def test_multinomial_bootstrap_matches_row_resampling():
    """Drawing cell counts must give the same spread as resampling rows."""
    y_true, y_pred, s = _data(400, 0.5, 0.3, seed=4)
    rng = np.random.default_rng(1)
    members = [np.flatnonzero(s == g) for g in ("A", "B")]
    rows = []
    for _ in range(2000):
        idx = np.concatenate([rng.choice(m, size=len(m)) for m in members])
        rows.append(DI(y_true[idx], y_pred[idx], s[idx]))
    direct = np.percentile(rows, [2.5, 97.5])
    fast = bootstrap_ci(DI, y_true, y_pred, s, n_boot=2000)
    assert fast == pytest.approx(tuple(direct), abs=0.02)
