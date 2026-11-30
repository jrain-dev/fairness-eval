"""Tests for the bias injectors and the validation runner (FR-35, FR-36)."""

import pandas as pd
import pytest

from audit.explain import cramers_v
from tests.conftest import make_synthetic
from validation.inject import inject_direct_bias, inject_proxy_bias, make_clean, subsample_group
from validation.run import render_markdown, run_scenarios


@pytest.fixture(scope="module")
def data():
    return make_synthetic(n=4000, seed=5)


def test_make_clean_keeps_group_sizes_and_breaks_the_link(data):
    df, spec = data
    clean = make_clean(df, spec, seed=1)
    assert clean["sex"].value_counts().to_dict() == df["sex"].value_counts().to_dict()
    assert cramers_v(df["proxy"], df["sex"]) > 0.7
    assert cramers_v(clean["proxy"], clean["sex"]) < 0.1
    assert make_clean(df, spec, seed=1).equals(clean)  # seeded


def test_direct_bias_flips_the_right_share_in_one_group(data):
    df, spec = data
    out = inject_direct_bias(df, spec, 0.2, seed=1, group="F")
    before = df.loc[df["sex"] == "F", "y"].sum()
    after = out.loc[out["sex"] == "F", "y"].sum()
    assert after == before - round(0.2 * before)
    assert out.loc[out["sex"] == "M", "y"].equals(df.loc[df["sex"] == "M", "y"])


def test_proxy_bias_creates_a_proxy_and_lowers_the_group_rate(data):
    df, spec = data
    clean = make_clean(df, spec, seed=2)
    out = inject_proxy_bias(clean, spec, "other", 0.3, seed=2, group="F")
    assert cramers_v(out["other"], out["sex"]) > 0.5
    rates = out.groupby("sex")["y"].mean()
    assert rates["F"] < rates["M"]


def test_subsample_group(data):
    df, spec = data
    out = subsample_group(df, spec, "F", 100, seed=3)
    assert (out["sex"] == "F").sum() == 100
    assert (out["sex"] == "M").sum() == (df["sex"] == "M").sum()
    assert len(subsample_group(df, spec, "F", 10**6, seed=3)) == len(df)


@pytest.mark.slow
def test_runner_end_to_end_on_credit():
    result = run_scenarios(seeds=2, datasets=["credit"], n_jobs=1, write=False)
    assert set(result["id"]) == {"S1", "S2", "S3", "S4", "S5"}
    assert (result["runs"] == 2).all()
    s1 = result[result["id"] == "S1"].iloc[0]
    assert s1["any_unfair_rate"] == 0
    assert result["di_after_mean"].notna().sum() == 2  # S6 rows
    text = render_markdown(result, 2, 1.0, ["a note"])
    assert "## FR-37 targets" in text and "1. a note" in text
    assert isinstance(result, pd.DataFrame)
