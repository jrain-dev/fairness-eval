"""Tests for dataset loading, upload validation, splitting, and the audit engine."""

import io

import pandas as pd
import pytest

from audit.data_loader import ValidationError, load_csv, load_dataset
from audit.engine import run_audit, train


@pytest.mark.parametrize("name, target, sensitive", [
    ("adult", "income", ["sex", "race"]),
    ("credit", "credit_risk", ["sex", "age_group"]),
])
def test_preloaded_datasets(name, target, sensitive):
    df, spec = load_dataset(name)
    assert spec.target == target and spec.sensitive_attrs == sensitive
    assert set(df[target].unique()) == {0, 1}
    assert all(s in spec.features for s in sensitive)
    assert target not in spec.features
    assert not set(spec.exclude_features) & set(spec.features)


def test_unknown_dataset():
    with pytest.raises(ValidationError, match="Unknown dataset"):
        load_dataset("nope")


def test_split_is_stratified_70_30(synthetic):
    df, spec, sp = synthetic
    assert len(sp.X_test) == pytest.approx(0.3 * len(df), abs=1)
    for part_s, part_y in ((sp.s_train, sp.y_train), (sp.s_test, sp.y_test)):
        rates = part_y.groupby(part_s.values).mean()
        full = df.groupby("sex")["y"].mean()
        assert rates.to_numpy() == pytest.approx(full.to_numpy(), abs=0.02)


def _csv(df: pd.DataFrame) -> io.StringIO:
    return io.StringIO(df.to_csv(index=False))


def test_load_csv_valid():
    df = pd.DataFrame({"x": range(200), "g": ["a", "b"] * 100, "label": ["yes", "no"] * 100})
    out, spec = load_csv(_csv(df), "label", "g")
    assert set(out["label"]) == {0, 1}
    assert spec.sensitive_attrs == ["g"] and "x" in spec.numeric


@pytest.mark.parametrize("frame, target, sensitive, message", [
    (pd.DataFrame({"x": range(200), "g": ["a"] * 200, "y": [0, 1] * 100}), "y", "g", "one group"),
    (pd.DataFrame({"x": range(200), "g": ["a", "b"] * 100, "y": [0, 1, 2, 3] * 50}), "y", "g",
     "exactly two values"),
    (pd.DataFrame({"x": range(200), "y": [0, 1] * 100}), "y", "g", "not in the file"),
    (pd.DataFrame({"x": range(200), "g": ["a", "b"] * 100, "y": [0, 1] * 100}), "y", "y",
     "different columns"),
])
def test_load_csv_rejects_bad_input(frame, target, sensitive, message):
    with pytest.raises(ValidationError, match=message):
        load_csv(_csv(frame), target, sensitive)


def test_load_csv_row_limit(monkeypatch):
    monkeypatch.setattr("config.MAX_UPLOAD_ROWS", 100)
    df = pd.DataFrame({"g": ["a", "b"] * 100, "y": [0, 1] * 100})
    with pytest.raises(ValidationError, match="limit"):
        load_csv(_csv(df), "y", "g")


def test_run_audit_end_to_end(synthetic):
    _, spec, sp = synthetic
    model = train(spec, sp, "logreg", sensitive_in_model=False)
    bundle = run_audit(spec, sp, model, n_boot=100, shap_sample=200)
    assert not bundle.sensitive_in_model
    assert bundle.counterfactual.flip_rate == 0.0
    assert bundle.explanation.bias_survives_removal
    assert bundle.audit.metric("disparate_impact").verdict == "unfair"
