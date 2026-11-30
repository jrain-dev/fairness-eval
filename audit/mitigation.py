"""Reweighing, ThresholdOptimizer, and the fairness-vs-accuracy trade-off (FR-16 to FR-18).

Reweighing is implemented directly (Kamiran & Calders, 2012) to avoid AIF360's heavy
dependencies.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from fairlearn.postprocessing import ThresholdOptimizer
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.pipeline import Pipeline

import config
from audit.metrics import fairness_metrics, metrics_for
from audit.types import DatasetSpec, MitigationResult, Split, Thresholds
from models.train_models import build_pipeline, performance

DEFAULT_TOL_GRID = [0.0, 0.025, 0.05, 0.1, 0.15, 0.2, 0.3]


def reweighing_weights(y: pd.Series, sensitive: pd.Series) -> np.ndarray:
    """Weights that make the label independent of group in the training data:
    w(g, y) = P(g) * P(y) / P(g, y)."""
    s = pd.Series(np.asarray(sensitive).astype(str))
    y = pd.Series(np.asarray(y))
    p_g = s.value_counts(normalize=True)
    p_y = y.value_counts(normalize=True)
    p_gy = pd.crosstab(s, y, normalize=True)
    expected = p_g.to_numpy()[:, None] * p_y.reindex(p_gy.columns).to_numpy()[None, :]
    table = pd.DataFrame(expected / p_gy.to_numpy(), index=p_gy.index, columns=p_gy.columns)
    return table.stack().reindex(pd.MultiIndex.from_arrays([s, y])).to_numpy()


def _audit(y_true, y_pred, sensitive, thresholds, n_boot, seed):
    return fairness_metrics(y_true, y_pred, sensitive, thresholds, n_boot=n_boot, seed=seed)


def reweigh(spec: DatasetSpec, split: Split, model: str = "logreg",
            sensitive_in_model: bool = True, thresholds: Thresholds | None = None,
            n_boot: int = config.N_BOOT, seed: int = config.SEED) -> MitigationResult:
    """Pre-processing mitigation: retrain with reweighing and compare with the unweighted model."""
    exclude = [] if sensitive_in_model else [split.sensitive]
    base = build_pipeline(spec, model, exclude=exclude, seed=seed).fit(split.X_train, split.y_train)
    weights = reweighing_weights(split.y_train, split.s_train)
    fixed = build_pipeline(spec, model, exclude=exclude, seed=seed)
    fixed.fit(split.X_train, split.y_train, clf__sample_weight=weights)

    y_before = base.predict(split.X_test)
    y_after = fixed.predict(split.X_test)
    return MitigationResult(
        method="reweighing",
        before=_audit(split.y_test, y_before, split.s_test, thresholds, n_boot, seed),
        after=_audit(split.y_test, y_after, split.s_test, thresholds, n_boot, seed),
        performance_before=performance(split.y_test, y_before),
        performance_after=performance(split.y_test, y_after),
    )


class RoundedScores(ClassifierMixin, BaseEstimator):
    """Wraps a fitted model and rounds its scores to `decimals` places.

    Fairlearn's threshold search scans every distinct score. Rounding to 0.001 caps that
    at 1,001 candidate thresholds, which makes fitting about 3x faster on UCI Adult and
    changes disparate impact by less than 0.01.
    """

    def __init__(self, model: Pipeline | None = None, decimals: int = 3):
        self.model = model
        self.decimals = decimals

    def fit(self, X, y):
        """No-op: the wrapped model is already fitted."""
        return self

    def __sklearn_is_fitted__(self) -> bool:
        return True

    def predict_proba(self, X) -> np.ndarray:
        """Rounded class probabilities of the wrapped model."""
        return np.round(self.model.predict_proba(X), self.decimals)

    def predict(self, X) -> np.ndarray:
        """Predictions of the wrapped model."""
        return self.model.predict(X)


def _fit_threshold_optimizer(model: Pipeline, split: Split, constraint: str,
                             tol: float | None) -> ThresholdOptimizer:
    opt = ThresholdOptimizer(
        estimator=RoundedScores(model), constraints=constraint, prefit=True,
        predict_method="predict_proba", objective="accuracy_score", tol=tol,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        opt.fit(split.X_train, split.y_train, sensitive_features=split.s_train)
    return opt


def threshold_optimize(model: Pipeline, split: Split, constraint: str = "demographic_parity",
                       tol: float | None = None, thresholds: Thresholds | None = None,
                       n_boot: int = config.N_BOOT, seed: int = config.SEED) -> MitigationResult:
    """Post-processing mitigation: group-specific thresholds from Fairlearn's ThresholdOptimizer."""
    opt = _fit_threshold_optimizer(model, split, constraint, tol)
    y_before = model.predict(split.X_test)
    y_after = opt.predict(split.X_test, sensitive_features=split.s_test, random_state=seed)
    return MitigationResult(
        method=f"threshold_optimizer ({constraint})",
        before=_audit(split.y_test, y_before, split.s_test, thresholds, n_boot, seed),
        after=_audit(split.y_test, y_after, split.s_test, thresholds, n_boot, seed),
        performance_before=performance(split.y_test, y_before),
        performance_after=performance(split.y_test, y_after),
    )


def tradeoff_curve(model: Pipeline, split: Split, grid: list[float] | None = None,
                   constraint: str = "demographic_parity", seed: int = config.SEED) -> pd.DataFrame:
    """Accuracy and every fairness metric across ThresholdOptimizer tolerances (FR-18).

    `grid` lists the allowed constraint violation: 0 forces parity, larger values let the
    model stay closer to its original decisions. The unmitigated model is the first row.
    Point estimates only (no bootstrap), so the curve is quick to draw.
    """
    grid = DEFAULT_TOL_GRID if grid is None else grid
    defs = metrics_for("binary")
    rows = []

    def row(setting: str, tol: float | None, y_pred) -> dict:
        out = {"setting": setting, "tolerance": tol,
               "accuracy": performance(split.y_test, y_pred)["accuracy"]}
        out.update({m.key: m(split.y_test, y_pred, split.s_test) for m in defs})
        return out

    rows.append(row("original model", None, model.predict(split.X_test)))
    for tol in grid:
        opt = _fit_threshold_optimizer(model, split, constraint, tol)
        y_pred = opt.predict(split.X_test, sensitive_features=split.s_test, random_state=seed)
        rows.append(row(f"tolerance {tol:g}", tol, y_pred))
    return pd.DataFrame(rows)
