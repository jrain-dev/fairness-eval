"""Per-group metrics and group fairness metrics (FR-6, FR-7).

Fairness metrics live in a registry keyed by task type (section 10.1). Each metric is
computed from per-group confusion counts, so the same definition serves both the
point estimate and the vectorized bootstrap in `audit.uncertainty`.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

import config
from audit.types import AuditResult, FairnessMetric, GroupMetrics, Thresholds

# Per-group counts: arrays whose last axis is the group axis.
Counts = dict[str, np.ndarray]


def encode_groups(sensitive) -> tuple[np.ndarray, list[str]]:
    """Map group labels to integer codes; groups are sorted for deterministic output."""
    codes, groups = pd.factorize(pd.Series(sensitive).astype(str), sort=True)
    return codes.astype(np.int64), [str(g) for g in groups]


def confusion_counts(y_true, y_pred, codes: np.ndarray, n_groups: int) -> Counts:
    """Per-group counts needed by every binary metric."""
    yt = np.asarray(y_true).astype(bool)
    yp = np.asarray(y_pred).astype(bool)
    def count(mask):
        return np.bincount(codes, weights=mask, minlength=n_groups).astype(float)
    n = np.bincount(codes, minlength=n_groups).astype(float)
    sel = count(yp)
    tp = count(yt & yp)
    pos = count(yt)
    correct = count(yt == yp)
    return {"n": n, "sel": sel, "tp": tp, "fp": sel - tp, "pos": pos, "neg": n - pos,
            "correct": correct}


def _div(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(b > 0, a / np.where(b > 0, b, 1), np.nan)


def rates(c: Counts) -> dict[str, np.ndarray]:
    """Selection rate, accuracy, TPR, FPR, and precision per group."""
    return {
        "selection_rate": _div(c["sel"], c["n"]),
        "accuracy": _div(c["correct"], c["n"]),
        "tpr": _div(c["tp"], c["pos"]),
        "fpr": _div(c["fp"], c["neg"]),
        "precision": _div(c["tp"], c["sel"]),
    }


def _spread(x: np.ndarray) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmax(x, axis=-1) - np.nanmin(x, axis=-1)


def _dp_difference(c: Counts) -> np.ndarray:
    return _spread(rates(c)["selection_rate"])


def _eo_difference(c: Counts) -> np.ndarray:
    r = rates(c)
    return np.maximum(_spread(r["tpr"]), _spread(r["fpr"]))


def _di_ratio(c: Counts) -> np.ndarray:
    sr = rates(c)["selection_rate"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return _div(np.nanmin(sr, axis=-1), np.nanmax(sr, axis=-1))


@dataclass(frozen=True)
class MetricDef:
    """A registered fairness metric.

    Calling it as `metric(y_true, y_pred, sensitive)` returns the point value; the
    bootstrap uses `from_counts` directly on resampled counts.
    """

    key: str
    name: str
    unit: str
    higher_is_fairer: bool
    from_counts: Callable[[Counts], np.ndarray]

    def __call__(self, y_true, y_pred, sensitive) -> float:
        codes, groups = encode_groups(sensitive)
        return float(self.from_counts(confusion_counts(y_true, y_pred, codes, len(groups))))


METRICS: dict[str, list[MetricDef]] = {
    "binary": [
        MetricDef("disparate_impact", "Disparate impact ratio", "ratio", True, _di_ratio),
        MetricDef("demographic_parity", "Demographic parity difference", "difference", False,
                  _dp_difference),
        MetricDef("equalized_odds", "Equalized odds difference", "difference", False,
                  _eo_difference),
    ],
}


def metrics_for(task_type: str) -> list[MetricDef]:
    """Registered metrics for a task type (FR-31: unsupported types raise clearly)."""
    if task_type not in METRICS:
        raise NotImplementedError(
            f"Fairness metrics for '{task_type}' tasks are not implemented yet; "
            "only binary classification is supported."
        )
    return METRICS[task_type]


def group_metrics(y_true, y_pred, sensitive) -> list[GroupMetrics]:
    """Selection rate, accuracy, TPR, FPR, and precision for each group (FR-6)."""
    codes, groups = encode_groups(sensitive)
    c = confusion_counts(y_true, y_pred, codes, len(groups))
    r = rates(c)
    return [
        GroupMetrics(group=g, n=int(c["n"][i]), values={k: float(v[i]) for k, v in r.items()})
        for i, g in enumerate(groups)
    ]


def privileged_groups(per_group: list[GroupMetrics]) -> tuple[str, str]:
    """(privileged, unprivileged): the groups with the highest and lowest selection rate."""
    ranked = sorted(per_group, key=lambda g: (g.values["selection_rate"], g.group))
    return ranked[-1].group, ranked[0].group


def fairness_metrics(y_true, y_pred, sensitive, thresholds: Thresholds | None = None, *,
                     task_type: str = "binary", n_boot: int = config.N_BOOT,
                     seed: int = config.SEED, min_group_n: int = config.MIN_GROUP_N,
                     level: float = config.CI_LEVEL) -> AuditResult:
    """Every registered metric with a bootstrap CI and three-state verdict (FR-7, FR-8, FR-10)."""
    from audit.uncertainty import bootstrap_counts, percentile_ci, small_group_warnings, verdict

    thresholds = thresholds or Thresholds()
    defs = metrics_for(task_type)
    codes, groups = encode_groups(sensitive)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    point_counts = confusion_counts(y_true, y_pred, codes, len(groups))
    boot = bootstrap_counts(y_true, y_pred, codes, len(groups), n_boot=n_boot, seed=seed)
    per_group = group_metrics(y_true, y_pred, sensitive)
    smallest = int(point_counts["n"].min())
    # Per-group selection-rate intervals, for charts with error bars.
    boot_sr = rates(boot)["selection_rate"]
    for i, g in enumerate(per_group):
        lo, hi = percentile_ci(boot_sr[:, i], level)
        g.values["selection_rate_ci_low"] = lo
        g.values["selection_rate_ci_high"] = hi

    results = []
    for m in defs:
        value = float(m.from_counts(point_counts))
        ci = percentile_ci(m.from_counts(boot), level)
        threshold = thresholds.for_metric(m.key)
        results.append(FairnessMetric(
            key=m.key, name=m.name, value=value, ci_low=ci[0], ci_high=ci[1], unit=m.unit,
            threshold=threshold,
            verdict=verdict(value, ci, threshold, m.higher_is_fairer, smallest, min_group_n),
            min_group_n=smallest, higher_is_fairer=m.higher_is_fairer,
        ))
    privileged, unprivileged = privileged_groups(per_group)
    return AuditResult(
        task_type=task_type,  # type: ignore[arg-type]
        sensitive_attr=str(getattr(sensitive, "name", "") or "group"),
        per_group=per_group,
        metrics=results,
        small_group_warnings=small_group_warnings(sensitive, min_group_n),
        privileged=privileged,
        unprivileged=unprivileged,
        n_boot=n_boot,
        seed=seed,
    )
