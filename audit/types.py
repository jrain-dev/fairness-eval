"""Shared dataclasses passed between layers (section 6.3).

Nothing here imports Streamlit; the UI, guidance engine, and validation harness all
consume these objects.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import pandas as pd

import config

TaskType = Literal["binary", "multiclass", "regression"]
Verdict = Literal["fair", "unfair", "insufficient"]
CheckStatus = Literal["unseen", "passed", "failed", "skipped"]


@dataclass
class DatasetSpec:
    """Describes a dataset: what to predict, who the groups are, and how to word it."""

    name: str
    target: str
    sensitive_attrs: list[str]
    categorical: list[str]
    numeric: list[str]
    favorable_label: int = 1
    task_type: TaskType = "binary"
    # Columns never used as model features (e.g. raw age when age_group is sensitive).
    exclude_features: list[str] = field(default_factory=list)
    # Plain-language wording for summaries.
    favorable_text: str = "given the favorable outcome"
    group_labels: dict[str, str] = field(default_factory=dict)
    feature_labels: dict[str, str] = field(default_factory=dict)

    @property
    def features(self) -> list[str]:
        """All candidate feature columns, in a stable order."""
        return [*self.numeric, *self.categorical]


@dataclass
class Split:
    """A stratified train/test split for one sensitive attribute."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    sensitive: str

    @property
    def s_train(self) -> pd.Series:
        """Sensitive-attribute values for the training rows."""
        return self.X_train[self.sensitive]

    @property
    def s_test(self) -> pd.Series:
        """Sensitive-attribute values for the test rows."""
        return self.X_test[self.sensitive]


@dataclass(frozen=True)
class Thresholds:
    """Per-metric thresholds; defaults come from config."""

    disparate_impact: float = config.DI_THRESHOLD
    demographic_parity: float = config.DP_THRESHOLD
    equalized_odds: float = config.EO_THRESHOLD

    def for_metric(self, key: str) -> float:
        """Return the threshold for a metric key."""
        return float(getattr(self, key))


@dataclass
class GroupMetrics:
    """Per-group performance numbers (FR-6)."""

    group: str
    n: int
    values: dict[str, float]


@dataclass
class FairnessMetric:
    """One fairness metric with its interval and three-state verdict (FR-7, FR-8, FR-10)."""

    key: str
    name: str
    value: float
    ci_low: float
    ci_high: float
    unit: Literal["difference", "ratio"]
    threshold: float
    verdict: Verdict
    min_group_n: int
    higher_is_fairer: bool


@dataclass
class AuditResult:
    """Everything the group-fairness audit produces for one model and attribute."""

    task_type: TaskType
    sensitive_attr: str
    per_group: list[GroupMetrics]
    metrics: list[FairnessMetric]
    small_group_warnings: list[str]
    privileged: str
    unprivileged: str
    n_boot: int = config.N_BOOT
    seed: int = config.SEED

    def metric(self, key: str) -> FairnessMetric:
        """Look up a metric by key."""
        for m in self.metrics:
            if m.key == key:
                return m
        raise KeyError(key)

    def group(self, name: str) -> GroupMetrics:
        """Look up a group's metrics by group name."""
        for g in self.per_group:
            if g.group == name:
                return g
        raise KeyError(name)


@dataclass
class ProxyPathway:
    """A feature that is both linked to the sensitive attribute and drives the gap."""

    feature: str
    association: float
    gap_share: float
    direction: str
    sensitive_in_model: bool


@dataclass
class ExplanationResult:
    """SHAP by group, proxies, gap decomposition, and proxy pathways (FR-11 to FR-13b)."""

    shap_by_group: pd.DataFrame
    proxies: list[tuple[str, float]]
    gap_contrib: dict[str, float]
    pathways: list[ProxyPathway]
    sensitive_attr: str
    sensitive_in_model: bool
    privileged: str
    unprivileged: str
    total_gap: float
    target_class: int | None = None

    @property
    def bias_survives_removal(self) -> bool:
        """FR-13b: the attribute was dropped from training, yet a proxy pathway remains."""
        return (not self.sensitive_in_model) and bool(self.pathways)


@dataclass
class CounterfactualResult:
    """Counterfactual flip test (FR-14)."""

    flip_rate: float
    flips_by_direction: dict[str, float]
    example_ids: list[int]
    n: int
    mean_shift: float | None = None


@dataclass
class MitigationResult:
    """Before/after comparison for one mitigation (FR-16, FR-17)."""

    method: str
    before: AuditResult
    after: AuditResult
    performance_before: dict[str, float]
    performance_after: dict[str, float]


@dataclass
class Finding:
    """One plain-language finding (FR-20)."""

    severity: Verdict
    headline: str
    detail: str
    metric_key: str
    check_id: str


@dataclass
class CheckItem:
    """A predict-then-reveal question (FR-24).

    `options` holds stable option ids; `option_text` maps each id to its display
    template. The answer builder returns an option id, and `misconception_map` maps
    wrong option ids to misconception ids. Correct answers are never stored.
    """

    check_id: str
    metric_key: str
    prompt: str
    answer_builder: str
    options: list[str]
    misconception_map: dict[str, str]
    option_text: dict[str, str] = field(default_factory=dict)
    per_pathway: bool = False
    pathway_feature: str | None = None


@dataclass
class Misconception:
    """A known misreading with its micro-lesson (FR-25)."""

    misconception_id: str
    wrong_belief: str
    micro_lesson: str
    applies_to: list[str]


@dataclass
class CheckState:
    """Per-session progress on one check (FR-27)."""

    check_id: str
    status: CheckStatus = "unseen"
    attempts: int = 0
    misconceptions_shown: list[str] = field(default_factory=list)
