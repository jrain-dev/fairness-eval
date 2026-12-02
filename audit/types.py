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
        return [*self.numeric, *self.categorical]


@dataclass
class Split:

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    sensitive: str

    @property
    def s_train(self) -> pd.Series:
        return self.X_train[self.sensitive]

    @property
    def s_test(self) -> pd.Series:
        return self.X_test[self.sensitive]


@dataclass(frozen=True)
class Thresholds:

    disparate_impact: float = config.DI_THRESHOLD
    demographic_parity: float = config.DP_THRESHOLD
    equalized_odds: float = config.EO_THRESHOLD

    def for_metric(self, key: str) -> float:
        return float(getattr(self, key))


@dataclass
class GroupMetrics:

    group: str
    n: int
    values: dict[str, float]


@dataclass
class FairnessMetric:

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
        for m in self.metrics:
            if m.key == key:
                return m
        raise KeyError(key)

    def group(self, name: str) -> GroupMetrics:
        for g in self.per_group:
            if g.group == name:
                return g
        raise KeyError(name)


@dataclass
class ProxyPathway:

    feature: str
    association: float
    gap_share: float
    direction: str
    sensitive_in_model: bool


@dataclass
class ExplanationResult:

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
        return (not self.sensitive_in_model) and bool(self.pathways)


@dataclass
class CounterfactualResult:

    flip_rate: float
    flips_by_direction: dict[str, float]
    example_ids: list[int]
    n: int
    mean_shift: float | None = None


@dataclass
class MitigationResult:

    method: str
    before: AuditResult
    after: AuditResult
    performance_before: dict[str, float]
    performance_after: dict[str, float]


@dataclass
class Finding:

    severity: Verdict
    headline: str
    detail: str
    metric_key: str
    check_id: str


@dataclass
class CheckItem:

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

    misconception_id: str
    wrong_belief: str
    micro_lesson: str
    applies_to: list[str]


@dataclass
class CheckState:

    check_id: str
    status: CheckStatus = "unseen"
    attempts: int = 0
    misconceptions_shown: list[str] = field(default_factory=list)
