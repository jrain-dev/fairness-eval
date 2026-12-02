from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.pipeline import Pipeline

import config
from audit.counterfactual import flip_rate
from audit.explain import explain_model
from audit.metrics import fairness_metrics
from audit.types import (
    AuditResult,
    CounterfactualResult,
    DatasetSpec,
    ExplanationResult,
    Split,
    Thresholds,
)
from models.train_models import build_pipeline, model_features


@dataclass
class AuditBundle:
    spec: DatasetSpec
    split: Split
    model: Pipeline
    sensitive_in_model: bool
    y_pred: np.ndarray
    y_score: np.ndarray
    audit: AuditResult
    explanation: ExplanationResult | None
    counterfactual: CounterfactualResult | None


def train(spec: DatasetSpec, split: Split, model: str = "logreg",
          sensitive_in_model: bool = True, seed: int = config.SEED) -> Pipeline:
    exclude = [] if sensitive_in_model else [split.sensitive]
    return build_pipeline(spec, model, exclude=exclude, seed=seed).fit(split.X_train, split.y_train)


def run_audit(spec: DatasetSpec, split: Split, model: Pipeline,
              thresholds: Thresholds | None = None, *, n_boot: int = config.N_BOOT,
              seed: int = config.SEED, min_group_n: int = config.MIN_GROUP_N,
              shap_sample: int = config.SHAP_SAMPLE, explain: bool = True,
              counterfactual: bool = True) -> AuditBundle:
    if spec.task_type != "binary":
        raise NotImplementedError(f"Audits for '{spec.task_type}' tasks are not implemented yet.")
    X_test, s_test = split.X_test, split.s_test
    y_pred = model.predict(X_test)
    y_score = model.predict_proba(X_test)[:, 1]
    audit = fairness_metrics(split.y_test, y_pred, s_test, thresholds, n_boot=n_boot,
                             seed=seed, min_group_n=min_group_n)
    sensitive_in_model = split.sensitive in model_features(model)
    explanation = None
    if explain:
        explanation = explain_model(
            model, X_test, split.sensitive, sensitive_in_model, background=split.X_train,
            privileged=audit.privileged, unprivileged=audit.unprivileged,
            sample=shap_sample, seed=seed,
        )
    cf = flip_rate(model, X_test, split.sensitive) if counterfactual else None
    return AuditBundle(spec, split, model, sensitive_in_model, y_pred, y_score, audit,
                       explanation, cf)
