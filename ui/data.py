"""Cached calls into the audit engine, and session-state helpers.

The UI never computes metrics itself; it calls `audit/` through these cached functions
(NFR-7) and owns `st.session_state`.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import streamlit as st

import config
from audit.counterfactual import explain_individual
from audit.data_loader import load_dataset, split
from audit.engine import AuditBundle, run_audit, train
from audit.mitigation import reweigh, threshold_optimize, tradeoff_curve
from audit.types import CheckItem, CheckState, DatasetSpec, Misconception, MitigationResult
from guidance.checks import CheckContext, checks_for, load_checks, load_misconceptions
from guidance.progress import skip
from models.train_models import load_model, model_features

DATASET_LABELS = {"adult": "UCI Adult (income over $50K)",
                  "credit": "German Credit (good credit risk)"}
MODEL_LABELS = {"logreg": "Logistic regression (faster)", "rf": "Random forest"}
MITIGATION_LABELS = {
    "threshold": "Group-specific decision thresholds (ThresholdOptimizer)",
    "reweigh": "Retrain with balanced weights (reweighing)",
}


@dataclass(frozen=True)
class AuditConfig:
    """The sidebar choices that define one audit."""

    dataset: str
    sensitive: str
    model: str
    sensitive_in_model: bool

    @property
    def key(self) -> str:
        """A short id used to namespace widget keys and check progress."""
        return f"{self.dataset}-{self.sensitive}-{self.model}-{int(self.sensitive_in_model)}"


def current_config() -> AuditConfig:
    """The audit the sidebar currently selects."""
    s = st.session_state
    return AuditConfig(s["dataset"], s["sensitive"], s["model"], s["sensitive_in_model"])


@st.cache_data(show_spinner=False)
def get_dataset(name: str) -> tuple[pd.DataFrame, DatasetSpec]:
    """Load a preloaded dataset once per server."""
    return load_dataset(name)


def _saved_model(cfg: AuditConfig, spec: DatasetSpec):
    """Use the saved baseline model when it matches this audit (FR-4); otherwise None."""
    if cfg.sensitive != spec.sensitive_attrs[0] or not cfg.sensitive_in_model:
        return None  # saved models are split on the first attribute and see it
    path = config.MODELS_DIR / f"{cfg.dataset}_{cfg.model}.joblib"
    if not path.exists():
        return None
    pipe, meta = load_model(path)
    if meta.get("seed") != config.SEED or meta.get("features") != model_features(pipe):
        return None
    return pipe


@st.cache_resource(show_spinner=False)
def get_bundle(cfg: AuditConfig) -> AuditBundle:
    """Train (or load) the model and run the full audit once per configuration."""
    df, spec = get_dataset(cfg.dataset)
    sp = split(df, spec, sensitive=cfg.sensitive)
    model = _saved_model(cfg, spec) or train(spec, sp, cfg.model, cfg.sensitive_in_model)
    return run_audit(spec, sp, model)


@st.cache_resource(show_spinner=False)
def get_mitigation(cfg: AuditConfig, method: str) -> MitigationResult:
    """Run one mitigation for a configuration."""
    b = get_bundle(cfg)
    if method == "reweigh":
        return reweigh(b.spec, b.split, cfg.model, cfg.sensitive_in_model)
    return threshold_optimize(b.model, b.split)


@st.cache_data(show_spinner=False)
def get_tradeoff(cfg: AuditConfig) -> pd.DataFrame:
    """Fairness vs. accuracy across ThresholdOptimizer tolerances."""
    b = get_bundle(cfg)
    return tradeoff_curve(b.model, b.split)


@st.cache_data(show_spinner=False)
def get_individual(cfg: AuditConfig, row_id: int) -> dict:
    """Explanation for one person in the test set."""
    b = get_bundle(cfg)
    return explain_individual(b.model, b.split.X_test, row_id, cfg.sensitive,
                              background=b.split.X_train)


@st.cache_data(show_spinner=False)
def get_check_library() -> tuple[list[CheckItem], dict[str, Misconception]]:
    """Check templates and misconceptions, loaded from JSON (FR-30)."""
    return load_checks(), load_misconceptions()


# --- session state ---------------------------------------------------------------------

def mitigation_method(cfg: AuditConfig) -> str | None:
    """The mitigation the user applied for this configuration, if any."""
    return st.session_state.setdefault("mitigation", {}).get(cfg.key)


def set_mitigation_method(cfg: AuditConfig, method: str) -> None:
    """Remember the applied mitigation for this configuration."""
    st.session_state.setdefault("mitigation", {})[cfg.key] = method


def check_context(cfg: AuditConfig) -> CheckContext:
    """Everything the checks for this configuration can refer to."""
    b = get_bundle(cfg)
    method = mitigation_method(cfg)
    mit = get_mitigation(cfg, method) if method else None
    return CheckContext(b.audit, b.explanation, b.counterfactual, mit)


def active_checks(cfg: AuditConfig) -> list[CheckItem]:
    """Checks that guard what this configuration shows."""
    ctx = check_context(cfg)
    checks, _ = get_check_library()
    return checks_for(ctx.audit, ctx.explanation, ctx.counterfactual, ctx.mitigation, checks)


def get_states(cfg: AuditConfig) -> dict[str, CheckState]:
    """Check progress for this configuration (browser session only, NFR-10).

    `st.session_state["checks"]` always points at the current configuration's states.
    """
    by_cfg = st.session_state.setdefault("checks_by_config", {})
    states = by_cfg.setdefault(cfg.key, {})
    st.session_state["checks"] = states
    return states


def save_states(cfg: AuditConfig, states: dict[str, CheckState]) -> None:
    """Store updated check progress for this configuration."""
    st.session_state.setdefault("checks_by_config", {})[cfg.key] = states
    st.session_state["checks"] = states


def apply_expert_mode(cfg: AuditConfig) -> None:
    """In expert mode, mark every unanswered check as skipped (FR-29)."""
    if st.session_state.get("expert_mode"):
        ids = [c.check_id for c in active_checks(cfg)]
        save_states(cfg, skip(get_states(cfg), ids))
