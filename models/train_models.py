"""Build, train, and save baseline models with metadata (FR-3, FR-4).

Run from the project root with either:
    python models/train_models.py
    python -m models.train_models
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Allow `python models/train_models.py` as well as `python -m models.train_models`.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import OneHotEncoder, StandardScaler  # noqa: E402

import config  # noqa: E402
from audit.data_loader import DATASET_NAMES, load_dataset, split  # noqa: E402
from audit.types import DatasetSpec  # noqa: E402

MODEL_TYPES = ("logreg", "rf")


def _classifier(model: str, seed: int):
    if model == "logreg":
        return LogisticRegression(max_iter=2000)
    if model == "rf":
        # A small, shallow forest keeps SHAP's TreeExplainer at ~12 s per 1,000 rows on
        # Adult, inside the 45 s audit budget (NFR-6). Deeper forests gain <1 point of
        # accuracy but take 2-10x longer to explain.
        return RandomForestClassifier(
            n_estimators=100, max_depth=8, min_samples_leaf=5, random_state=seed, n_jobs=-1
        )
    raise ValueError(f"Unknown model type '{model}'. Choose one of: {', '.join(MODEL_TYPES)}.")


def build_pipeline(spec: DatasetSpec, model: str = "logreg", exclude: list[str] | None = None,
                   seed: int = config.SEED) -> Pipeline:
    """One-hot encode categoricals, scale numerics, then classify.

    Columns in `exclude` (e.g. the sensitive attribute) are dropped by the pipeline,
    so callers can always pass the full feature frame.
    """
    exclude = set(exclude or [])
    numeric = [c for c in spec.numeric if c not in exclude]
    categorical = [c for c in spec.categorical if c not in exclude]
    transformers = []
    if numeric:
        transformers.append(("num", StandardScaler(), numeric))
    if categorical:
        transformers.append(
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical)
        )
    prep = ColumnTransformer(transformers, remainder="drop")
    return Pipeline([("prep", prep), ("clf", _classifier(model, seed))])


def model_features(pipeline: Pipeline) -> list[str]:
    """Original (pre-encoding) feature columns a pipeline actually uses."""
    prep = pipeline.named_steps["prep"]
    specs = getattr(prep, "transformers_", prep.transformers)
    return [c for name, _, cols in specs if name != "remainder" for c in cols]


def performance(y_true, y_pred, y_score=None) -> dict[str, float]:
    """Overall performance numbers recorded in metadata and before/after tables."""
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "selection_rate": float(np.mean(y_pred)),
    }
    if y_score is not None:
        out["roc_auc"] = float(roc_auc_score(y_true, y_score))
    return {k: round(v, 4) for k, v in out.items()}


def train_and_save(name: str, model: str, seed: int = config.SEED,
                   models_dir: Path = config.MODELS_DIR) -> Path:
    """Train a baseline model on a preloaded dataset and save .joblib + metadata JSON.

    Returns the path of the saved .joblib file.
    """
    df, spec = load_dataset(name)
    sp = split(df, spec, seed=seed)
    pipe = build_pipeline(spec, model, seed=seed)
    pipe.fit(sp.X_train, sp.y_train)
    y_pred = pipe.predict(sp.X_test)
    y_score = pipe.predict_proba(sp.X_test)[:, 1]

    stem = f"{name}_{model}"
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / f"{stem}.joblib"
    joblib.dump(pipe, model_path)
    metadata = {
        "name": stem,
        "dataset": name,
        "model": model,
        "target": spec.target,
        "sensitive_attrs": spec.sensitive_attrs,
        "features": model_features(pipe),
        "excluded_features": spec.exclude_features,
        "test_size": config.TEST_SIZE,
        "stratified_on": [spec.target, sp.sensitive],
        "metrics": performance(sp.y_test, y_pred, y_score),
        "seed": seed,
    }
    with open(models_dir / f"{stem}.json", "w") as f:
        json.dump(metadata, f, indent=2)
    return model_path


def load_model(path: Path) -> tuple[Pipeline, dict]:
    """Load a saved pipeline and its metadata JSON."""
    path = Path(path)
    with open(path.with_suffix(".json")) as f:
        metadata = json.load(f)
    return joblib.load(path), metadata


def main() -> None:
    """Train every baseline model on every preloaded dataset."""
    for name in DATASET_NAMES:
        for model in MODEL_TYPES:
            path = train_and_save(name, model)
            _, meta = load_model(path)
            m = meta["metrics"]
            print(f"{meta['name']:<14} accuracy {m['accuracy']:.4f}  "
                  f"AUC {m['roc_auc']:.4f}  -> {path.name}")


if __name__ == "__main__":
    main()
