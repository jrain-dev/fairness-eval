"""Load preloaded or uploaded datasets, validate them, and split them (FR-1, FR-2, FR-5)."""

from __future__ import annotations

from typing import IO

import pandas as pd
from sklearn.model_selection import train_test_split

import config
from audit.types import DatasetSpec, Split


class ValidationError(ValueError):
    """Raised when a dataset fails validation; the message is shown to the user as-is."""


_PRELOADED = {
    "adult": {
        "file": "adult.csv",
        "target": "income",
        "sensitive_attrs": ["sex", "race"],
        # fnlwgt is a census sampling weight, not a property of the person.
        "exclude_features": ["fnlwgt"],
        "favorable_text": "predicted to earn over $50K",
        "group_labels": {
            "Female": "women",
            "Male": "men",
            "White": "White people",
            "Black": "Black people",
            "Asian-Pac-Islander": "Asian or Pacific Islander people",
            "Amer-Indian-Eskimo": "American Indian or Eskimo people",
            "Other": "people of other races",
        },
        "feature_labels": {
            "marital-status": "marital status",
            "education-num": "years of education",
            "capital-gain": "capital gains",
            "capital-loss": "capital losses",
            "hours-per-week": "hours worked per week",
            "native-country": "country of origin",
        },
    },
    "credit": {
        "file": "credit.csv",
        "target": "credit_risk",
        "sensitive_attrs": ["sex", "age_group"],
        # age_group is derived from age; keeping raw age would make the
        # age_group flip test meaningless.
        "exclude_features": ["age"],
        "favorable_text": "rated a good credit risk",
        "group_labels": {
            "female": "women",
            "male": "men",
            "under_25": "people under 25",
            "25+": "people 25 and over",
        },
        "feature_labels": {
            "checking_status": "checking account status",
            "duration_months": "loan length",
            "credit_history": "credit history",
            "credit_amount": "loan amount",
            "employment_since": "time in current job",
            "installment_rate": "repayment rate",
            "other_debtors": "co-applicants or guarantors",
            "residence_since": "time at current address",
            "other_installment_plans": "other repayment plans",
            "existing_credits": "number of existing loans",
            "people_liable": "number of dependants",
            "foreign_worker": "foreign worker status",
            "age_group": "age group",
        },
    },
}

DATASET_NAMES = tuple(_PRELOADED)


def _build_spec(df: pd.DataFrame, name: str, target: str, sensitive_attrs: list[str],
                exclude: list[str], **wording: object) -> DatasetSpec:
    feature_cols = [c for c in df.columns if c != target and c not in exclude]
    numeric = [c for c in feature_cols if pd.api.types.is_numeric_dtype(df[c])]
    categorical = [c for c in feature_cols if c not in numeric]
    return DatasetSpec(
        name=name,
        target=target,
        sensitive_attrs=list(sensitive_attrs),
        categorical=categorical,
        numeric=numeric,
        exclude_features=list(exclude),
        **wording,  # type: ignore[arg-type]
    )


def load_dataset(name: str) -> tuple[pd.DataFrame, DatasetSpec]:
    """Load a preloaded dataset by name ("adult" or "credit") from the data/ folder."""
    if name not in _PRELOADED:
        choices = ", ".join(DATASET_NAMES)
        raise ValidationError(f"Unknown dataset '{name}'. Choose one of: {choices}.")
    info = dict(_PRELOADED[name])
    path = config.DATA_DIR / info.pop("file")
    if not path.exists():
        raise ValidationError(
            f"{path.name} is missing from the data folder. "
            "Run `python data/download_data.py` first."
        )
    df = pd.read_csv(path)
    # Sensitive values are group labels; keep them as strings.
    for col in info["sensitive_attrs"]:
        df[col] = df[col].astype(str)
    spec = _build_spec(
        df,
        name,
        info.pop("target"),
        info.pop("sensitive_attrs"),
        info.pop("exclude_features"),
        **info,
    )
    return df, spec


def load_csv(file: str | IO, target: str, sensitive: str) -> tuple[pd.DataFrame, DatasetSpec]:
    """Load and validate an uploaded CSV (FR-2, FR-5).

    Raises ValidationError with a message that can be shown to the user as-is.
    """
    try:
        df = pd.read_csv(file)
    except Exception as exc:  # pandas raises many types for malformed files
        raise ValidationError(f"Could not read the file as CSV: {exc}") from exc

    if len(df) > config.MAX_UPLOAD_ROWS:
        raise ValidationError(
            f"The file has {len(df):,} rows; the limit is {config.MAX_UPLOAD_ROWS:,}."
        )
    for col, role in ((target, "target"), (sensitive, "sensitive attribute")):
        if col not in df.columns:
            raise ValidationError(f"The {role} column '{col}' is not in the file.")
    if target == sensitive:
        raise ValidationError("The target and the sensitive attribute must be different columns.")

    df = df.dropna(subset=[target, sensitive])
    values = sorted(df[target].unique().tolist(), key=str)
    if len(values) != 2:
        raise ValidationError(
            f"The target '{target}' must have exactly two values; it has {len(values)}."
        )
    favorable = 1 if set(values) == {0, 1} else values[1]
    df[target] = (df[target] == favorable).astype(int)

    df[sensitive] = df[sensitive].astype(str)
    if df[sensitive].nunique() < 2:
        raise ValidationError(f"The sensitive attribute '{sensitive}' has only one group.")

    df = df.dropna().reset_index(drop=True)
    if len(df) < 100:
        raise ValidationError(
            "After removing rows with missing values, fewer than 100 rows remain."
        )

    spec = _build_spec(df, "upload", target, [sensitive], [],
                       favorable_text=f"given {target} = {favorable}")
    return df, spec


def split(df: pd.DataFrame, spec: DatasetSpec, seed: int = config.SEED,
          sensitive: str | None = None, test_size: float = config.TEST_SIZE) -> Split:
    """Stratified train/test split on target and sensitive attribute.

    X keeps every candidate feature, including all sensitive columns, so the
    counterfactual test can flip them; the model pipeline decides which it uses.
    """
    sensitive = sensitive or spec.sensitive_attrs[0]
    if sensitive not in spec.sensitive_attrs:
        raise ValidationError(f"'{sensitive}' is not a sensitive attribute of {spec.name}.")
    X = df[spec.features]
    y = df[spec.target].astype(int)
    strata = y.astype(str) + "|" + df[sensitive].astype(str)
    if strata.value_counts().min() < 2:
        strata = y  # a stratum too small to split; fall back to target only
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=strata
    )
    return Split(X_train, X_test, y_train, y_test, sensitive)
