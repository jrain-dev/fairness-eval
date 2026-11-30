from pathlib import Path

import pandas as pd
from ucimlrepo import fetch_ucirepo

try:
    from config import DATA_DIR
except ImportError:
    DATA_DIR = Path(__file__).resolve().parent

#-- Updated names and codes from the UCI Table
GERMAN_COLUMNS = {
    "Attribute1": "checking_status",
    "Attribute2": "duration_months",
    "Attribute3": "credit_history",
    "Attribute4": "purpose",
    "Attribute5": "credit_amount",
    "Attribute6": "savings",
    "Attribute7": "employment_since",
    "Attribute8": "installment_rate",
    "Attribute9": "personal_status_sex",
    "Attribute10": "other_debtors",
    "Attribute11": "residence_since",
    "Attribute12": "property",
    "Attribute13": "age",
    "Attribute14": "other_installment_plans",
    "Attribute15": "housing",
    "Attribute16": "existing_credits",
    "Attribute17": "job",
    "Attribute18": "people_liable",
    "Attribute19": "telephone",
    "Attribute20": "foreign_worker",
}

GERMAN_SEX_CODES = {
    "A91": "male",    # divorced/separated
    "A92": "female",  # divorced/separated/married
    "A93": "male",    # single
    "A94": "male",    # married/widowed
    "A95": "female",  # single
}

AGE_CUTOFF = 25

#--- Fetch datasets
adult = fetch_ucirepo(id=2)
statlog_german_credit_data = fetch_ucirepo(id=144)

adultX = adult.data.features
adulty = adult.data.targets
creditX = statlog_german_credit_data.data.features
credity = statlog_german_credit_data.data.targets

#--- Clean adult data
adultClean = pd.concat([adultX, adulty], axis=1)
adultClean = adultClean.replace("?", pd.NA)

# original test split writes labels with a trailing period (">50K.").
labels = adultClean["income"].astype(str).str.strip().str.rstrip(".")
unexpected = set(labels.unique()) - {">50K", "<=50K"}
if unexpected:
    raise ValueError(f"Unexpected Adult income labels: {sorted(unexpected)}")
adultClean["income"] = (labels == ">50K").astype(int)

# drop rows with missing values
before = len(adultClean)
adultClean = adultClean.dropna().reset_index(drop=True)
print(f"  Adult: dropped {before - len(adultClean):,} rows with missing values")

#--- Clean credit data
creditClean = pd.concat([creditX, credity], axis=1).rename(columns=GERMAN_COLUMNS)

target_col = credity.columns[0]  # "class" in ucimlrepo: 1 = good, 2 = bad
codes = set(creditClean[target_col].unique())

if codes != {1, 2}:
    raise ValueError(f"Unexpected German Credit target codes: {sorted(codes)}")

creditClean["credit_risk"] = (creditClean[target_col] == 1).astype(int)
creditClean = creditClean.drop(columns=[target_col])

creditClean["sex"] = creditClean["personal_status_sex"].map(GERMAN_SEX_CODES)
if creditClean["sex"].isna().any():
    bad = sorted(creditClean.loc[creditClean["sex"].isna(), "personal_status_sex"].unique())
    raise ValueError(f"Unmapped personal status codes: {bad}")
creditClean = creditClean.drop(columns=["personal_status_sex"])  # keep sex only, not marital status

creditClean["age_group"] = (creditClean["age"] >= AGE_CUTOFF).map({True: "25+", False: "under_25"})

#-- Save Datasets
DATA_DIR.mkdir(parents=True, exist_ok=True)
adultClean.to_csv(DATA_DIR / "adult.csv", index=False)
creditClean.to_csv(DATA_DIR / "credit.csv", index=False)

