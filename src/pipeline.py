"""
pipeline.py  —  LendGuard AI v2 Preprocessing Pipeline
All data transforms needed for training and inference.
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings("ignore")

# ── Schema constants ───────────────────────────────────────────────────────────
TARGET = "Default"

NUMERIC_COLS = [
    "Age", "Income", "LoanAmount", "CreditScore", "MonthsEmployed",
    "NumCreditLines", "InterestRate", "LoanTerm", "DTIRatio",
    "HasMortgage", "HasDependents", "HasCoSigner",
]

CATEGORICAL_COLS = ["Education", "EmploymentType", "MaritalStatus", "LoanPurpose"]

EDUCATION_VALS    = ["High School", "Bachelor's", "Master's", "PhD"]
EMPLOYMENT_VALS   = ["Full-time", "Part-time", "Self-employed", "Unemployed"]
MARITAL_VALS      = ["Single", "Married", "Divorced"]
PURPOSE_VALS      = ["Auto", "Business", "Education", "Home", "Other"]


# ── Step 1: Handle missing values ──────────────────────────────────────────────
def handle_missing(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in NUMERIC_COLS:
        if col in df.columns and df[col].isnull().any():
            df[col].fillna(df[col].median(), inplace=True)
    for col in CATEGORICAL_COLS:
        if col in df.columns and df[col].isnull().any():
            df[col].fillna(df[col].mode()[0], inplace=True)
    df.dropna(subset=[TARGET], inplace=True)
    return df


# ── Step 2: Feature engineering ───────────────────────────────────────────────
def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    safe_income   = df["Income"].replace(0, np.nan).fillna(df["Income"].median())
    safe_loanterm = df["LoanTerm"].replace(0, np.nan).fillna(36)

    df["LoanToIncome"]         = (df["LoanAmount"] / safe_income).clip(0, 20)
    df["CreditRisk"]           = (1 - df["CreditScore"] / 850).clip(0, 1)
    df["DebtRisk"]             = (df["DTIRatio"] / 100).clip(0, 1)
    df["MonthlyPaymentBurden"] = ((df["LoanAmount"] / safe_loanterm) * 12 / safe_income).clip(0, 10)

    return df


ENGINEERED = ["LoanToIncome", "CreditRisk", "DebtRisk", "MonthlyPaymentBurden"]


# ── Step 3: One-hot encode categoricals ──────────────────────────────────────
def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    def _ohe(col, vals):
        for v in vals:
            df[f"{col}_{v}"] = (df[col] == v).astype(int)
        df.drop(col, axis=1, inplace=True)

    _ohe("Education",     EDUCATION_VALS)
    _ohe("EmploymentType",EMPLOYMENT_VALS)
    _ohe("MaritalStatus", MARITAL_VALS)
    _ohe("LoanPurpose",   PURPOSE_VALS)

    return df


def build_feature_list() -> list:
    """Canonical ordered feature list (must match at train AND inference time)."""
    base = list(NUMERIC_COLS) + ENGINEERED
    cats = (
        [f"Education_{v}"     for v in EDUCATION_VALS] +
        [f"EmploymentType_{v}" for v in EMPLOYMENT_VALS] +
        [f"MaritalStatus_{v}" for v in MARITAL_VALS] +
        [f"LoanPurpose_{v}"   for v in PURPOSE_VALS]
    )
    return base + cats  # 28 total features


# ── Full pipeline ──────────────────────────────────────────────────────────────
def prepare(df: pd.DataFrame, scaler=None, fit_scaler: bool = True):
    """
    Returns (X_array, y_array, scaler, feature_names).
    Pass fit_scaler=False + scaler=<fitted> for test/inference.
    """
    df = handle_missing(df)
    df = add_features(df)
    df = encode_categoricals(df)

    feat_names = build_feature_list()
    # Ensure all expected columns exist (fill missing OHE cols with 0)
    for col in feat_names:
        if col not in df.columns:
            df[col] = 0

    X = df[feat_names].values.astype(float)
    y = df[TARGET].values.astype(int) if TARGET in df.columns else None

    if fit_scaler:
        scaler = StandardScaler()
        X = scaler.fit_transform(X)
    else:
        X = scaler.transform(X)

    return X, y, scaler, feat_names


# ── Single-record inference helper ────────────────────────────────────────────
def prepare_single(record: dict, scaler, feat_names: list) -> np.ndarray:
    row = dict(record)
    safe_income   = max(row.get("Income", 1), 1)
    safe_loanterm = max(row.get("LoanTerm", 36), 1)

    row["LoanToIncome"]         = min(row.get("LoanAmount", 0) / safe_income, 20)
    row["CreditRisk"]           = max(0, min(1, 1 - row.get("CreditScore", 700) / 850))
    row["DebtRisk"]             = max(0, min(1, row.get("DTIRatio", 0) / 100))
    row["MonthlyPaymentBurden"] = min((row.get("LoanAmount", 0) / safe_loanterm) * 12 / safe_income, 10)

    # OHE
    for v in EDUCATION_VALS:
        row[f"Education_{v}"]      = 1 if row.get("Education") == v else 0
    for v in EMPLOYMENT_VALS:
        row[f"EmploymentType_{v}"] = 1 if row.get("EmploymentType") == v else 0
    for v in MARITAL_VALS:
        row[f"MaritalStatus_{v}"]  = 1 if row.get("MaritalStatus") == v else 0
    for v in PURPOSE_VALS:
        row[f"LoanPurpose_{v}"]    = 1 if row.get("LoanPurpose") == v else 0

    vec = np.array([[row.get(f, 0) for f in feat_names]], dtype=float)
    return scaler.transform(vec)
