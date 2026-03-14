"""
generate_data.py  —  Synthetic Loan Default Dataset Generator
Generates 10,000 rows matching the Loan_default.csv schema.
Run: python data/generate_data.py
"""
import numpy as np
import pandas as pd

np.random.seed(42)
N = 10_000

# ── Categorical pools ──────────────────────────────────────────────────────────
EDUCATION        = ["High School", "Bachelor's", "Master's", "PhD"]
EMPLOYMENT_TYPE  = ["Full-time", "Part-time", "Self-employed", "Unemployed"]
MARITAL_STATUS   = ["Single", "Married", "Divorced"]
LOAN_PURPOSE     = ["Auto", "Business", "Education", "Home", "Other"]

edu_p   = [0.30, 0.40, 0.20, 0.10]
emp_p   = [0.60, 0.15, 0.18, 0.07]
mar_p   = [0.35, 0.50, 0.15]
purp_p  = [0.20, 0.18, 0.17, 0.25, 0.20]

# ── Numeric features ───────────────────────────────────────────────────────────
age          = np.clip(np.random.normal(38, 10, N).astype(int), 21, 70)
income       = np.clip(np.random.lognormal(10.9, 0.65, N), 18000, 400000).round(2)
loan_amount  = np.clip(np.random.lognormal(9.8, 0.8, N), 1000, 50000).astype(int)
credit_score = np.clip(np.random.normal(660, 90, N).astype(int), 300, 850)
months_emp   = np.clip(np.random.exponential(50, N).astype(int), 0, 480)
num_credit   = np.clip(np.random.normal(4, 2, N).astype(int), 1, 15)
interest     = np.clip(np.random.normal(13, 4.5, N), 3.5, 30.0).round(2)
loan_term    = np.random.choice([12, 24, 36, 48, 60], N, p=[0.08, 0.15, 0.35, 0.20, 0.22])
dti          = np.clip(np.random.normal(20, 9, N), 0, 55).round(2)
has_mortgage = np.random.binomial(1, 0.42, N)
has_deps     = np.random.binomial(1, 0.45, N)
has_cosigner = np.random.binomial(1, 0.22, N)
education    = np.random.choice(EDUCATION,       N, p=edu_p)
emp_type     = np.random.choice(EMPLOYMENT_TYPE, N, p=emp_p)
marital      = np.random.choice(MARITAL_STATUS,  N, p=mar_p)
purpose      = np.random.choice(LOAN_PURPOSE,    N, p=purp_p)

# ── Realistic default probability ─────────────────────────────────────────────
edu_risk    = {"High School": 0.06, "Bachelor's": 0.02, "Master's": 0.01, "PhD": 0.00}
emp_risk    = {"Full-time": 0.00, "Part-time": 0.04, "Self-employed": 0.03, "Unemployed": 0.12}
purp_risk   = {"Auto": 0.01, "Business": 0.05, "Education": 0.01, "Home": 0.00, "Other": 0.03}

base_prob = (
    0.04
    + 0.28 * (1 - credit_score / 850)
    + 0.18 * (dti / 55)
    + 0.14 * (loan_amount / income).clip(0, 10) / 10
    + 0.10 * (interest / 30)
    + 0.06 * (1 - np.clip(months_emp / 120, 0, 1))
    + np.array([edu_risk[e]   for e in education])
    + np.array([emp_risk[e]   for e in emp_type])
    + np.array([purp_risk[p]  for p in purpose])
    + 0.04 * has_deps
    - 0.04 * has_cosigner
    - 0.02 * has_mortgage
    + np.random.normal(0, 0.05, N)
)
base_prob = np.clip(base_prob, 0.02, 0.96)
default   = (np.random.uniform(0, 1, N) < base_prob).astype(int)

df = pd.DataFrame({
    "Age":            age,
    "Income":         income,
    "LoanAmount":     loan_amount,
    "CreditScore":    credit_score,
    "MonthsEmployed": months_emp,
    "NumCreditLines": num_credit,
    "InterestRate":   interest,
    "LoanTerm":       loan_term,
    "DTIRatio":       dti,
    "Education":      education,
    "EmploymentType": emp_type,
    "MaritalStatus":  marital,
    "HasMortgage":    has_mortgage,
    "HasDependents":  has_deps,
    "LoanPurpose":    purpose,
    "HasCoSigner":    has_cosigner,
    "Default":        default,
})

out = "data/Loan_default.csv"
df.to_csv(out, index=False)
print(f"Saved {len(df):,} rows → {out}")
print(f"Default rate: {default.mean():.1%}  |  Non-default: {1-default.mean():.1%}")
print(df.head(3).to_string())
