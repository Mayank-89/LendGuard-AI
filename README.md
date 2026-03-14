# 🛡️ LendGuard AI v2
### Fintech-grade Loan Default Prediction System

> An ensemble machine learning system with a modern scrolling website UI —  
> think Linear.app meets fintech risk intelligence.

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Flask-2.3+-black.svg)](https://flask.palletsprojects.com/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-orange.svg)](https://scikit-learn.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## 🌐 Live Demo

The project ships a **fully self-contained** dark-theme website at `website/index.html`.  
Open it directly in any browser — no server required.

After running `python src/train.py`, the site auto-updates with your real model results.

---

## 📂 Project Structure

```
LendGuard_AI_v2/
├── data/
│   ├── Loan_default.csv          ← Training dataset (place here or auto-generated)
│   └── generate_data.py          ← Synthetic data generator (10,000 rows)
│
├── src/
│   ├── pipeline.py               ← Preprocessing + Feature Engineering module
│   └── train.py                  ← Full ML pipeline → saves model + updates website
│
├── models/
│   ├── lendguard_v2.pkl          ← Trained best model bundle (after train.py)
│   └── model_metrics.json        ← All metrics, ROC data, feature importances
│
├── website/
│   └── index.html                ← Complete self-contained website (opens as file)
│
├── api/
│   └── app.py                    ← Flask REST API for POST /predict
│
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Prepare dataset
Either place your own `Loan_default.csv` in the `data/` folder, or generate synthetic data:
```bash
python data/generate_data.py
```

### 3. Train the ML pipeline
```bash
python src/train.py
```
This will:
- Load and preprocess the dataset
- Engineer 4 financial risk features
- Apply SMOTE oversampling
- Train 4 models + ensemble
- Evaluate all models
- Save `models/lendguard_v2.pkl` and `models/model_metrics.json`
- **Inject real model data into `website/index.html`**

### 4. Open the website
```bash
# Simply open in browser
open website/index.html     # macOS
start website/index.html    # Windows
xdg-open website/index.html # Linux

# Or serve with Python for best performance
python -m http.server 8080 --directory website
# Then visit http://localhost:8080
```

### 5. (Optional) Run Flask API
```bash
python api/app.py
# API running at http://localhost:5000
```

---

## 📊 Dataset Schema

| Column | Type | Description |
|---|---|---|
| `Age` | int | Borrower age (21–70) |
| `Income` | float | Annual income ($) |
| `LoanAmount` | float | Requested loan amount ($) |
| `CreditScore` | int | FICO credit score (300–850) |
| `MonthsEmployed` | int | Months at current employer |
| `NumCreditLines` | int | Open credit lines |
| `InterestRate` | float | Loan interest rate (%) |
| `LoanTerm` | int | Loan duration in months |
| `DTIRatio` | float | Debt-to-income ratio (%) |
| `Education` | str | High School / Bachelor's / Master's / PhD |
| `EmploymentType` | str | Full-time / Part-time / Self-employed / Unemployed |
| `MaritalStatus` | str | Single / Married / Divorced |
| `HasMortgage` | int | 0 or 1 |
| `HasDependents` | int | 0 or 1 |
| `LoanPurpose` | str | Auto / Business / Education / Home / Other |
| `HasCoSigner` | int | 0 or 1 |
| **`Default`** | **int** | **Target: 0 = No Default, 1 = Default** |

---

## ⚙️ ML Pipeline Details

### Feature Engineering (4 computed features)

| Feature | Formula | Interpretation |
|---|---|---|
| **LoanToIncome** | `LoanAmount / Income` | Debt burden relative to earnings |
| **CreditRisk** | `1 − (CreditScore / 850)` | Inverted credit quality |
| **DebtRisk** | `DTIRatio / 100` | Normalised DTI |
| **MonthlyPaymentBurden** | `(LoanAmount / LoanTerm) × 12 / Income` | Annual repayment fraction |

### Class Imbalance: SMOTE
```python
from imblearn.over_sampling import SMOTE
X_res, y_res = SMOTE(random_state=42).fit_resample(X_train, y_train)
```

### Models Trained

| Model | Key Hyperparameters |
|---|---|
| Logistic Regression | C=0.5, max_iter=2000 |
| Decision Tree | max_depth=8, min_samples_leaf=8 |
| Random Forest | n_estimators=300, max_depth=10 |
| Gradient Boosting | n_estimators=250, lr=0.07, max_depth=5 |
| **Ensemble** | VotingClassifier (soft), all 4 above |

### Threshold: 0.35
```python
# More conservative than default 0.50
# Flags borderline borrowers as risky → reduces false approvals
risk = "HIGH" if probability >= 0.35 else "LOW"
```

### Risk Score Categories
```
0  – 35  →  ✅ Low Risk
35 – 65  →  ⚠️ Medium Risk
65 – 100 →  🔴 High Risk
```

---

## 🌐 Website Sections

| Section | Description |
|---|---|
| **Hero** | Animated stats, gradient orbs, floating risk card |
| **How It Works** | 4-step pipeline cards + architecture flow diagram |
| **Model Performance** | Metrics table + accuracy/ROC-AUC bar chart + ROC curves |
| **Feature Importance** | Ranked bar list + Chart.js horizontal chart + engineered feature formulas |
| **Live Demo** | Real-time LR prediction in browser → gauge + contributions |

---

## 🔌 API Reference

### POST `/predict`
```json
{
  "LoanAmount": 15000,
  "Income": 60000,
  "CreditScore": 640,
  "DTIRatio": 28,
  "InterestRate": 14.5,
  "LoanTerm": 36,
  "Education": "Bachelor's",
  "EmploymentType": "Full-time"
}
```
Response:
```json
{
  "probability": 0.512,
  "risk_score": 51,
  "risk_label": "Medium Risk",
  "decision": "DECLINE",
  "threshold": 0.35
}
```

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| ML | scikit-learn, imbalanced-learn |
| Data | pandas, numpy |
| Persistence | joblib |
| Website | Pure HTML/CSS/JavaScript |
| Charts | Chart.js (CDN) |
| API | Flask |

---

*LendGuard AI v2 — Built as a fintech AI product demo.*
