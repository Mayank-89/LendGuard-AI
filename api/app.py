"""
app.py  —  LendGuard AI v2  Flask REST API
Serves real-time predictions from the trained ensemble model.

Run:
    python api/app.py
    # or: flask --app api/app.py run --port 5000

Endpoints:
    POST /predict    — returns risk score + label
    GET  /health     — health check
    GET  /metrics    — model performance metrics
"""
import os, sys, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from flask import Flask, request, jsonify
import joblib
import numpy as np

try:
    from pipeline import prepare_single, build_feature_list
except ImportError:
    print("Warning: pipeline.py not found; run from project root.")

app = Flask(__name__)

# ── Load model ─────────────────────────────────────────────────────────────────
MODEL_PATH   = os.path.join(os.path.dirname(__file__), '..', 'models', 'lendguard_v2.pkl')
METRICS_PATH = os.path.join(os.path.dirname(__file__), '..', 'models', 'model_metrics.json')

bundle = None

def get_bundle():
    global bundle
    if bundle is None and os.path.exists(MODEL_PATH):
        bundle = joblib.load(MODEL_PATH)
    return bundle


# ── Routes ──────────────────────────────────────────────────────────────────────
@app.route('/health', methods=['GET'])
def health():
    b = get_bundle()
    return jsonify({'status': 'ok', 'model_loaded': b is not None})


@app.route('/metrics', methods=['GET'])
def metrics():
    if not os.path.exists(METRICS_PATH):
        return jsonify({'error': 'metrics not found — run train.py first'}), 404
    with open(METRICS_PATH) as f:
        data = json.load(f)
    return jsonify(data)


@app.route('/predict', methods=['POST'])
def predict():
    b = get_bundle()
    if b is None:
        return jsonify({'error': 'Model not found — run python src/train.py first'}), 503

    data = request.get_json(force=True, silent=True) or {}

    required = ['LoanAmount', 'Income', 'CreditScore', 'DTIRatio']
    missing  = [r for r in required if r not in data]
    if missing:
        return jsonify({'error': f'Missing fields: {missing}'}), 400

    # Set sensible defaults for optional fields
    record = {
        'Age':            data.get('Age', 35),
        'Income':         float(data['Income']),
        'LoanAmount':     float(data['LoanAmount']),
        'CreditScore':    float(data['CreditScore']),
        'MonthsEmployed': data.get('MonthsEmployed', 36),
        'NumCreditLines': data.get('NumCreditLines', 4),
        'InterestRate':   data.get('InterestRate', 13.0),
        'LoanTerm':       data.get('LoanTerm', 36),
        'DTIRatio':       float(data['DTIRatio']),
        'HasMortgage':    int(data.get('HasMortgage', 0)),
        'HasDependents':  int(data.get('HasDependents', 0)),
        'HasCoSigner':    int(data.get('HasCoSigner', 0)),
        'Education':      data.get('Education', "Bachelor's"),
        'EmploymentType': data.get('EmploymentType', 'Full-time'),
        'MaritalStatus':  data.get('MaritalStatus', 'Single'),
        'LoanPurpose':    data.get('LoanPurpose', 'Other'),
    }

    model      = b['model']
    scaler     = b['scaler']
    feat_names = b['feat_names']
    threshold  = b.get('threshold', 0.35)

    X = prepare_single(record, scaler, feat_names)
    prob = float(model.predict_proba(X)[0, 1])
    score = int(round(prob * 100))

    if prob < 0.35:   risk_label = 'Low Risk'
    elif prob < 0.65: risk_label = 'Medium Risk'
    else:             risk_label = 'High Risk'

    return jsonify({
        'probability':  round(prob, 4),
        'risk_score':   score,
        'risk_label':   risk_label,
        'decision':     'DECLINE' if prob >= threshold else 'APPROVE',
        'threshold':    threshold,
        'features_used': feat_names,
    })


if __name__ == '__main__':
    print("\n LendGuard AI v2 — API Server")
    print(" POST /predict   — risk assessment")
    print(" GET  /metrics   — model performance\n")
    app.run(host='0.0.0.0', port=5000, debug=True)
