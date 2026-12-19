import os
from pathlib import Path

DATA_DIR = Path("data/processed")
EVAL_PATH = Path("eval/eval_cases.jsonl")
RUNS_DIR = Path("artifacts/runs")
REPORTS_DIR = Path("artifacts/reports")
PUBLISHED_DIR = Path("artifacts/published")

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
MLFLOW_EXPERIMENT_NAME = "credit-risk-scoring"
MLFLOW_MODEL_NAME = "credit-risk-classifier"

EVAL_VERSION = "v1.0"
RANDOM_SEED = 42

NUM_FEATURES = ["duration", "credit_amount", "age"]
CAT_FEATURES = [
    "checking_status",
    "credit_history",
    "savings_status",
    "employment",
    "housing",
]
ALL_FEATURES = NUM_FEATURES + CAT_FEATURES

# Пороги Quality Gate (зафиксированы в eval/rubric.md)
THRESHOLDS = {
    "test_f1_macro": 0.65,
    "test_recall_high_risk": 0.55,
    "eval_f1_macro": 0.70,
    "invalid_rejected_rate": 1.0,
}

MODEL_VARIANTS = {
    "baseline": {
        "feature_version": "v1_numeric_only",
        "use_categorical": False,
        "params": {
            "C": 1.0,
            "class_weight": None,
            "max_iter": 1000,
            "random_state": RANDOM_SEED,
        },
        "description": "Baseline: LogisticRegression only on 3 numeric features without class balancing",
    },
    "candidate": {
        "feature_version": "v2_full_8features_balanced",
        "use_categorical": True,
        "params": {
            "C": 0.5,
            "class_weight": "balanced",
            "max_iter": 1000,
            "random_state": RANDOM_SEED,
        },
        "description": "Candidate: LogisticRegression with OHE + StandardScaler + class_weight=balanced",
    },
}