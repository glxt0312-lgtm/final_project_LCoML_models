import hashlib
import json
from pathlib import Path

import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

RAW_PATH = Path("data/raw/german_credit.csv")
PROCESSED_DIR = Path("data/processed")

NUM_FEATURES = ["duration", "credit_amount", "age"]
CAT_FEATURES = [
    "checking_status",
    "credit_history",
    "savings_status",
    "employment",
    "housing",
]
SELECTED_FEATURES = NUM_FEATURES + CAT_FEATURES
TARGET_COL = "target"
RANDOM_SEED = 42
TEST_SIZE = 0.2


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_or_download_raw(raw_path: Path = RAW_PATH) -> pd.DataFrame:
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    if raw_path.exists():
        print(f"[prepare] Loading existing raw dataset: {raw_path}")
        return pd.read_csv(raw_path)

    print("[prepare] Downloading 'credit-g' (v1) from OpenML...")
    df = fetch_openml("credit-g", version=1, as_frame=True, parser="auto").frame
    df.to_csv(raw_path, index=False)
    print(f"[prepare] Saved raw dataset to {raw_path} ({len(df)} rows)")
    return df


def prepare_data(
    raw_path: Path = RAW_PATH,
    out_dir: Path = PROCESSED_DIR,
    seed: int = RANDOM_SEED,
    test_size: float = TEST_SIZE,
) -> dict:
    df = load_or_download_raw(raw_path)

    clean = df[SELECTED_FEATURES].copy()
    for col in NUM_FEATURES:
        clean[col] = pd.to_numeric(clean[col], errors="raise").astype(int)
    for col in CAT_FEATURES:
        clean[col] = clean[col].astype(str).str.strip()

    # 1 = high_risk ("bad"), 0 = low_risk ("good")
    clean[TARGET_COL] = (df["class"].astype(str).str.strip() == "bad").astype(int)

    train_df, test_df = train_test_split(
        clean,
        test_size=test_size,
        random_state=seed,
        stratify=clean[TARGET_COL],
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "train.csv"
    test_path = out_dir / "test.csv"
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    manifest = {
        "dataset": "openml:credit-g:v1",
        "seed": seed,
        "test_size": test_size,
        "features": SELECTED_FEATURES,
        "target_mapping": {"0": "low_risk (good)", "1": "high_risk (bad)"},
        "rows": {
            "raw": len(df),
            "train": len(train_df),
            "test": len(test_df),
        },
        "high_risk_rate": {
            "train": round(float(train_df[TARGET_COL].mean()), 4),
            "test": round(float(test_df[TARGET_COL].mean()), 4),
        },
        "sha256": {
            "raw": sha256_file(raw_path),
            "train": sha256_file(train_path),
            "test": sha256_file(test_path),
        },
    }

    manifest_path = out_dir / "data_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[prepare] Done. Train: {len(train_df)}, Test: {len(test_df)}")
    print(f"[prepare] Manifest written to {manifest_path}")
    return manifest


if __name__ == "__main__":
    prepare_data()