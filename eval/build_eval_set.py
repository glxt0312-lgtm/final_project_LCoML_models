import hashlib
import json
from pathlib import Path

import pandas as pd

TEST_PATH = Path("data/processed/test.csv")
EVAL_PATH = Path("eval/eval_cases.jsonl")
FEATURE_COLS = [
    "checking_status",
    "duration",
    "credit_history",
    "credit_amount",
    "savings_status",
    "employment",
    "age",
    "housing",
]


def pick_rows(df: pd.DataFrame, mask: pd.Series, n: int, used_idx: set) -> pd.DataFrame:
    pool = df.loc[mask & ~df.index.isin(used_idx)]
    picked = pool.head(n)
    if len(picked) < n:
        fallback = df.loc[~df.index.isin(used_idx | set(picked.index))].head(n - len(picked))
        picked = pd.concat([picked, fallback])
    used_idx.update(picked.index.tolist())
    return picked


def main() -> None:
    test_df = pd.read_csv(TEST_PATH)
    used_idx: set[int] = set()

    normal_low = pick_rows(
        test_df,
        (test_df["target"] == 0)
        & test_df["checking_status"].isin(["no checking", ">=200"])
        & (test_df["duration"] <= 24),
        n=5,
        used_idx=used_idx,
    )
    normal_high = pick_rows(
        test_df,
        (test_df["target"] == 1)
        & test_df["checking_status"].isin(["<0", "0<=X<200"])
        & (test_df["duration"] >= 18),
        n=5,
        used_idx=used_idx,
    )
    edge_low = pick_rows(
        test_df,
        (test_df["target"] == 0)
        & ((test_df["checking_status"] == "<0") | (test_df["duration"] >= 36)),
        n=2,
        used_idx=used_idx,
    )
    edge_high = pick_rows(
        test_df,
        (test_df["target"] == 1)
        & (test_df["checking_status"].isin(["no checking", ">=200"]) | (test_df["duration"] <= 15)),
        n=2,
        used_idx=used_idx,
    )

    cases: list[dict] = []
    groups = [
        ("normal", normal_low, "Типовая надежная заявка (low_risk)"),
        ("normal", normal_high, "Типовая рискованная заявка (high_risk)"),
        ("edge", edge_low, "Пограничный кейс: рискованные признаки, но фактический исход low_risk"),
        ("edge", edge_high, "Пограничный кейс: благополучные признаки, но фактический исход high_risk"),
    ]

    case_num = 1
    for category, subset, note in groups:
        for _, row in subset.iterrows():
            payload = {
                col: (int(row[col]) if col in {"duration", "credit_amount", "age"} else str(row[col]))
                for col in FEATURE_COLS
            }
            cases.append(
                {
                    "id": f"case_{case_num:02d}",
                    "eval_version": "v1.0",
                    "category": category,
                    "input": payload,
                    "expected_status": "ok",
                    "expected_label": int(row["target"]),
                    "note": note,
                }
            )
            case_num += 1

    invalid_cases = [
        {
            "id": "case_15",
            "eval_version": "v1.0",
            "category": "invalid",
            "input": {
                "checking_status": "<0",
                "duration": 12,
                "credit_history": "existing paid",
                "credit_amount": 1500,
                "savings_status": "<100",
                "employment": "1<=X<4",
                "age": -5,
                "housing": "own",
            },
            "expected_status": "validation_error",
            "expected_label": None,
            "note": "Невалидный возраст (отрицательное значение)",
        },
        {
            "id": "case_16",
            "eval_version": "v1.0",
            "category": "invalid",
            "input": {
                "checking_status": "no checking",
                "duration": 24,
                "credit_history": "existing paid",
                "credit_amount": 0,
                "savings_status": "<100",
                "employment": "1<=X<4",
                "age": 30,
                "housing": "rent",
            },
            "expected_status": "validation_error",
            "expected_label": None,
            "note": "Нулевая сумма кредита",
        },
        {
            "id": "case_17",
            "eval_version": "v1.0",
            "category": "invalid",
            "input": {
                "checking_status": "'; DROP TABLE applications; --",
                "duration": 18,
                "credit_history": "existing paid",
                "credit_amount": 2500,
                "savings_status": "<100",
                "employment": "1<=X<4",
                "age": 35,
                "housing": "own",
            },
            "expected_status": "validation_error",
            "expected_label": None,
            "note": "Тест безопасности: SQL-инъекция / недопустимая категория",
        },
        {
            "id": "case_18",
            "eval_version": "v1.0",
            "category": "invalid",
            "input": {
                "checking_status": "<0",
                "duration": 12,
            },
            "expected_status": "validation_error",
            "expected_label": None,
            "note": "Неполный запрос (отсутствуют обязательные поля)",
        },
    ]
    cases.extend(invalid_cases)

    EVAL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with EVAL_PATH.open("w", encoding="utf-8") as f:
        for item in cases:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    digest = hashlib.sha256(EVAL_PATH.read_bytes()).hexdigest()
    print(f"[eval] Saved {len(cases)} cases to {EVAL_PATH}")
    print(f"[eval] SHA-256: {digest}")


if __name__ == "__main__":
    main()