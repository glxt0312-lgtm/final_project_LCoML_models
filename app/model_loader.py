import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from app.schemas import CreditApplication


class ModelService:
    def __init__(self, model: Any, metadata: dict[str, Any]):
        self.model = model
        self.metadata = metadata

    @classmethod
    def from_files(cls, model_path: Path, metadata_path: Path) -> "ModelService":
        if not model_path.exists():
            raise FileNotFoundError(f"Model artifact not found: {model_path}")
        if not metadata_path.exists():
            raise FileNotFoundError(f"Model metadata not found: {metadata_path}")

        model = joblib.load(model_path)
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        return cls(model=model, metadata=metadata)

    @property
    def version(self) -> str:
        return str(self.metadata.get("release_version", "unknown"))

    def predict(self, application: CreditApplication) -> tuple[int, float]:
        row_df = pd.DataFrame([application.model_dump()])
        pred_class = int(self.model.predict(row_df)[0])
        high_risk_prob = round(float(self.model.predict_proba(row_df)[0][1]), 4)
        return pred_class, high_risk_prob