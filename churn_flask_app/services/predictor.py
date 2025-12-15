import json
from pathlib import Path
from typing import Dict, Any, List

import numpy as np
import pandas as pd
import joblib
import tensorflow as tf


class ModelNotReadyError(RuntimeError):
    pass


class ChurnPredictor:
    def __init__(self, artifacts_dir: str = "artifacts"):
        self.artifacts_dir = Path(artifacts_dir)
        self.meta: Dict[str, Any] | None = None
        self.threshold: float = 0.5
        self.preprocessor = None
        self.model = None

        # Raw inputs (BalanceIsZero is engineered in code)
        self.required_raw_cols: List[str] = [
            "CreditScore",
            "Geography",
            "Gender",
            "Age",
            "Tenure",
            "Balance",
            "NumOfProducts",
            "HasCrCard",
            "IsActiveMember",
            "EstimatedSalary",
        ]

    def load(self) -> "ChurnPredictor":
        meta_path = self.artifacts_dir / "meta.json"
        model_path = self.artifacts_dir / "model.keras"
        preproc_path = self.artifacts_dir / "preprocessor.joblib"

        if not meta_path.exists():
            raise ModelNotReadyError(f"Missing artifact: {meta_path}")
        if not model_path.exists():
            raise ModelNotReadyError(f"Missing artifact: {model_path}")
        if not preproc_path.exists():
            raise ModelNotReadyError(f"Missing artifact: {preproc_path}")

        self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.threshold = float(self.meta.get("best_threshold", 0.5))

        self.preprocessor = joblib.load(preproc_path)
        self.model = tf.keras.models.load_model(model_path, compile=False)
        return self

    def _coerce_and_engineer(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()

        out["CreditScore"] = pd.to_numeric(out["CreditScore"], errors="coerce")
        out["Age"] = pd.to_numeric(out["Age"], errors="coerce")
        out["Tenure"] = pd.to_numeric(out["Tenure"], errors="coerce")
        out["Balance"] = pd.to_numeric(out["Balance"], errors="coerce")
        out["NumOfProducts"] = pd.to_numeric(out["NumOfProducts"], errors="coerce")
        out["HasCrCard"] = pd.to_numeric(out["HasCrCard"], errors="coerce")
        out["IsActiveMember"] = pd.to_numeric(out["IsActiveMember"], errors="coerce")
        out["EstimatedSalary"] = pd.to_numeric(out["EstimatedSalary"], errors="coerce")

        # Engineered feature (same logic as notebook)
        out["BalanceIsZero"] = (out["Balance"].fillna(0.0) == 0.0).astype(int)

        out["Geography"] = out["Geography"].astype(str).str.strip()
        out["Gender"] = out["Gender"].astype(str).str.strip()

        num_cols = [
            "CreditScore", "Age", "Tenure", "Balance", "NumOfProducts",
            "HasCrCard", "IsActiveMember", "EstimatedSalary", "BalanceIsZero"
        ]
        if out[num_cols].isna().any().any():
            bad = out[num_cols].isna().sum()
            bad = bad[bad > 0].to_dict()
            raise ValueError(f"Invalid numeric values in: {bad}")

        return out

    def _ensure_loaded(self):
        if self.model is None or self.preprocessor is None:
            raise ModelNotReadyError("Model/preprocessor not loaded. Call load().")

    def predict_one(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        self._ensure_loaded()

        missing = [c for c in self.required_raw_cols if c not in payload]
        if missing:
            raise ValueError(f"Missing fields: {missing}")

        df = pd.DataFrame([{c: payload[c] for c in self.required_raw_cols}])
        df = self._coerce_and_engineer(df)

        X = self.preprocessor.transform(df[self.required_raw_cols + ["BalanceIsZero"]])
        prob = float(self.model.predict(X, verbose=0).reshape(-1)[0])
        pred = int(prob >= self.threshold)

        if prob >= 0.50:
            risk = "High"
        elif prob >= 0.25:
            risk = "Medium"
        else:
            risk = "Low"

        safe_input = {k: (float(v) if isinstance(v, (np.floating, float)) else int(v) if isinstance(v, (np.integer, int)) else v)
                      for k, v in df.iloc[0].to_dict().items()}

        return {
            "probability": prob,
            "prediction": pred,
            "threshold": float(self.threshold),
            "risk_level": risk,
            "input": safe_input,
        }

    def predict_batch(self, df: pd.DataFrame) -> pd.DataFrame:
        self._ensure_loaded()

        missing = [c for c in self.required_raw_cols if c not in df.columns]
        if missing:
            raise ValueError(f"CSV missing columns: {missing}")

        work = df[self.required_raw_cols].copy()
        work = self._coerce_and_engineer(work)

        X = self.preprocessor.transform(work[self.required_raw_cols + ["BalanceIsZero"]])
        probs = self.model.predict(X, verbose=0).reshape(-1).astype(float)

        out = df.copy()
        out["churn_probability"] = probs
        out["threshold_used"] = float(self.threshold)
        out["churn_prediction"] = (probs >= float(self.threshold)).astype(int)

        def _risk(p: float) -> str:
            if p >= 0.50:
                return "High"
            if p >= 0.25:
                return "Medium"
            return "Low"

        out["risk_level"] = [ _risk(float(p)) for p in probs ]
        return out
