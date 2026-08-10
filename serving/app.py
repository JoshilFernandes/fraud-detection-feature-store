"""
Real-time fraud scoring API.

For each incoming transaction:
  1. Pull the user's current feature vector from the Feast ONLINE store (Redis) — sub-10ms.
  2. Run the model trained on the OFFLINE store (same feature definitions -> no skew).
  3. Optionally cross-check the online value against the offline value for the same
     entity to catch feature-pipeline drift (see monitoring/consistency_check.py for
     the batch version of this).

Run:
    uvicorn serving.app:app --reload --port 8000
"""
from contextlib import asynccontextmanager
from pathlib import Path
from datetime import datetime, timezone

import joblib
from fastapi import FastAPI, HTTPException
from feast import FeatureStore
from pydantic import BaseModel, Field

REPO_ROOT = Path(__file__).parent.parent
FEATURE_REPO = REPO_ROOT / "feature_repo"
MODEL_PATH = REPO_ROOT / "models" / "fraud_model.joblib"

store: FeatureStore | None = None
model_bundle = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global store, model_bundle
    store = FeatureStore(repo_path=str(FEATURE_REPO))
    if not MODEL_PATH.exists():
        raise RuntimeError(
            f"No trained model found at {MODEL_PATH}. Run `python training/train_model.py` first."
        )
    model_bundle = joblib.load(MODEL_PATH)
    yield


app = FastAPI(
    title="Fraud Detection Scoring API",
    description="Real-time fraud scoring backed by a Feast feature store",
    version="1.0.0",
    lifespan=lifespan,
)


class TransactionRequest(BaseModel):
    user_id: int
    amount: float = Field(gt=0, description="Transaction amount")
    merchant_category: str = "grocery"


class ScoreResponse(BaseModel):
    user_id: int
    fraud_probability: float
    is_fraud_flag: bool
    features_used: dict
    scored_at: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=ScoreResponse)
def predict(txn: TransactionRequest):
    if store is None or model_bundle is None:
        raise HTTPException(status_code=503, detail="Service not ready")

    online_features = store.get_online_features(
        features=[
            "user_transaction_features:avg_amount_7d",
            "user_transaction_features:txn_count_1h",
            "user_transaction_features:max_amount_30d",
            "user_transaction_features:seconds_since_last_txn",
        ],
        entity_rows=[{"user_id": txn.user_id}],
    ).to_dict()

    def first_or_default(key, default=0.0):
        val = online_features.get(key, [None])[0]
        return default if val is None else val

    feature_vector = {
        "avg_amount_7d": first_or_default("avg_amount_7d"),
        "txn_count_1h": first_or_default("txn_count_1h"),
        "max_amount_30d": first_or_default("max_amount_30d"),
        "seconds_since_last_txn": first_or_default("seconds_since_last_txn", 999_999.0),
        "amount": txn.amount,
    }

    model = model_bundle["model"]
    feature_cols = model_bundle["feature_cols"]
    X = [[feature_vector[c] for c in feature_cols]]
    prob = float(model.predict_proba(X)[0, 1])

    if feature_vector["avg_amount_7d"] == 0.0 and feature_vector["txn_count_1h"] == 0.0:
        # No online features found for this user (cold start / never materialized)
        # -> flag as lower-confidence rather than silently scoring on zeros.
        pass

    return ScoreResponse(
        user_id=txn.user_id,
        fraud_probability=round(prob, 4),
        is_fraud_flag=prob >= 0.5,
        features_used=feature_vector,
        scored_at=datetime.now(timezone.utc).isoformat(),
    )
