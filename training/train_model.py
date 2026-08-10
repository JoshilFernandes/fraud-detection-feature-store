"""
Pulls point-in-time-correct historical features from Feast's offline store,
joins with fraud labels, and trains an XGBoost classifier.

Because this reads from the *same* feature view that serving reads from
online, there is no train/serve skew by construction.

Run:
    python training/train_model.py
"""
import sys
from pathlib import Path

import joblib
import pandas as pd
from feast import FeatureStore
from sklearn.metrics import average_precision_score, roc_auc_score, classification_report
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

REPO_ROOT = Path(__file__).parent.parent
FEATURE_REPO = REPO_ROOT / "feature_repo"
MODELS_DIR = REPO_ROOT / "models"
MODELS_DIR.mkdir(exist_ok=True)


def main():
    store = FeatureStore(repo_path=str(FEATURE_REPO))

    labels = pd.read_parquet(REPO_ROOT / "data" / "labels.parquet")
    # entity_df must have the join key + the timestamp to fetch features "as of"
    entity_df = labels[["user_id", "event_timestamp"]].copy()

    print(f"Fetching point-in-time features for {len(entity_df):,} rows from Feast offline store...")
    training_df = store.get_historical_features(
        entity_df=entity_df,
        features=[
            "user_transaction_features:avg_amount_7d",
            "user_transaction_features:txn_count_1h",
            "user_transaction_features:max_amount_30d",
            "user_transaction_features:seconds_since_last_txn",
        ],
    ).to_df()

    # Feast returns tz-aware timestamps; normalize both sides before merging
    training_df["event_timestamp"] = pd.to_datetime(training_df["event_timestamp"], utc=True)
    labels["event_timestamp"] = pd.to_datetime(labels["event_timestamp"], utc=True)
    df = training_df.merge(labels, on=["user_id", "event_timestamp"])
    feature_cols = ["avg_amount_7d", "txn_count_1h", "max_amount_30d", "seconds_since_last_txn", "amount"]
    df[feature_cols] = df[feature_cols].fillna(0)

    X = df[feature_cols]
    y = df["is_fraud"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = XGBClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.05,
        scale_pos_weight=(y_train == 0).sum() / max((y_train == 1).sum(), 1),
        eval_metric="aucpr",
        random_state=42,
    )
    model.fit(X_train, y_train)

    probs = model.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.5).astype(int)

    print("\n--- Evaluation ---")
    print(f"ROC-AUC:        {roc_auc_score(y_test, probs):.4f}")
    print(f"PR-AUC:         {average_precision_score(y_test, probs):.4f}")
    print(classification_report(y_test, preds, digits=3))

    model_path = MODELS_DIR / "fraud_model.joblib"
    joblib.dump({"model": model, "feature_cols": feature_cols}, model_path)
    print(f"Saved model -> {model_path}")


if __name__ == "__main__":
    sys.exit(main())
