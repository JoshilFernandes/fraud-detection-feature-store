"""
Generates synthetic historical transaction data for:
  1. Feast offline feature source (user-level rolling aggregates)
  2. Model training labels (fraud / not fraud)

Run:
    python data/generate_historical_data.py
"""
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path

RNG = np.random.default_rng(42)
OUT_DIR = Path(__file__).parent
N_USERS = 500
N_TRANSACTIONS = 60_000
START = datetime(2026, 1, 1)


def generate_transactions() -> pd.DataFrame:
    user_ids = RNG.integers(1, N_USERS + 1, size=N_TRANSACTIONS)
    # each user has a "normal" spending profile
    user_base_amount = {u: RNG.gamma(2.0, 40.0) for u in range(1, N_USERS + 1)}

    timestamps = [
        START + timedelta(minutes=int(m))
        for m in np.sort(RNG.integers(0, 60 * 24 * 120, size=N_TRANSACTIONS))  # 120 days
    ]

    amounts = np.array([
        max(1.0, RNG.normal(user_base_amount[u], user_base_amount[u] * 0.4))
        for u in user_ids
    ])

    merchant_categories = RNG.choice(
        ["grocery", "electronics", "travel", "gambling", "crypto", "utilities", "restaurant"],
        size=N_TRANSACTIONS,
        p=[0.30, 0.15, 0.10, 0.05, 0.05, 0.20, 0.15],
    )
    # riskier categories get higher base fraud probability
    category_risk = {
        "grocery": 0.001, "electronics": 0.01, "travel": 0.02,
        "gambling": 0.08, "crypto": 0.12, "utilities": 0.001, "restaurant": 0.003,
    }

    df = pd.DataFrame({
        "user_id": user_ids,
        "transaction_id": np.arange(N_TRANSACTIONS),
        "event_timestamp": timestamps,
        "amount": amounts.round(2),
        "merchant_category": merchant_categories,
    })

    # Fraud label: unusually large amount for that user + risky category + randomness
    df["amount_zscore"] = df.groupby("user_id")["amount"].transform(
        lambda s: (s - s.mean()) / (s.std() + 1e-6)
    )
    base_risk = df["merchant_category"].map(category_risk)
    fraud_prob = np.clip(
        base_risk + (df["amount_zscore"] > 2.5).astype(float) * 0.35 + RNG.normal(0, 0.01, N_TRANSACTIONS),
        0, 1,
    )
    df["is_fraud"] = (RNG.random(N_TRANSACTIONS) < fraud_prob).astype(int)
    df = df.drop(columns=["amount_zscore"])
    return df.sort_values("event_timestamp").reset_index(drop=True)


def build_user_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Point-in-time correct rolling features per user, recomputed as of each
    transaction's timestamp — this is the table Feast will serve both
    offline (for training) and online (for serving) from the same logic.
    """
    df = df.sort_values(["user_id", "event_timestamp"]).copy()
    feats = []
    for user_id, g in df.groupby("user_id", sort=False):
        g = g.set_index("event_timestamp")
        avg_amount_7d = g["amount"].rolling("7D").mean()
        txn_count_1h = g["amount"].rolling("1h").count()
        max_amount_30d = g["amount"].rolling("30D").max()
        time_since_last = g.index.to_series().diff().dt.total_seconds().fillna(999_999)

        out = pd.DataFrame({
            "user_id": user_id,
            "event_timestamp": g.index,
            "avg_amount_7d": avg_amount_7d.values,
            "txn_count_1h": txn_count_1h.values,
            "max_amount_30d": max_amount_30d.values,
            "seconds_since_last_txn": time_since_last.values,
        })
        feats.append(out)
    feat_df = pd.concat(feats, ignore_index=True)
    return feat_df


if __name__ == "__main__":
    txns = generate_transactions()
    txns.to_parquet(OUT_DIR / "transactions.parquet", index=False)
    print(f"Wrote {len(txns):,} transactions -> transactions.parquet")

    features = build_user_rolling_features(txns)
    # Feast requires a `created` timestamp column for the offline source
    features["created"] = datetime.now()
    features.to_parquet(OUT_DIR / "user_transaction_features.parquet", index=False)
    print(f"Wrote {len(features):,} rolling-feature rows -> user_transaction_features.parquet")

    labels = txns[["user_id", "transaction_id", "event_timestamp", "is_fraud", "amount"]]
    labels.to_parquet(OUT_DIR / "labels.parquet", index=False)
    print(f"Wrote {len(labels):,} labels -> labels.parquet")
