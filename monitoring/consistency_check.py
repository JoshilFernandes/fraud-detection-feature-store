"""
Compares feature values served from the ONLINE store (Redis, what /predict
actually uses) against the OFFLINE store (what the model was trained on) for
a sample of users, at the same point in time.

This is the check that catches "silent" feature pipeline bugs: e.g. the
stream processor computing txn_count_1h differently than the batch job that
built the training set. Run it as a scheduled job (cron / Airflow) against
production and alert if drift exceeds a threshold.

Run:
    python monitoring/consistency_check.py
"""
import sys
from pathlib import Path

import pandas as pd
from feast import FeatureStore

REPO_ROOT = Path(__file__).parent.parent
FEATURE_REPO = REPO_ROOT / "feature_repo"
FEATURES = [
    "user_transaction_features:avg_amount_7d",
    "user_transaction_features:txn_count_1h",
    "user_transaction_features:max_amount_30d",
    "user_transaction_features:seconds_since_last_txn",
]
DRIFT_THRESHOLD_PCT = 15.0  # flag if online vs offline differ by more than this


def main(sample_users=None):
    store = FeatureStore(repo_path=str(FEATURE_REPO))

    if sample_users is None:
        labels = pd.read_parquet(REPO_ROOT / "data" / "labels.parquet")
        sample_users = labels["user_id"].drop_duplicates().sample(
            n=min(25, labels["user_id"].nunique()), random_state=1
        ).tolist()

    online = store.get_online_features(
        features=FEATURES,
        entity_rows=[{"user_id": u} for u in sample_users],
    ).to_df().set_index("user_id")

    entity_df = pd.DataFrame({"user_id": sample_users, "event_timestamp": pd.Timestamp.now(tz="UTC")})
    offline = store.get_historical_features(entity_df=entity_df, features=FEATURES).to_df().set_index("user_id")

    report_rows = []
    for user_id in sample_users:
        if user_id not in online.index or user_id not in offline.index:
            continue
        for col in ["avg_amount_7d", "txn_count_1h", "max_amount_30d", "seconds_since_last_txn"]:
            online_val = online.loc[user_id, col]
            offline_val = offline.loc[user_id, col]
            if pd.isna(online_val) or pd.isna(offline_val):
                continue
            denom = max(abs(offline_val), 1e-6)
            pct_diff = abs(online_val - offline_val) / denom * 100
            report_rows.append({
                "user_id": user_id, "feature": col,
                "online": online_val, "offline": offline_val,
                "pct_diff": round(pct_diff, 2),
                "drift_flag": pct_diff > DRIFT_THRESHOLD_PCT,
            })

    report = pd.DataFrame(report_rows)
    if report.empty:
        print("No comparable rows found — is the online store materialized?")
        return 0

    flagged = report[report["drift_flag"]]
    print(report.to_string(index=False))
    print(f"\n{len(flagged)}/{len(report)} feature comparisons exceeded {DRIFT_THRESHOLD_PCT}% drift threshold.")

    return 1 if not flagged.empty else 0


if __name__ == "__main__":
    sys.exit(main())
