"""
Consumes the live transaction stream from Kafka, maintains a per-user sliding
window in memory (a real deployment would use Kafka Streams / Flink for this
at scale — this in-process version keeps the reference project runnable on
a laptop), and pushes freshly computed features straight into the Feast
online store using a Push Source, so /predict always sees near-real-time
values instead of waiting on the next batch materialize.

Run (after the producer is running):
    python consumer/stream_processor.py
"""
import json
import os
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from kafka import KafkaConsumer
from feast import FeatureStore

KAFKA_BROKER = os.getenv("KAFKA_BROKER", "localhost:9092")
TOPIC = os.getenv("TRANSACTIONS_TOPIC", "transactions")
REPO_ROOT = Path(__file__).parent.parent
FEATURE_REPO = REPO_ROOT / "feature_repo"

# per-user rolling windows, kept small on purpose for the demo
WINDOWS = defaultdict(lambda: deque(maxlen=200))


def compute_features(user_id: int) -> dict:
    now = datetime.now(timezone.utc)
    window = list(WINDOWS[user_id])
    if not window:
        return None

    amounts_7d = [t["amount"] for t in window]  # demo window ~= last 200 txns for this user
    last_hour_cutoff = now.timestamp() - 3600
    txn_count_1h = sum(1 for t in window if t["ts"] >= last_hour_cutoff)
    last_ts = max(t["ts"] for t in window)

    return {
        "user_id": user_id,
        "event_timestamp": now,
        "created": now,
        "avg_amount_7d": sum(amounts_7d) / len(amounts_7d),
        "txn_count_1h": txn_count_1h,
        "max_amount_30d": max(amounts_7d),
        "seconds_since_last_txn": now.timestamp() - last_ts,
    }


def main():
    store = FeatureStore(repo_path=str(FEATURE_REPO))
    consumer = KafkaConsumer(
        TOPIC,
        bootstrap_servers=KAFKA_BROKER,
        value_deserializer=lambda v: json.loads(v.decode("utf-8")),
        auto_offset_reset="latest",
        group_id="fraud-feature-processor",
    )
    print(f"Listening on topic '{TOPIC}'. Writing features to Feast online store...")

    for msg in consumer:
        txn = msg.value
        user_id = txn["user_id"]
        WINDOWS[user_id].append({"amount": txn["amount"], "ts": datetime.now(timezone.utc).timestamp()})

        feats = compute_features(user_id)
        if feats is None:
            continue

        df = pd.DataFrame([feats])
        store.write_to_online_store("user_transaction_features", df)

        print(f"updated features for user_id={user_id}: {feats}")


if __name__ == "__main__":
    main()
