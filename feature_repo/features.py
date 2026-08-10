"""
Feast feature definitions for the fraud detection feature store.

The same feature view is used for:
  - OFFLINE: point-in-time-correct joins for model training
  - ONLINE: low-latency lookups for real-time inference

This is the entire point of a feature store — one definition, two
consumption paths, no train/serve skew.
"""
from datetime import timedelta

from feast import Entity, FeatureView, Field, FileSource
from feast.types import Float64, Int64

user = Entity(
    name="user_id",
    join_keys=["user_id"],
    description="A user of the payments platform",
)

transaction_features_source = FileSource(
    name="user_transaction_features_source",
    path="../data/user_transaction_features.parquet",
    timestamp_field="event_timestamp",
    created_timestamp_column="created",
)

user_transaction_features = FeatureView(
    name="user_transaction_features",
    entities=[user],
    ttl=timedelta(days=120),
    schema=[
        Field(name="avg_amount_7d", dtype=Float64),
        Field(name="txn_count_1h", dtype=Int64),
        Field(name="max_amount_30d", dtype=Float64),
        Field(name="seconds_since_last_txn", dtype=Float64),
    ],
    online=True,
    source=transaction_features_source,
    tags={"team": "fraud-risk"},
)
