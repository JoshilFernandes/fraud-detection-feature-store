"""
Simulates a live payments transaction stream onto a Kafka topic.
In production this would be a CDC connector or the payments service itself
publishing events — this script exists so the pipeline is runnable end-to-end
without a real payments backend.

Run (after `docker compose up -d` so Kafka is reachable):
    python producer/kafka_producer.py
"""
import json
import os
import random
import time
from datetime import datetime, timezone

from kafka import KafkaProducer

KAFKA_BROKER = os.getenv("KAFKA_BROKER", "localhost:9092")
TOPIC = os.getenv("TRANSACTIONS_TOPIC", "transactions")
N_USERS = 500
CATEGORIES = ["grocery", "electronics", "travel", "gambling", "crypto", "utilities", "restaurant"]


def make_transaction() -> dict:
    user_id = random.randint(1, N_USERS)
    # occasionally simulate a spike (potential fraud pattern) to make the
    # downstream real-time features interesting
    is_spike = random.random() < 0.03
    amount = round(random.gauss(400, 150) if is_spike else random.gauss(45, 20), 2)
    return {
        "user_id": user_id,
        "transaction_id": f"{int(time.time() * 1000)}-{user_id}",
        "amount": max(1.0, amount),
        "merchant_category": random.choice(CATEGORIES),
        "event_timestamp": datetime.now(timezone.utc).isoformat(),
    }


def main():
    producer = KafkaProducer(
        bootstrap_servers=KAFKA_BROKER,
        value_serializer=lambda v: json.dumps(v).encode("utf-8"),
        key_serializer=lambda k: str(k).encode("utf-8"),
    )
    print(f"Producing to topic '{TOPIC}' on {KAFKA_BROKER}. Ctrl+C to stop.")
    try:
        while True:
            txn = make_transaction()
            producer.send(TOPIC, key=txn["user_id"], value=txn)
            print(f"-> {txn}")
            time.sleep(random.uniform(0.1, 0.6))
    except KeyboardInterrupt:
        pass
    finally:
        producer.flush()
        producer.close()


if __name__ == "__main__":
    main()
