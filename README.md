# Real-Time Feature Store + Fraud Detection

A production-style fraud detection system built around a **feature store**
(Feast) so that the exact same feature definitions serve both **model
training** (offline, batch) and **real-time inference** (online, <10ms) —
eliminating train/serve skew by construction.

```
Kafka (live transactions)
      |
      v
Stream Processor  ---writes--->  Feast Online Store (Redis)
                                          |
                                          v
                                  FastAPI /predict  <---  trained model
                                          ^
                                          |
Historical transactions.parquet ---> Feast Offline Store (file) ---> training/train_model.py
                                          |
                          monitoring/consistency_check.py
                          (compares online vs offline values,
                           flags feature-pipeline drift)
```

## Why this project (and not just another notebook)

Most portfolio fraud-detection projects stop at "train an XGBoost model on a
Kaggle CSV." This one exists to demonstrate the part that actually makes ML
*production* engineering hard: keeping the features a model saw during
training identical to the features it sees at serving time, when one path
is a nightly batch job and the other is a live stream. That's what Feast +
the consistency checker are doing here.

## Tech stack

`Feast` · `Kafka` · `Redis` · `FastAPI` · `XGBoost` · `Docker Compose` · `GitHub Actions`

## Repo layout

```
data/                  synthetic data generator + generated parquet files (gitignored)
feature_repo/           Feast feature definitions (feature_store.yaml, features.py)
producer/               Kafka producer simulating a live transaction stream
consumer/               Stream processor: Kafka -> rolling features -> Feast online store
training/               Pulls point-in-time features from Feast offline store, trains model
serving/                FastAPI app: online feature lookup + real-time scoring
monitoring/             Online vs offline feature consistency checker
tests/                  API smoke tests
.github/workflows/      CI: full pipeline runs on every push
docker-compose.yml       Kafka, Zookeeper, Redis, serving API
```

---

## Setup — run it locally

### Prerequisites
- Python 3.11+
- Docker + Docker Compose (for Kafka/Redis)

### 1. Clone and install

```bash
git clone https://github.com/<your-username>/fraud-detection-feature-store.git
cd fraud-detection-feature-store
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Start infrastructure

```bash
docker compose up -d zookeeper kafka redis
```

### 3. Generate historical data and set up the feature store

```bash
python data/generate_historical_data.py

cd feature_repo
feast apply
python -c "
from feast import FeatureStore
from datetime import datetime
store = FeatureStore(repo_path='.')
store.materialize_incremental(end_date=datetime.now())
"
cd ..
```

### 4. Train the model

```bash
python training/train_model.py
```

### 5. Start the real-time scoring API

```bash
uvicorn serving.app:app --reload --port 8000
```

Test it:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"user_id": 1, "amount": 250.0, "merchant_category": "electronics"}'
```

### 6. (Optional) Run the live stream

In two separate terminals:

```bash
# Terminal A — simulate live transactions
python producer/kafka_producer.py

# Terminal B — consume the stream and update online features in real time
python consumer/stream_processor.py
```

Now `/predict` calls for active users reflect features updated within the
last few seconds, not the last batch materialize.

### 7. Check for feature drift

```bash
python monitoring/consistency_check.py
```

Run this on a schedule (cron/Airflow) in production and alert if it exits
non-zero.

### 8. Run tests

```bash
pytest tests/ -v
```

### One-command version with Docker

```bash
docker compose up -d
docker compose exec serving-api python data/generate_historical_data.py
docker compose exec serving-api python -c "..."   # apply + materialize, as above
docker compose exec serving-api python training/train_model.py
docker compose restart serving-api
```

---

## Setup — push this to your GitHub

From inside the project folder:

```bash
git init
git add .
git commit -m "Real-time feature store + fraud detection pipeline"
git branch -M main
git remote add origin https://github.com/<your-username>/fraud-detection-feature-store.git
git push -u origin main
```

If you don't have a repo yet, create one first at
`https://github.com/new` (don't initialize it with a README — you already
have one), copy its HTTPS/SSH URL, then run the commands above.

CI (`.github/workflows/ci.yml`) runs the entire pipeline — data generation,
Feast apply, materialization, training, tests, and the consistency check —
on every push, using a Redis service container. No extra setup needed;
it'll go green on the first push if the code runs locally.

---

## Notes for the LinkedIn writeup

Good angle for the post: most people show a model. Fewer show what happens
*after* the model — the plumbing that keeps a live prediction service
honest against what the model was actually trained on. The
`monitoring/consistency_check.py` script is the concrete artifact for that
story: screenshot its output showing 0% drift right after materializing,
explain what it would catch if the stream processor's window logic ever
diverged from the batch job's.
