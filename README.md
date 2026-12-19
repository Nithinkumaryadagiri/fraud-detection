# Fraud Detection API — MLOps Course Project

An end-to-end machine learning project that scores card transactions for fraud risk. It combines an **XGBoost** model served through a **FastAPI** REST API, a static HTML/JavaScript frontend, **Docker**, and an **Apache Airflow** retraining pipeline with drift detection.

This repository was built as a university MLOps practical ("From App to Production"): the API skeleton in `backend/main.py` was provided with the assignment, and the training pipeline, frontend wiring, Docker setup, and Airflow DAG were implemented around it. The training data is **synthetic** (generated in `backend/model/train.py`), so the model demonstrates the production workflow rather than real-world fraud performance. No accuracy or AUC figure is stored in this repository, so none is claimed here; `train.py` prints evaluation metrics when it runs.

## How it works

1. **Training** — `backend/model/train.py` generates 10,000 synthetic transactions (about 5% labeled fraud), trains an `XGBClassifier` (200 trees, max depth 5) on five features, and saves the model to `backend/model/model.joblib`.
2. **API** — `backend/main.py` loads the model and serves predictions with FastAPI.
3. **Frontend** — `frontend/index.html` is a static form that posts the five features to the API and displays the result. The API base URL is set in `frontend/config.js`.
4. **Retraining** — `airflow/dags/fraud_retrain_dag.py` defines a daily DAG (`fraud_retrain`) that generates fresh data, checks for distribution drift (mean amount shift), retrains the model, and promotes it only if AUC improves.

## Input features

| Feature | Description |
|---|---|
| `amount` | Transaction amount in EUR |
| `hour` | Hour of the transaction (0–23) |
| `merchant_category` | Merchant category code (0–9; 5–9 are higher risk in the synthetic data) |
| `distance_from_home` | Distance from the cardholder's home, in km |
| `num_transactions_last_24h` | Transactions on this card in the last 24 hours |

## API endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Health check with model name and version |
| `GET` | `/health` | Returns `{"status": "healthy", "model_loaded": true}` |
| `POST` | `/predict` | Returns `is_fraud`, `fraud_probability`, `risk_level`, and a message |

Example:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"amount": 150, "hour": 14, "merchant_category": 2, "distance_from_home": 5, "num_transactions_last_24h": 3}'
```

## How to run locally

```bash
cd backend
pip install -r requirements.txt
python model/train.py        # generates data, trains, saves model/model.joblib
uvicorn main:app --reload    # API on http://localhost:8000, docs at /docs
```

Run the tests with:

```bash
cd backend && pytest
```

To use the frontend, set `API_URL` in `frontend/config.js` to your running backend (for example `http://localhost:8000`), then open `frontend/index.html` in a browser.

Airflow runs via Docker Compose from the `airflow/` folder (`docker-compose.yml`); the DAG is in `airflow/dags/`.

## Tech stack

- Python, FastAPI, Uvicorn, Pydantic
- XGBoost, scikit-learn, pandas, NumPy, joblib
- Docker, Apache Airflow
- Static HTML/CSS/JavaScript frontend

## Repository structure

```
.
├── backend/
│   ├── main.py              # FastAPI app (provided skeleton)
│   ├── model/train.py       # Synthetic data generation + XGBoost training
│   ├── tests/               # pytest API tests
│   ├── Dockerfile
│   └── requirements.txt
├── frontend/
│   ├── index.html           # Static prediction form
│   ├── config.js            # API base URL
│   └── style.css
├── airflow/
│   ├── dags/fraud_retrain_dag.py
│   └── docker-compose.yml
└── .github/workflows/deploy.yml
```

## Current status / known limitations

- **The frontend is deployed but its backend is not reachable.** The static frontend is live at https://fraud-detection-lake.vercel.app, but `frontend/config.js` still contains the placeholder `https://YOUR-APP-NAME.onrender.com`, so the page reports "API offline" and predictions cannot run until a real backend URL is configured.
- **CI/CD is not finished.** `.github/workflows/deploy.yml` is still the assignment's TODO skeleton (jobs without steps, triggered on a `prod` branch), so no automated test or deploy pipeline runs yet.
- The model is trained on synthetic data with a simplified fraud pattern; it is a learning project, not a production fraud system.
