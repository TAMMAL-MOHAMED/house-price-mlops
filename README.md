# 🏠 House Price MLOps

An end-to-end MLOps project demonstrating the full ML lifecycle for house
price prediction, built from scratch using industry-standard tooling.

## 🛠️ MLOps Stack

| Tool | Purpose |
|------|---------|
| **Git** | Source code versioning |
| **DVC** | Data & model artifact versioning |
| **MLflow** | Experiment tracking & model registry |
| **GitHub Actions** | CI/CD pipeline automation |
| **Docker** | Containerized deployment |
| **Evidently** | Production model monitoring |
| **FastAPI** | Model serving REST API |
| **Streamlit** | Interactive prediction dashboard |

## 📁 Project Structure

```
house-price-mlops/
├── .github/workflows/   # GitHub Actions CI/CD
├── data/
│   ├── raw/             # Immutable source data (DVC-tracked)
│   └── processed/       # Pipeline outputs (DVC-tracked)
├── models/              # Trained model artifacts (DVC-tracked)
├── notebooks/           # Exploratory analysis (not part of pipeline)
├── src/
│   ├── data/            # Data processing module
│   ├── features/        # Feature engineering module
│   ├── models/          # Model training module
│   └── monitoring/      # Evidently monitoring module
├── api/                 # FastAPI serving application
├── streamlit_app/       # Streamlit prediction dashboard
├── tests/               # Pytest test suite
├── reports/             # Evidently drift reports (generated)
├── dvc.yaml             # DVC pipeline DAG definition
├── params.yaml          # Single source of truth for all config
├── Dockerfile           # Container for the API
└── docker-compose.yml   # Orchestrates all services
```

## 🚀 Quickstart

```bash
# 1. Clone and set up environment
git clone <your-repo-url>
cd house-price-mlops
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Run the full DVC pipeline
dvc repro

# 3. Launch all services
docker compose up --build
```