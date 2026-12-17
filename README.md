# ChurnOps: End-to-End MLOps Platform

**A lightweight, end-to-end MLOps project for customer churn prediction, model training, experiment tracking, data versioning and model deployment.**

ChurnOps demonstrates how a machine learning model can move from raw data to a deployed prediction API using practical MLOps tools and workflows.

The project uses a small customer churn prediction use case to demonstrate the infrastructure and automation involved in managing the ML lifecycle.

## Project Overview

ChurnOps predicts whether a telecommunications customer is likely to leave a service. The primary objective is to demonstrate an end-to-end MLOps workflow, rather than build a complex machine learning application.

### Current capabilities

- Dataset inspection, cleaning and preprocessing
- Machine learning model training and evaluation
- MLflow experiment tracking
- DVC data and pipeline versioning
- FastAPI model-serving API
- Docker containerization

### Planned capabilities

- GitHub Actions CI/CD automation
- Kubernetes deployment
- Prometheus and Grafana monitoring
- Data and model drift detection with Evidently
- Automated model retraining workflow

## Architecture

```mermaid
flowchart TD
    A[Raw Customer Churn Dataset] --> B[Data Cleaning]
    B --> C[Processed Dataset]
    C --> D[Preprocessing and Training]
    D --> E[Model Evaluation]
    E --> F[Best Model Artifact]
    D --> G[MLflow Experiment Tracking]
    C --> H[DVC Data Versioning]
    F --> I[FastAPI Model API]
    I --> J[Docker Container]
    J --> K[Prediction Endpoint]
    
    L[GitHub Actions - Planned] -.-> D
    M[Kubernetes - Planned] -.-> J
    N[Prometheus and Grafana - Planned] -.-> J
    O[Evidently Drift Detection - Planned] -.-> E
```

## Technology Stack

| Area | Technology |
|---|---|
| Programming | Python |
| Data processing | Pandas, NumPy |
| Machine learning | Scikit-learn |
| Experiment tracking | MLflow |
| Data and pipeline versioning | DVC |
| API | FastAPI |
| API server | Uvicorn |
| Containerization | Docker |
| CI/CD | GitHub Actions (planned) |
| Orchestration | Kubernetes (planned) |
| Monitoring | Prometheus, Grafana (planned) |
| Drift detection | Evidently (planned) |

## Project Structure

```text
ChurnOps/
│
├── api/
│   ├── __init__.py
│   └── main.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   └── best_model.joblib
│
├── reports/
│   └── evaluation.json
│
├── src/
│   ├── data/
│   │   ├── inspect_data.py
│   │   ├── clean_data.py
│   │   └── preprocessing.py
│   │
│   └── training/
│       └── train.py
│
├── tests/
│
├── .dockerignore
├── .gitignore
├── Dockerfile
├── dvc.yaml
├── dvc.lock
├── requirements.txt
├── requirements-api.txt
└── README.md
```

## Dataset

The project uses the IBM Telco Customer Churn dataset.

- Original records: 7,043
- Records after cleaning: 7,032
- Target column: `Churn`
- Prediction classes: `Yes` and `No`

Dataset source:

https://github.com/IBM/telco-customer-churn-on-icp4d

## Getting Started

### Prerequisites

- Python
- Git
- Docker Desktop
- DVC

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/ChurnOps.git
cd ChurnOps
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Prepare the dataset

Download the IBM Telco Customer Churn CSV and save it as:

```text
data/raw/customer_churn.csv
```

If DVC metadata is available and your configured DVC remote is accessible, use:

```bash
dvc pull
```

Otherwise, add the dataset manually and reproduce the pipeline as appropriate.

### 5. Run the DVC pipeline

```bash
dvc repro
```

This executes the configured data-cleaning and model-training stages.

### 6. Launch MLflow

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

Open:

http://127.0.0.1:5000

### 7. Start the API

```bash
uvicorn api.main:app --reload --host 127.0.0.1 --port 8000
```

API documentation:

http://127.0.0.1:8000/docs

Health endpoint:

http://127.0.0.1:8000/health

## Docker Deployment

Build the Docker image:

```bash
docker build -t churnops-api:v1 .
```

Run the container:

```bash
docker run -d --name churnops-api -p 8000:8000 churnops-api:v1
```

Check the running container:

```bash
docker ps
```

View logs:

```bash
docker logs churnops-api
```

Stop the container:

```bash
docker stop churnops-api
```

## API Usage

### Health check

`GET /health`

Example response:

```json
{
  "status": "healthy",
  "model_loaded": true
}
```

### Customer churn prediction

`POST /predict`

The API accepts customer information and returns a prediction with a churn probability.

Example response:

```json
{
  "prediction": "No Churn",
  "churn_probability": 0.348,
  "model": "ChurnOps best_model"
}
```

## Model Training and Evaluation

The project experiments with:

- Logistic Regression
- Random Forest

The models are evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC

The current best model is selected using F1-score and saved as a Joblib artifact.

MLflow tracks training parameters, metrics and model runs.

## Data and Pipeline Versioning

DVC manages the dataset and pipeline dependencies.

The pipeline currently contains:

1. Data cleaning
2. Model training

Run `dvc repro` to execute the pipeline and `dvc status` to inspect its state.

The current local DVC remote is machine-specific. A shared or cloud-accessible remote must be configured for other developers and GitHub Actions to retrieve DVC artifacts.

## Project Roadmap

- [x] Dataset inspection and cleaning
- [x] ML preprocessing
- [x] Model training and evaluation
- [x] MLflow experiment tracking
- [x] DVC data and pipeline versioning
- [x] FastAPI model serving
- [x] Docker containerization
- [ ] Automated tests with Pytest
- [ ] GitHub Actions CI/CD
- [ ] Kubernetes deployment
- [ ] Prometheus and Grafana monitoring
- [ ] Model and data drift detection
- [ ] Automated retraining workflow

## Project Goal

ChurnOps is designed as a practical MLOps proof-of-work project demonstrating how to build, track, package, deploy and monitor machine learning systems using commonly adopted DevOps and MLOps technologies.

**Focus: Practical MLOps engineering, automation and reproducibility.**