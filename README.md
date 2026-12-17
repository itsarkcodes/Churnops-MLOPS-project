# ChurnOps – End-to-End MLOps Project

An end-to-end MLOps project for predicting customer churn and demonstrating the complete machine learning lifecycle, from data preparation and model training to deployment, monitoring, and data drift detection.

## Project Overview

**ChurnOps** is a customer churn prediction system built around a practical MLOps workflow.

The project demonstrates how machine learning applications can be developed, packaged, deployed, monitored, and maintained using commonly used DevOps and MLOps tools.

The machine learning application uses a Telco Customer Churn dataset. The primary focus is on implementing MLOps infrastructure and automation rather than developing a complex machine learning model.

## Architecture

```mermaid
flowchart TD
    A[Telco Customer Churn Dataset] --> B[Data Cleaning and Preprocessing]
    B --> C[Model Training]
    C --> D[Model Evaluation]
    D --> E[MLflow Experiment Tracking]
    B --> F[DVC Pipeline]
    C --> F
    D --> F
    E --> G[Best Model Artifact]
    G --> H[FastAPI Prediction API]
    H --> I[Docker Container]
    I --> J[Kubernetes - Kind]
    J --> K[Prometheus]
    K --> L[Grafana Dashboard]
    H --> M[Prediction Logging]
    M --> N[JSONL Prediction Records]
    N --> O[Evidently AI Drift Detection]
    O --> P[Pushgateway]
    P --> K
    Q[GitHub Repository] --> R[GitHub Actions CI]
    R --> I
```

## Project Screenshots

The following screenshots demonstrate the implemented ChurnOps components.

### 1. MLflow – Experiment Tracking

Comparison of Logistic Regression and Random Forest experiments, including model parameters and evaluation metrics.

![MLflow Experiment Tracking](docs/images/mlflow-experiments.png)

### 2. FastAPI – Prediction API

Interactive Swagger documentation showing API endpoints and a successful customer churn prediction.

![FastAPI Swagger UI](docs/images/fastapi-swagger.png)

### 3. Docker – Containerization

Docker images used to package the ChurnOps API and drift detection application.

![Docker Images](docs/images/docker-images.png)

### 4. Kubernetes – Application Deployment

ChurnOps Kubernetes deployment showing API pods, replicas and deployment status.

![Kubernetes Deployment](docs/images/kubernetes-deployment.png)

### 5. GitHub Actions – Continuous Integration

Successful CI workflow showing automated testing and Docker build validation.

![GitHub Actions CI](docs/images/github-actions.png)

### 6. Grafana – MLOps Monitoring Dashboard

ChurnOps monitoring dashboard showing API performance, prediction metrics and drift monitoring panels.

![Grafana Dashboard](docs/images/grafana-dashboard.png)

### 7. Evidently AI – Data Drift Detection

Data drift report showing dataset-level and individual feature-level drift analysis.

![Evidently Drift Report](docs/images/evidently-drift-report.png)

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Machine Learning | Scikit-learn, Pandas, NumPy |
| Experiment Tracking | MLflow |
| Data and Pipeline Versioning | DVC |
| API Development | FastAPI |
| Containerization | Docker |
| Container Orchestration | Kubernetes |
| Local Kubernetes | Kind |
| Monitoring | Prometheus |
| Visualization | Grafana |
| Metrics Aggregation | Prometheus Pushgateway |
| Data Drift Detection | Evidently AI |
| CI Automation | GitHub Actions |
| Version Control | Git, GitHub |

## Dataset

**Telco Customer Churn Dataset**

Source: IBM Telco Customer Churn dataset.

Original dataset:
- 7,043 customer records
- 21 columns

Data preprocessing:
- Removed the `customerID` column.
- Converted `TotalCharges` into a numeric column.
- Removed 11 records containing missing values.
- Retained 7,032 cleaned records.
- Separated customer features from the churn target.

The final dataset contains 19 input features and one target column (`Churn`).

## Machine Learning Pipeline

Two classification algorithms were trained and evaluated:

1. Logistic Regression
2. Random Forest Classifier

The dataset was split using an 80/20 stratified train-test split with random state 42.

### Model Evaluation Results

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| Accuracy | 72.57% | 76.05% |
| Precision | 49.01% | 54.14% |
| Recall | 79.68% | 64.71% |
| F1 Score | 60.69% | 58.95% |
| ROC-AUC | 83.51% | 81.54% |

**Selected Model: Logistic Regression**

Logistic Regression was selected based on its higher F1 score.

The selected pipeline is saved as:

`models/best_model.joblib`

## MLflow – Experiment Tracking

MLflow is used to track machine learning experiments.

Implemented functionality:
- Experiment tracking.
- Model parameter logging.
- Evaluation metric logging.
- Model artifact logging.
- Comparison of Logistic Regression and Random Forest experiments.

Experiment name:

`ChurnOps-Customer-Churn`

Local tracking uses an SQLite backend.

## DVC – Data and Pipeline Versioning

DVC manages the machine learning pipeline and dataset versioning.

Implemented stages:

1. Data cleaning.
2. Model training.
3. Model artifact generation.
4. Evaluation report generation.

DVC tracks pipeline dependencies and outputs, allowing reproducible pipeline execution.

Commands:

```bash
dvc repro
dvc status
dvc dag
dvc push
```

A local DVC remote is configured for storing versioned data and artifacts.

## FastAPI – Prediction Service

A REST API serves the trained machine learning model.

### API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/` | GET | API welcome message |
| `/health` | GET | Application health check |
| `/predict` | POST | Generate customer churn prediction |
| `/metrics` | GET | Expose Prometheus metrics |
| `/docs` | GET | Interactive Swagger API documentation |

The prediction endpoint:
- Accepts customer information.
- Validates incoming data using Pydantic.
- Generates churn predictions.
- Calculates churn probability.
- Returns the prediction result.
- Increments Prometheus prediction counters.
- Records successful prediction inputs and results.

Example prediction response:

```json
{
  "prediction": "No Churn",
  "churn_probability": 0.6711,
  "model": "ChurnOps best_model"
}
```

### Prediction Logging

Successful prediction requests are recorded in JSONL format.

File location:

`data/monitoring/predictions.jsonl`

Each record contains:
- UTC timestamp.
- Customer input features.
- Prediction result.
- Churn probability.
- Model identifier.

Customer IDs are not collected.

The prediction logger creates the monitoring directory automatically and appends each successful prediction as a separate JSONL record.

Runtime prediction data is excluded from Git using `.gitignore`.

## Docker – Containerization

The FastAPI application is packaged into a Docker image.

The Docker image includes:
- Python runtime.
- API dependencies.
- FastAPI application.
- Trained model artifact.

Build command:

```bash
docker build -t churnops-api:v2 .
```

Run command:

```bash
docker run -p 8000:8000 churnops-api:v2
```

## GitHub Actions – Continuous Integration

GitHub Actions automates application validation whenever changes are pushed to the main branch or a pull request is created.

The CI workflow performs:

1. Repository checkout.
2. Python environment setup.
3. Dependency installation.
4. Automated test execution using Pytest.
5. Docker image build validation.

Workflow location:

`.github/workflows/ci.yml`

The CI workflow has been executed successfully.

## Kubernetes – Application Deployment

The application is deployed locally using Kind.

Implemented infrastructure:

- Kind Kubernetes cluster.
- FastAPI Kubernetes Deployment.
- Two API replicas.
- Kubernetes Service.
- Container resource requests and limits.
- Readiness probes.
- Liveness probes.

The API is exposed locally using:

```bash
kubectl port-forward service/churnops-service 8000:8000
```

The deployment runs the Docker image `churnops-api:v2`.

## Prometheus – Monitoring

Prometheus collects application metrics from the FastAPI service.

Implemented monitoring includes:

- Total prediction requests.
- Predictions grouped by result.
- API request rate.
- API error rate.
- API response latency.
- API availability.

Prometheus also collects custom drift detection metrics through Pushgateway.

## Grafana – Monitoring Dashboard

Grafana provides a centralized dashboard for visualizing ChurnOps application metrics.

Dashboard:

**ChurnOps – MLOps Monitoring**

Dashboard panels include:

- Total predictions.
- Predictions by type.
- API request rate.
- API error rate.
- API latency (p95).
- API availability.
- Number of drifting features.
- Dataset drift share.
- Feature-level drift status.
- Feature-level drift scores.

Grafana uses Prometheus as its data source.

## Evidently AI – Data Drift Detection

Evidently AI is used to detect changes in incoming customer data compared with the original training dataset.

The drift detection implementation:

1. Loads the cleaned reference dataset.
2. Reads incoming prediction records from the JSONL file.
3. Extracts the 19 customer input features.
4. Compares reference and current datasets.
5. Calculates dataset and feature-level drift.
6. Generates HTML and JSON reports.
7. Publishes drift metrics to Prometheus Pushgateway.

Reports are saved under:

`reports/drift/`

Generated report files:

- `latest_drift_report.html`
- `latest_drift_report.json`

A minimum of 30 prediction records is required before running drift detection.

### Drift Detection Metrics

The following custom Prometheus metrics are published:

| Metric | Description |
|---|---|
| `churnops_dataset_drift_detected` | Overall dataset drift status |
| `churnops_drifted_columns` | Number of drifting features |
| `churnops_drift_share` | Proportion of drifting features |
| `churnops_feature_drift_detected` | Individual feature drift status |
| `churnops_feature_drift_score` | Individual feature drift score |

### Drift Detection Execution

The drift detection script runs using the separate Python environment configured for Evidently.

```powershell
.\.venv-drift\Scripts\Activate.ps1
```

For local Pushgateway integration:

```powershell
$env:PUSHGATEWAY_URL = "http://localhost:9091"
```

Run:

```powershell
python -m src.monitoring.drift_cronjob
```

The local real-data workflow has been tested using 41 prediction records generated through the FastAPI endpoint.

**Note:** These test predictions were synthetically generated to validate the pipeline. The resulting drift measurements demonstrate the technical workflow and should not be interpreted as evidence of actual production customer behaviour changes.

The Kubernetes CronJob infrastructure was also deployed and tested separately using simulated distribution changes. It is currently suspended.

## Project Structure

```text
ChurnOps/
│
├── api/
│   ├── main.py
│   └── prediction_logger.py
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── monitoring/
│
├── models/
│   └── best_model.joblib
│
├── reports/
│   ├── evaluation.json
│   └── drift/
│
├── src/
│   ├── data/
│   │   ├── inspect_data.py
│   │   ├── clean_data.py
│   │   └── preprocessing.py
│   │
│   ├── training/
│   │   └── train.py
│   │
│   └── monitoring/
│       ├── data_drift.py
│       └── drift_cronjob.py
│
├── tests/
│
├── k8s/
│   ├── deployment.yaml
│   ├── service.yaml
│   ├── prometheus-config.yaml
│   ├── prometheus-deployment.yaml
│   ├── prometheus-rbac.yaml
│   ├── prometheus-service.yaml
│   ├── grafana-deployment.yaml
│   ├── grafana-service.yaml
│   ├── pushgateway-deployment.yaml
│   ├── pushgateway-service.yaml
│   └── drift-cronjob.yaml
│
├── docs/
│   └── images/
│       ├── mlflow-experiments.png
│       ├── fastapi-swagger.png
│       ├── docker-images.png
│       ├── kubernetes-deployment.png
│       ├── github-actions.png
│       ├── grafana-dashboard.png
│       └── evidently-drift-report.png
│
├── .github/
│   └── workflows/
│       └── ci.yml
│
├── Dockerfile
├── Dockerfile.drift
├── requirements-api.txt
├── requirements-drift.txt
├── dvc.yaml
├── .dockerignore
├── .gitignore
└── README.md
```

## Running ChurnOps Locally

### 1. Clone the repository

```bash
git clone https://github.com/itsarkcodes/Churnops-MLOPS-project.git
cd Churnops-MLOPS-project
```

### 2. Create a Python environment

```bash
python -m venv .venv
```

Activate on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install API dependencies

```bash
pip install -r requirements-api.txt
```

### 4. Run the FastAPI application

```bash
uvicorn api.main:app --reload --host 127.0.0.1 --port 8000
```

Open:

- API documentation: http://localhost:8000/docs
- Health check: http://localhost:8000/health
- Metrics: http://localhost:8000/metrics

### 5. Run the machine learning pipeline

```bash
dvc repro
```

### 6. Run the Docker container

```bash
docker build -t churnops-api:v2 .
docker run -p 8000:8000 churnops-api:v2
```

## Project Highlights

- End-to-end machine learning lifecycle implementation.
- Experiment tracking with MLflow.
- Reproducible data and model pipelines with DVC.
- REST API development using FastAPI.
- Docker-based application packaging.
- Kubernetes deployment with multiple API replicas.
- Automated CI validation through GitHub Actions.
- Application monitoring using Prometheus.
- Dashboard visualization using Grafana.
- Data drift detection using Evidently AI.
- Custom application and drift metrics.
- Prediction input and output logging.

## Repository

GitHub: https://github.com/itsarkcodes/Churnops-MLOPS-project

---

**ChurnOps – An End-to-End MLOps Implementation**

Built to demonstrate practical MLOps engineering, automation, deployment, and monitoring skills.
