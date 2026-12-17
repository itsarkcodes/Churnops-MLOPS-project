# ChurnOps — End-to-End MLOps Platform

An end-to-end MLOps project for predicting customer churn and demonstrating how machine learning models can be trained, deployed, monitored, and maintained using modern DevOps and MLOps practices.

**Primary focus:** MLOps, automation, deployment, monitoring, and model lifecycle management.

---

## 1. Project Overview

ChurnOps is a customer churn prediction platform built using the IBM Telco Customer Churn dataset.

The project demonstrates an end-to-end machine learning lifecycle:

- Data inspection and cleaning
- Feature preprocessing
- Model training and evaluation
- Experiment tracking with MLflow
- Data and pipeline versioning with DVC
- Model serving through FastAPI
- Containerization using Docker
- CI using GitHub Actions
- Kubernetes deployment using Kind
- Monitoring using Prometheus and Grafana
- Data drift detection using Evidently AI
- Scheduled drift detection using Kubernetes CronJobs
- Metric delivery through Prometheus Pushgateway

The machine learning application is intentionally lightweight. The main objective is to demonstrate practical MLOps engineering.

## 2. Architecture

```mermaid
flowchart TD
    A[Telco Customer Churn Dataset] --> B[Data Cleaning]
    B --> C[Feature Preprocessing]
    C --> D[Model Training]
    D --> E[Model Evaluation]
    E --> F[MLflow Experiment Tracking]
    E --> G[DVC Versioning]
    E --> H[Trained Model]

    H --> I[FastAPI]
    I --> J[Docker Image]
    J --> K[Kubernetes - Kind]

    K --> L[Prometheus]
    L --> M[Grafana]

    N[Kubernetes CronJob] --> O[Evidently AI]
    O --> P[Drift Metrics]
    P --> Q[Pushgateway]
    Q --> L

    R[GitHub Repository] --> S[GitHub Actions CI]
    S --> T[Automated Tests]
    S --> U[Docker Build Validation]
```

## 3. Technology Stack

| Category | Technology |
|---|---|
| Programming | Python |
| Machine Learning | Scikit-learn |
| Data Processing | Pandas, NumPy |
| Experiment Tracking | MLflow |
| Data Versioning | DVC |
| API | FastAPI |
| API Server | Uvicorn |
| Containerization | Docker |
| Container Orchestration | Kubernetes |
| Local Kubernetes | Kind |
| CI | GitHub Actions |
| Monitoring | Prometheus |
| Visualization | Grafana |
| Data Drift | Evidently AI |
| Metric Gateway | Prometheus Pushgateway |
| Testing | Pytest |
| Version Control | Git and GitHub |

## 4. Dataset

**Dataset:** IBM Telco Customer Churn

Source:
https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv

Dataset details:

- Original records: 7,043
- Original columns: 21
- Cleaned records: 7,032
- Cleaned columns: 20
- Target variable: `Churn`

The `customerID` column is removed because it is an identifier rather than a useful model feature.

`TotalCharges` is converted to numeric, and 11 records with missing values are removed.

## 5. Machine Learning Pipeline

Two classification models are trained and evaluated:

1. Logistic Regression
2. Random Forest

The dataset is split using stratified 80/20 train-test splitting with random state 42.

### Model evaluation

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.7257 | 0.4901 | 0.7968 | 0.6069 | 0.8351 |
| Random Forest | 0.7605 | 0.5414 | 0.6471 | 0.5895 | 0.8154 |

Logistic Regression is selected as the current best model based on F1 score.

The preprocessing pipeline uses:
- StandardScaler for numerical features.
- OneHotEncoder for categorical features.
- ColumnTransformer to combine preprocessing steps.

## 6. Experiment Tracking and Versioning

### MLflow

MLflow is used to track:
- Model parameters
- Evaluation metrics
- Training experiments
- Model artifacts

Experiment name: `ChurnOps-Customer-Churn`

### DVC

DVC manages dataset and pipeline artifact versioning.

Pipeline stages:
- Data cleaning
- Model training

Commands:

```bash
dvc repro
dvc status
dvc dag
dvc push
```

The project uses a local DVC remote for artifact storage during development.

## 7. API Development

FastAPI provides an interface for serving churn predictions.

Implemented endpoints:

| Endpoint | Method | Purpose |
|---|---|---|
| `/` | GET | API information |
| `/health` | GET | Health check |
| `/predict` | POST | Generate churn prediction |
| `/metrics` | GET | Prometheus metrics |

The prediction endpoint accepts customer information and returns:

- Churn prediction
- Churn probability
- Model information

Interactive API documentation:

`http://localhost:8000/docs`

Local development:

```bash
uvicorn api.main:app --reload --host 127.0.0.1 --port 8000
```

## 8. Docker

The FastAPI application is containerized using Docker.

The image includes:
- FastAPI application
- Trained model artifact
- Required Python dependencies
- Prometheus instrumentation

Build the image:

```bash
docker build -t churnops-api:v2 .
```

Run locally:

```bash
docker run -p 8000:8000 churnops-api:v2
```

## 9. CI — GitHub Actions

GitHub Actions runs an automated CI workflow on pushes and pull requests targeting `main`.

Current workflow:

1. Checkout repository.
2. Set up Python.
3. Install API dependencies.
4. Run Pytest.
5. Build the Docker image.

Workflow file:

`.github/workflows/ci.yml`

The CI workflow has been successfully executed.

## 10. Kubernetes Deployment

The application is deployed locally using Kind.

Cluster:
- Name: `churnops-cluster`
- Kubernetes version: v1.37.0
- Environment: Local Kubernetes using Docker

### API deployment

- Deployment: `churnops-api`
- Replicas: 2
- Container port: 8000
- Service: `churnops-service`
- Service type: NodePort
- Health checks: Readiness and liveness probes

The API runs with two replicas inside Kubernetes.

### Monitoring deployments

| Component | Kubernetes resource |
|---|---|
| API | Deployment |
| Prometheus | Deployment |
| Grafana | Deployment |
| Pushgateway | Deployment |
| Drift detection | CronJob |

## 11. Monitoring with Prometheus and Grafana

Prometheus collects application and drift monitoring metrics.

### API metrics

- Total predictions
- Predictions by type
- HTTP request rate
- HTTP error rate
- API latency (p95)
- API availability

### Drift metrics

- `churnops_drifted_columns`
- `churnops_drift_share`
- `churnops_feature_drift_detected`
- `churnops_feature_drift_score`
- `churnops_dataset_drift_detected`

Prometheus discovers the API pods through Kubernetes pod discovery and scrapes drift metrics from Pushgateway.

### Grafana

Grafana uses Prometheus as its data source.

Dashboard: `ChurnOps - MLOps Monitoring`

The dashboard contains panels for API performance, prediction activity, service availability, and data drift.

## 12. Data Drift Detection

Evidently AI is used to detect changes in customer data distributions.

The current implementation compares reference data with a simulated current dataset.

The simulation deliberately modifies:
- `MonthlyCharges`
- `tenure`
- `Contract`

The latest test detected three drifting features:

| Feature | Drift detected |
|---|---|
| tenure | Yes |
| MonthlyCharges | Yes |
| Contract | Yes |

Observed drift share: approximately 0.1579 (3 out of 19 features).

The current dataset-level drift threshold is 0.5, so the overall dataset drift flag remains false.

**Important:** This is currently a controlled drift simulation, not yet drift detection on genuine incoming production customer data.

## 13. Scheduled Drift Detection

Drift detection runs as a Kubernetes CronJob.

Resource:
`churnops-drift-detection`

Schedule:

```cron
*/5 * * * *
```

This executes drift detection every five minutes.

Workflow:

1. Kubernetes starts the CronJob.
2. Evidently compares reference and simulated current data.
3. Drift metrics are generated.
4. Metrics are pushed to Prometheus Pushgateway.
5. Prometheus scrapes Pushgateway.
6. Grafana displays the latest drift metrics.

Pushgateway is used because the drift detection process is a short-lived batch job rather than a continuously running service.

## 14. Repository Structure

```text
ChurnOps/
│
├── .github/
│   └── workflows/
│       └── ci.yml
│
├── api/
│   └── main.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── k8s/
│   ├── prometheus-config.yaml
│   ├── prometheus-rbac.yaml
│   ├── drift-cronjob.yaml
│   ├── pushgateway-deployment.yaml
│   ├── pushgateway-service.yaml
│   └── [other Kubernetes manifests]
│
├── models/
│   └── best_model.joblib
│
├── reports/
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
│       ├── drift_exporter.py
│       └── drift_cronjob.py
│
├── tests/
│   └── test_api.py
│
├── Dockerfile
├── Dockerfile.drift
├── .dockerignore
├── .gitignore
├── dvc.yaml
├── requirements-api.txt
├── requirements-drift.txt
├── requirements.txt
└── README.md
```

## 15. Running the Project

### Prerequisites

- Python
- Git
- Docker Desktop
- kubectl
- Kind

### Clone repository

```bash
git clone https://github.com/itsarkcodes/Churnops-MLOPS-project.git
cd Churnops-MLOPS-project
```

### Create environment

```bash
python -m venv .venv
```

Activate on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements-api.txt
pip install pytest httpx
```

### Run tests

```bash
python -m pytest tests/ -v
```

### Run API

```bash
uvicorn api.main:app --reload --host 127.0.0.1 --port 8000
```

### Access API documentation

`http://localhost:8000/docs`

### Kubernetes

The Kubernetes manifests in `k8s/` can be applied to a suitably configured Kind cluster.

```bash
kubectl get pods
kubectl get deployments
kubectl get services
kubectl get cronjobs
```

Note: A fresh deployment also requires building and loading the required Docker images into Kind and configuring the monitoring resources.

## 16. Current Project Status

### Completed

- [x] Dataset inspection and cleaning
- [x] Feature preprocessing
- [x] Logistic Regression and Random Forest training
- [x] Model evaluation and selection
- [x] MLflow experiment tracking
- [x] DVC pipeline and versioning
- [x] FastAPI prediction service
- [x] API tests using Pytest
- [x] Docker containerization
- [x] GitHub repository
- [x] GitHub Actions CI
- [x] Kind Kubernetes cluster
- [x] Kubernetes API deployment with two replicas
- [x] Kubernetes health checks
- [x] Prometheus deployment and scraping
- [x] Grafana deployment and dashboard
- [x] API metrics instrumentation
- [x] Evidently AI drift detection
- [x] Pushgateway deployment
- [x] Scheduled Kubernetes drift detection CronJob
- [x] Drift metrics visible in Prometheus
- [x] Prometheus targets verified UP

### Planned improvements

- [ ] Replace simulated drift with actual incoming customer/prediction data
- [ ] Store and manage reference and current data windows
- [ ] Add prediction logging and data collection
- [ ] Implement model performance monitoring
- [ ] Add automated model retraining
- [ ] Integrate DVC into the retraining workflow
- [ ] Extend CI/CD to publish Docker images
- [ ] Automate Kubernetes deployment from CI/CD
- [ ] Add monitoring alerts for drift and API failures
- [ ] Improve secrets and configuration management
- [ ] Add persistent storage for reports and monitoring data

## 17. Project Objective

ChurnOps aims to demonstrate practical MLOps engineering by combining machine learning, data and model versioning, automated testing, containerization, Kubernetes orchestration, monitoring, and model lifecycle automation.

The goal is to build a small but realistic ML application with a production-oriented MLOps workflow, using a local development environment wherever possible to minimize infrastructure costs.

---

**Author:** Aliraza Khan

**GitHub:** https://github.com/itsarkcodes/Churnops-MLOPS-project
