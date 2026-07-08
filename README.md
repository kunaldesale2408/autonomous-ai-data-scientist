# 🤖 Autonomous AI Data Scientist Platform

[![CI/CD Pipeline](https://github.com/kunaldesale2408/Final-Semester-Project/actions/workflows/ci.yml/badge.svg)](https://github.com/kunaldesale2408/Final-Semester-Project/actions)
[![Python Version](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Test Coverage](https://img.shields.io/badge/coverage-81%25-brightgreen.svg)](tests/)

> **Upload Any Dataset → AI Builds, Explains, Deploys, and Monitors Machine Learning Models Automatically.**

An enterprise-grade, agentic AutoML platform powered by **LangGraph**, **FastAPI**, **Celery**, and **MLflow**. The platform orchestrates autonomous AI agents to handle the entire lifecycle of a data science project: from raw data ingestion and cleaning, through deep EDA, feature engineering, hyperparameter optimization (Optuna), SHAP-based model explanation, to Docker-ready production deployment and real-time data drift monitoring.

---

## 🏗️ Architecture & Workflow

The platform orchestrates the following autonomous agents in a state-graph workflow:

```mermaid
graph TD
    A[Data Ingestion] --> B[Dataset Understanding Agent]
    B --> C[Data Cleaning Agent]
    C --> D[Exploratory Data Analysis Agent]
    D --> E[Feature Engineering Agent]
    E --> F[Model Training & Tuning Agent]
    F --> G[XAI & Explainability Agent]
    G --> H[Deployment & Inference Registry]
    H --> I[Real-time Data Drift Monitoring]
```

### Key Modules:
- **Understanding Agent**: Analyzes metadata and automatically identifies target columns, problem types (Classification/Regression/Time-Series), and schemas.
- **Cleaning Agent**: Programmatically imputes missing values (median/mode/KNN), drops low-variance features, and resolves type mismatches.
- **EDA Agent**: Performs correlation analyses, calculates target distributions, and generates feature transformation recommendations.
- **Feature Engineering Agent**: Automatically applies log transforms, scales numericals, one-hot encodes categoricals, and extracts datetime elements.
- **Training Agent**: Optimizes hyperparameters (Optuna) and trains XGBoost, LightGBM, CatBoost, and RandomForest models; tracks parameters/metrics on MLflow.
- **XAI Agent**: Computes global and local feature attributions using SHAP explainer objects.
- **Production Server**: Serves models with rate-limiting, local SHAP explanation endpoints, and asynchronous batch prediction queues.
- **Data Drift Monitor**: Performs statistical drift analysis using evidently-based reports comparing real-time inference inputs against baselines.

---

## ⚡ Quick Start

### Prerequisites
- Python 3.12+
- Docker & Docker Compose
- PostgreSQL & Redis (for asynchronous task queues and serving backend)

### Installation
1. Clone the repository and navigate to the project directory:
   ```bash
   git clone https://github.com/kunaldesale2408/autonomous-ai-data-scientist
   cd autonomous-ai-data-scientist
   ```
2. Initialize and activate your virtual environment:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate      # Windows
   source .venv/bin/activate    # Linux/macOS
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Copy the environment template and set up your variables:
   ```bash
   cp .env.example .env
   ```

### Running with Docker Compose
To launch the entire platform stack (FastAPI Backend, Celery Worker, PostgreSQL, Redis, MLflow server, and Streamlit Dashboard) in production mode:
```bash
docker-compose up --build
```

---

## 🧪 Testing and Quality Control

The project utilizes a comprehensive suite of unit and integration tests executing with SQLite in-memory databases and mock environments.

Run all tests:
```bash
pytest --cov=src --cov-report=term-missing
```

The current project-wide test coverage stands at **81%**, validating all core paths including FastAPI serving endpoints, Celery workers, LangGraph orchestrators, and agentic workflows.

---

## 🚀 Deployment & MLOps

Refer to [DEPLOYMENT.md](DEPLOYMENT.md) for detailed guidelines on:
- Configuring Render, Railway, or VPS hosting.
- GitHub Actions CI/CD workflows for building and pushing multi-stage production Docker images to GitHub Container Registry (GHCR).
- Monitoring real-time latency, error rates, and statistical feature drift.
