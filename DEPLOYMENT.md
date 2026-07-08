# Deployment & Infrastructure Guide

This guide details the multi-container production deployment architecture, configuration, secrets management, and cloud hosting instructions for the **Autonomous AI Data Scientist Platform**.

---

## 1. Production Architecture Diagram

Below is the updated system deployment architecture showing how containers and external services communicate in production:

```mermaid
graph TD
    User([End User / Analyst]) -->|HTTP / WebSockets| Dashboard[Streamlit Dashboard Container]
    User -->|HTTP / REST| API[FastAPI Server Container]
    Dashboard -->|API Calls| API
    
    subgraph Containerized Stack (Docker Compose)
        API -->|Read/Write| DB[(PostgreSQL Database)]
        API -->|Enqueue Tasks| Redis[Redis Message Broker]
        API -->|Track Experiments| MLflow[MLflow Server]
        
        CeleryWorker[Celery Worker Container] -->|Listen| Redis
        CeleryWorker -->|Execute Pipeline Tasks| API
        CeleryWorker -->|Log Metrics| MLflow
        CeleryWorker -->|Read/Write| DB
    end
    
    subgraph Persistent Storage
        DB -->|Mount| PGVol[(Postgres Vol)]
        Redis -->|Mount| RedisVol[(Redis Vol)]
        API -->|Shared Mount| UploadsVol[(Data Uploads Vol)]
        CeleryWorker -->|Shared Mount| UploadsVol
    end

    subgraph LLM Providers (API)
        API -->|Prompt Completion| Anthropic[Anthropic API / Claude]
        API -->|Embedding / Chat| OpenAI[OpenAI API / GPT-4]
    end
```

---

## 2. Secrets Management & Environment Configs

The platform supports environment-specific configurations loaded dynamically via PyDantic Settings:
- [`.env`](file:///.env): Development settings.
- [`.env.staging`](file:///.env.staging): Configuration mapping to staging servers.
- [`.env.production`](file:///.env.production): Production configuration.

### GitHub Actions Secrets
To run CI/CD successfully, store the following credentials in your GitHub Repository under **Settings** ➔ **Secrets and variables** ➔ **Actions**:

| Secret Name | Description | Example Value |
| :--- | :--- | :--- |
| `ANTHROPIC_API_KEY` | Claude API key for model orchestration | `sk-ant-api03-...` |
| `OPENAI_API_KEY` | GPT-4 API key (optional fallback) | `sk-proj-...` |
| `SENTRY_DSN` | Sentry DSN for error logging | `https://...@sentry.io/...` |

---

## 3. Local Production Execution via Docker Compose

Run the entire production stack locally with a single command:

```bash
docker compose up --build -d
```

### Exposed Services
- **FastAPI API Server**: [http://localhost:8000](http://localhost:8000)
  - Interactive OpenAPI Docs: [http://localhost:8000/docs](http://localhost:8000/docs)
  - Readiness check: [http://localhost:8000/ready](http://localhost:8000/ready)
- **Streamlit Dashboard**: [http://localhost:8501](http://localhost:8501)
- **MLflow Tracking Dashboard**: [http://localhost:5000](http://localhost:5000)
- **PostgreSQL Database**: Port `5432`
- **Redis Cache/Broker**: Port `6379`

---

## 4. Cloud Deployment (Render / Railway / Fly.io)

### Option A: Railway (Recommended)
Railway is the easiest cloud provider to deploy multi-service Docker configurations.

1. **Create a New Project**:
   * Go to [Railway.app](https://railway.app/) and create a new project.
2. **Provision PostgreSQL and Redis**:
   * Click **+ New** ➔ **Database** ➔ **Add PostgreSQL**.
   * Click **+ New** ➔ **Database** ➔ **Add Redis**.
3. **Deploy MLflow Tracking Server**:
   * Click **+ New** ➔ **GitHub Repo** ➔ Select your repository.
   * Set start command to: `pip install mlflow && mlflow server --host 0.0.0.0 --port $PORT --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./artifacts`.
4. **Deploy FastAPI Backend Service**:
   * Deploy from your GitHub repository.
   * Add the following Environment Variables linking to provisioned databases:
     * `DATABASE_URL`: `${{Postgres.DATABASE_URL}}`
     * `REDIS_HOST`: `${{Redis.REDIS_HOST}}`
     * `REDIS_PORT`: `${{Redis.REDIS_PORT}}`
     * `MLFLOW_TRACKING_URI`: Link to MLflow service.
     * `JWT_SECRET`: Generate a secure random string.
     * `ENVIRONMENT`: `production`.
5. **Deploy Celery Worker Service**:
   * Deploy another instance of the GitHub repository.
   * Change start command to: `celery -A src.tasks.celery_app worker --loglevel=info`.
   * Add the identical environment variables from the FastAPI backend service.
6. **Deploy Streamlit Dashboard (Frontend)**:
   * Deploy another instance of the GitHub repository.
   * Change start command to: `streamlit run src/dashboard/app.py --server.port $PORT --server.address 0.0.0.0`.
   * Add environment variables:
     * `API_URL`: Link to your deployed FastAPI backend service.
     * `ENVIRONMENT`: `production`.

---

### Option B: Render
1. **Database**: Spin up a "Render PostgreSQL" instance. Copy the connection string.
2. **Redis**: Spin up a "Render Redis" instance. Copy the connection string.
3. **API & Frontend Web Services**:
   * Deploy the FastAPI backend as a **Web Service** with runtime `Docker` pointing to your Dockerfile.
   * Deploy the Streamlit frontend as a **Web Service** with runtime `Docker` and override Docker command to Streamlit run script.
4. **Background Tasks**: Deploy the Celery worker as a **Background Worker** service.
