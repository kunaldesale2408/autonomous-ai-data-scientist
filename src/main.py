import os
import time
import sentry_sdk
from sentry_sdk.integrations.fastapi import FastApiIntegration
from fastapi import FastAPI, Depends, status, Request
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.base import BaseHTTPMiddleware
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from sqlalchemy import text
import redis.asyncio as aioredis

from src.config import settings
from src.logger import logger
from src.database import engine, Base, AsyncSessionLocal
from src.auth.router import router as auth_router
from src.ingestion.router import router as datasets_router
from src.serving.router import router as serving_router
from src.auth.models import User, UserRole, PredictionLog
from src.auth.security import check_role, get_current_user
from src.limiter import limiter

# Sentry setup
if settings.SENTRY_DSN:
    sentry_sdk.init(
        dsn=settings.SENTRY_DSN,
        integrations=[FastApiIntegration()],
        traces_sample_rate=1.0,
        profiles_sample_rate=1.0,
        environment=settings.ENVIRONMENT
    )
    logger.info("Sentry initialization successful.")

app = FastAPI(
    title="Autonomous AI Data Scientist Platform",
    description="Enterprise-grade AutoML platform orchestrated via LangGraph.",
    version="0.1.0",
    docs_url="/docs",
    redoc_url="/redoc"
)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# Custom Middleware for request/response logging
class RequestResponseLoggingMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        start_time = time.time()
        client_host = request.client.host if request.client else "unknown"
        logger.info(f"Incoming Request: {request.method} {request.url.path} from client {client_host}")
        try:
            response = await call_next(request)
            duration = time.time() - start_time
            logger.info(
                f"Completed Request: {request.method} {request.url.path} - Status: {response.status_code} - Duration: {duration:.4f}s"
            )
            response.headers["X-Process-Time"] = f"{duration:.4f}s"
            return response
        except Exception as e:
            duration = time.time() - start_time
            logger.exception(
                f"Failed Request: {request.method} {request.url.path} - Error: {str(e)} - Duration: {duration:.4f}s"
            )
            raise

app.add_middleware(RequestResponseLoggingMiddleware)

# CORS Configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

# Attach Routers
app.include_router(auth_router, prefix="/api/v1")
app.include_router(datasets_router, prefix="/api/v1")
app.include_router(serving_router, prefix="/api/v1")

@app.on_event("startup")
async def on_startup():
    """Startup events, initializing schemas for development environment."""
    logger.info("Initializing relational schemas on startup...")
    async with engine.begin() as conn:
        # In a real production system we use Alembic, but this ensures schemas exist instantly
        await conn.run_sync(Base.metadata.create_all)
    logger.info("Database schema initialized successfully.")

@app.get("/health", tags=["Health"])
async def health_check():
    """Public health check endpoint."""
    return {"status": "healthy", "environment": settings.ENVIRONMENT}

@app.get("/ready", tags=["Health"])
async def ready_check():
    """Verify that the database and Cache queue are responsive."""
    db_ok = False
    try:
        async with AsyncSessionLocal() as session:
            await session.execute(text("SELECT 1"))
        db_ok = True
    except Exception as e:
        logger.error(f"Readiness check failed: Database connection error: {e}")

    redis_ok = False
    try:
        r = aioredis.Redis(host=settings.REDIS_HOST, port=settings.REDIS_PORT, socket_timeout=2)
        await r.ping()
        await r.close()
        redis_ok = True
    except Exception as e:
        logger.error(f"Readiness check failed: Redis connection error: {e}")

    if not db_ok or not redis_ok:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={
                "status": "unready",
                "components": {
                    "database": "healthy" if db_ok else "unhealthy",
                    "redis": "healthy" if redis_ok else "unhealthy"
                }
            }
        )

    return {
        "status": "ready",
        "components": {
            "database": "healthy",
            "redis": "healthy"
        }
    }

# Protected Routes to demonstrate RBAC
@app.get(
    "/api/v1/admin-only",
    tags=["Role Verification"],
    dependencies=[Depends(check_role([UserRole.ADMIN]))]
)
async def admin_endpoint(current_user: User = Depends(get_current_user)):
    """Admin-only endpoint demonstrating strict RBAC permission gates."""
    return {
        "message": "Welcome, Administrator!",
        "user_email": current_user.email
    }

@app.get(
    "/api/v1/analyst-only",
    tags=["Role Verification"],
    dependencies=[Depends(check_role([UserRole.ADMIN, UserRole.ANALYST]))]
)
async def analyst_endpoint(current_user: User = Depends(get_current_user)):
    """Analyst-only endpoint allowing both Admin and Analyst roles."""
    return {
        "message": "Welcome, Analyst/Admin!",
        "user_email": current_user.email
    }

@app.get(
    "/api/v1/viewer-only",
    tags=["Role Verification"],
    dependencies=[Depends(check_role([UserRole.ADMIN, UserRole.ANALYST, UserRole.VIEWER]))]
)
async def viewer_endpoint(current_user: User = Depends(get_current_user)):
    """Viewer endpoint allowing access to all authorized roles."""
    return {
        "message": "Welcome, Viewer/Analyst/Admin!",
        "user_email": current_user.email
    }
