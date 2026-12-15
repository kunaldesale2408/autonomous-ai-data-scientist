from celery import Celery
from src.config import settings
from src.logger import logger

logger.info("Initializing Celery app with Redis broker...")
celery_app = Celery(
    "tasks",
    broker=settings.CELERY_BROKER_URL,
    backend=settings.CELERY_RESULT_BACKEND,
    include=["src.tasks.pipeline"],  # register pipeline tasks when the worker starts
)

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    task_track_started=True,
    task_time_limit=1800,  # 30 minutes max execution time
)

# Auto-discover tasks
celery_app.autodiscover_tasks(["src.tasks"])
