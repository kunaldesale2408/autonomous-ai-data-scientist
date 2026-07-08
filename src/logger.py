import sys
import logging
import json
from loguru import logger
from src.config import settings

def json_serializer(message) -> str:
    """Serialize loguru message to JSON for structured logging in production."""
    record = message.record
    log_record = {
        "timestamp": record["date"].isoformat(),
        "level": record["level"].name,
        "message": record["message"],
        "module": record["module"],
        "function": record["function"],
        "line": record["line"],
        "exception": None
    }
    
    if record["exception"]:
        log_record["exception"] = {
            "type": record["exception"].type.__name__,
            "value": str(record["exception"].value),
            "traceback": record["exception"].traceback.tb_frame.f_code.co_filename
        }
        
    return json.dumps(log_record) + "\n"

class InterceptHandler(logging.Handler):
    """Intercept standard logging calls and redirect them to Loguru."""
    def emit(self, record):
        try:
            level = logger.level(record.levelname).name
        except ValueError:
            level = record.levelno

        frame, depth = logging.currentframe(), 2
        while frame.f_code.co_filename == logging.__file__:
            frame = frame.f_back
            depth += 1

        logger.opt(depth=depth, exception=record.exc_info).log(level, record.getMessage())

def setup_logging():
    """Setup application logging configuration."""
    # Remove default loguru handler
    logger.remove()

    # Determine logging format based on environment
    if settings.ENVIRONMENT == "production":
        # Production: JSON structured logging to stdout
        logger.add(
            sys.stdout,
            serialize=True,
            format="{message}",
            level="INFO"
        )
    else:
        # Development: Beautiful, readable output to stdout
        logger.add(
            sys.stdout,
            colorize=True,
            format="<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
            level="DEBUG"
        )

    # Intercept standard library logging (e.g. uvicorn, celery)
    logging.basicConfig(handlers=[InterceptHandler()], level=0, force=True)
    
    # Silence verbose libraries
    for logger_name in ("uvicorn.access", "sqlalchemy.engine", "asyncio", "urllib3"):
        logging_logger = logging.getLogger(logger_name)
        logging_logger.handlers = [InterceptHandler()]
        logging_logger.propagate = False
        
    logger.info(f"Logging initialized in environment: {settings.ENVIRONMENT}")

# Trigger setup on import
setup_logging()
