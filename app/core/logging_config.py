"""
Structured logging setup using loguru.
Every request gets a correlation id so a single user action can be traced
end-to-end across services (upload -> chunk -> embed -> index).
"""
import sys
import uuid
from contextvars import ContextVar

from loguru import logger

from app.core.config import get_settings

request_id_ctx: ContextVar[str] = ContextVar("request_id", default="-")


def _patch_record(record):
    record["extra"]["request_id"] = request_id_ctx.get()
    return True


def configure_logging() -> None:
    settings = get_settings()
    logger.remove()
    logger.add(
        sys.stdout,
        level=settings.LOG_LEVEL,
        filter=_patch_record,
        format=(
            "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | "
            "req_id={extra[request_id]} | <cyan>{name}</cyan>:<cyan>{function}</cyan> - <level>{message}</level>"
        ),
        backtrace=False,
        diagnose=False,
    )
    logger.add(
        "./data/app.log",
        level="INFO",
        rotation="5 MB",
        retention=5,
        filter=_patch_record,
    )


def new_request_id() -> str:
    rid = str(uuid.uuid4())[:8]
    request_id_ctx.set(rid)
    return rid
