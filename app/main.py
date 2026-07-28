"""
Application entrypoint. Wires up FastAPI, CORS, structured logging with
per-request correlation ids, global exception handling, DB initialization,
and mounts the versioned API router.
"""
import time

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.core.config import get_settings
from app.core.logging_config import configure_logging, new_request_id
from app.db.database import init_db
from app.api.v1.router import api_router
from app.utils.exceptions import AppException
from app.utils.logger import get_logger

settings = get_settings()
configure_logging()
logger = get_logger(__name__)

app = FastAPI(
    title=settings.APP_NAME,
    description="Production-oriented RAG backend: document intelligence, semantic search, "
                 "QA with citations, comparison, summarization, and TensorFlow-based classification.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def add_request_context(request: Request, call_next):
    rid = new_request_id()
    start = time.time()
    logger.info("--> {} {}", request.method, request.url.path)
    response = await call_next(request)
    duration_ms = round((time.time() - start) * 1000, 1)
    response.headers["X-Request-ID"] = rid
    logger.info("<-- {} {} ({} ms) status={}", request.method, request.url.path, duration_ms, response.status_code)
    return response


@app.exception_handler(AppException)
async def app_exception_handler(request: Request, exc: AppException):
    logger.warning("AppException: {}", exc.message)
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.message})


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    logger.exception("Unhandled exception")
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})


@app.on_event("startup")
def on_startup():
    init_db()
    logger.info("{} started (environment={})", settings.APP_NAME, settings.ENVIRONMENT)


@app.get("/", tags=["Health"])
def root():
    return {"status": "ok", "app": settings.APP_NAME, "version": "1.0.0"}


@app.get("/health", tags=["Health"])
def health():
    return {"status": "healthy"}


app.include_router(api_router, prefix=settings.API_V1_PREFIX)
