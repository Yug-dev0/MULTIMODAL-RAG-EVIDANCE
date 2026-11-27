import os
import time
import uuid
from dotenv import load_dotenv

# Load environment variables from .env if present
load_dotenv(os.path.join(os.path.dirname(__file__), "../../.env"))
load_dotenv(os.path.join(os.path.dirname(__file__), "../.env"))

import logging
from fastapi import FastAPI, Depends, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

logger = logging.getLogger(__name__)
from app.api.ingest import router as ingest_router
from app.api.query import router as query_router
from app.api.compare import router as compare_router
from app.api.graph import router as graph_router
from app.api.assets import router as assets_router
from app.api.dashboard import router as dashboard_router
from app.api.sessions import router as sessions_router
from app.api.auth import get_current_user

app = FastAPI(title="Multimodal RAG Pipeline")


@app.middleware("http")
async def correlation_id_middleware(request: Request, call_next):
    req_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
    request.state.request_id = req_id
    response = await call_next(request)
    response.headers["X-Request-ID"] = req_id
    return response


@app.middleware("http")
async def response_timing_middleware(request: Request, call_next):
    start_time = time.perf_counter()
    response = await call_next(request)
    duration_ms = (time.perf_counter() - start_time) * 1000.0
    response.headers["X-Response-Time-Ms"] = f"{duration_ms:.2f}"
    return response


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(ingest_router, dependencies=[Depends(get_current_user)])
app.include_router(query_router, dependencies=[Depends(get_current_user)])
app.include_router(compare_router, dependencies=[Depends(get_current_user)])
app.include_router(graph_router, dependencies=[Depends(get_current_user)])
app.include_router(dashboard_router, dependencies=[Depends(get_current_user)])
app.include_router(sessions_router, dependencies=[Depends(get_current_user)])

# Deliberately NOT behind get_current_user: citation thumbnails are rendered
# with plain <img src> tags (see EvidenceCard.tsx), which cannot attach an
# Authorization header. answer_synthesis.py generates thumbnail URLs as
# /assets?path=..., which this router validates against the media root before
# serving. The /media static mount below is kept too (some earlier commits'
# pages may still link to it directly) — both are safe, unauthenticated,
# read-only, and independently scoped to MEDIA_STORAGE_DIR.
app.include_router(assets_router)

MEDIA_DIR = os.environ.get("MEDIA_STORAGE_DIR", "./data/media")
os.makedirs(MEDIA_DIR, exist_ok=True)
app.mount("/media", StaticFiles(directory=MEDIA_DIR), name="media")


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.exception("Unhandled error on %s %s: %s", request.method, request.url.path, exc)
    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal Server Error",
            "message": "An unexpected server error occurred.",
            "path": request.url.path,
        },
    )


@app.get("/health")
async def health(detailed: bool = False):
    if not detailed:
        return {"status": "ok"}
    from app.storage.health import check_all_datastores
    datastores = await check_all_datastores()
    return {
        "status": datastores["status"],
        "services": {
            "api": "healthy",
            "postgres": datastores["postgres"],
            "neo4j": datastores["neo4j"],
        },
    }
