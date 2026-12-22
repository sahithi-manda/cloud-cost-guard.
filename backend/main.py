from __future__ import annotations

from contextlib import asynccontextmanager
import os
from pathlib import Path

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.config import load_backend_settings
from backend.routers.accounts_router import router as accounts_router
from backend.routers.auth_router import router as auth_router
from backend.routers.monitoring_router import router as monitoring_router
from cloud_cost_guard.integrations.ml_client import MLClientError, MLServiceClient
from database.connection import init_db
from database.repositories.store import CostGuardRepository
from notifications.dispatcher import NotificationDispatcher


def create_backend_app(
    db_url: str | None = None,
    ml_service_url: str | None = None,
    ml_client: MLServiceClient | None = None,
    auth_secret: str | None = None,
    dispatcher: NotificationDispatcher | None = None,
) -> FastAPI:
    """Create the main Cloud Cost Guard backend FastAPI application."""
    settings = load_backend_settings(
        db_url=db_url,
        ml_service_url=ml_service_url,
        auth_secret=auth_secret,
    )

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        init_db(settings.db_url)
        application.state.settings = settings
        application.state.repo = CostGuardRepository(settings.db_url)
        managed_client = ml_client is None
        application.state.ml_client = (
            ml_client
            if ml_client is not None
            else MLServiceClient(base_url=settings.ml_service_url)
        )
        application.state.dispatcher = (
            dispatcher if dispatcher is not None else NotificationDispatcher(dry_run=True)
        )
        application.state.http_requests_total = 0
        application.state.pipeline_sync_count = 0
        yield
        if managed_client:
            application.state.ml_client.close()

    application = FastAPI(
        title="Cloud Cost Guard Platform API",
        version="1.0.0",
        description="Main application backend integrating AWS telemetry, Postgres/SQLite storage, ML engine (:8001), and alert notifications",
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:3000",
            "http://localhost:5173",
            "http://127.0.0.1:3000",
            "http://127.0.0.1:5173",
            "http://localhost:8000",
            "http://127.0.0.1:8000",
        ],
        allow_origin_regex=r"^(http://(localhost|127\.0\.0\.1):\d+|file://.*|null)$",
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.middleware("http")
    async def count_requests(request: Request, call_next):
        if hasattr(request.app.state, "http_requests_total"):
            request.app.state.http_requests_total += 1
        return await call_next(request)

    @application.get("/health")
    def health(request: Request) -> dict[str, object]:
        ml_ok = False
        try:
            ml_res = request.app.state.ml_client.health()
            ml_ok = ml_res.get("status") == "ok"
        except MLClientError:
            ml_ok = False
        return {
            "status": "ok",
            "database": "ready",
            "ml_engine_connected": ml_ok,
        }

    @application.get("/metrics")
    def prometheus_metrics(request: Request) -> Response:
        req_count = getattr(request.app.state, "http_requests_total", 0)
        sync_count = getattr(request.app.state, "pipeline_sync_count", 0)
        body = (
            "# HELP cloud_cost_guard_http_requests_total Total HTTP requests handled by backend.\n"
            "# TYPE cloud_cost_guard_http_requests_total counter\n"
            f"cloud_cost_guard_http_requests_total {req_count}\n"
            "# HELP cloud_cost_guard_pipeline_syncs_total Total completed ETL + ML pipeline sync runs.\n"
            "# TYPE cloud_cost_guard_pipeline_syncs_total counter\n"
            f"cloud_cost_guard_pipeline_syncs_total {sync_count}\n"
        )
        return Response(content=body, media_type="text/plain; version=0.0.4")

    application.include_router(auth_router)
    application.include_router(accounts_router)
    application.include_router(monitoring_router)

    frontend_dist = Path(
        os.getenv(
            "CLOUD_COST_GUARD_FRONTEND_DIST",
            str(Path(__file__).resolve().parent.parent / "frontend" / "dist"),
        )
    )
    index_file = frontend_dist / "index.html"
    assets_dir = frontend_dist / "assets"
    if assets_dir.exists():
        application.mount("/assets", StaticFiles(directory=str(assets_dir)), name="frontend-assets")
    if index_file.exists():

        @application.get("/", include_in_schema=False)
        def serve_desktop_dashboard() -> FileResponse:
            return FileResponse(index_file)

    return application


app = create_backend_app()
