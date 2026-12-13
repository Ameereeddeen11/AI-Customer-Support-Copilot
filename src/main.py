"""FastAPI application entrypoint with lifespan management, health checks, and observability."""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass

from fastapi import FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from src.agent import SupportAgent
from src.config import Settings, get_settings
from src.exceptions import (
    ConfigurationError,
    CopilotError,
    LLMProviderError,
    LLMTimeoutError,
    OrderDatabaseError,
    VectorStoreError,
)
from src.index_data import index_documents
from src.llm import LLMClient, create_llm_client
from src.logging_utils import configure_logging, request_id_var
from src.order_db import check_orders_db_health, init_orders_db
from src.rag_query import EmbeddingBackend, RAGService
from src.schemas import (
    ComponentHealth,
    ErrorResponse,
    HealthResponse,
    QuestionRequest,
    QuestionResponse,
    RetrievalSource,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class AppContainer:
    """Dependency container bound to app.state during lifespan startup."""

    settings: Settings
    rag_service: RAGService
    agent: SupportAgent


def _get_container(request: Request) -> AppContainer:
    container = getattr(request.app.state, "container", None)
    if not isinstance(container, AppContainer):
        raise ConfigurationError("Application container is not initialized.")
    return container


def create_app(
    settings: Settings | None = None,
    llm_client: LLMClient | None = None,
    embedder: EmbeddingBackend | None = None,
    auto_index: bool = True,
) -> FastAPI:
    """Create and configure the FastAPI Customer Support Copilot application."""

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI) -> AsyncIterator[None]:
        active_settings = settings or get_settings()
        configure_logging(active_settings.log_level)

        init_orders_db(db_path=active_settings.orders_db_path, seed=True)
        rag_service = RAGService(settings=active_settings, embedder=embedder)

        if auto_index and rag_service.collection_count() == 0:
            indexed = index_documents(
                settings=active_settings,
                embedder=embedder,
                reset=False,
            )
            rag_service.refresh_collection()
            logger.info(
                "Auto-indexed empty ChromaDB collection during startup",
                extra={"event": "startup_auto_index", "chunk_count": indexed},
            )

        active_llm = llm_client or create_llm_client(active_settings)
        agent = SupportAgent(
            settings=active_settings,
            rag_service=rag_service,
            llm_client=active_llm,
        )
        fastapi_app.state.container = AppContainer(
            settings=active_settings,
            rag_service=rag_service,
            agent=agent,
        )
        logger.info(
            "Customer Support Copilot started",
            extra={
                "event": "app_started",
                "provider": active_settings.llm_provider,
                "model": active_llm.model_name,
            },
        )
        yield
        logger.info("Customer Support Copilot shutting down", extra={"event": "app_stopped"})

    active_cfg = settings or get_settings()
    fastapi_app = FastAPI(
        title=active_cfg.app_name,
        description=(
            "Production-ready Customer Support Copilot combining RAG over product/FAQ docs "
            "with bounded agentic tool calling."
        ),
        version=active_cfg.app_version,
        lifespan=lifespan,
    )

    @fastapi_app.middleware("http")
    async def request_context_middleware(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        req_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        token = request_id_var.set(req_id)
        started = time.perf_counter()
        try:
            response = await call_next(request)
            response.headers["X-Request-ID"] = req_id
            latency_ms = round((time.perf_counter() - started) * 1000, 2)
            logger.info(
                "HTTP request completed",
                extra={
                    "event": "http_request",
                    "method": request.method,
                    "path": request.url.path,
                    "status_code": response.status_code,
                    "latency_ms": latency_ms,
                },
            )
            return response
        finally:
            request_id_var.reset(token)

    @fastapi_app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        _request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        req_id = request_id_var.get()
        payload = ErrorResponse(
            error="validation_error",
            message=str(exc.errors()),
            request_id=req_id,
        )
        return JSONResponse(status_code=422, content=payload.model_dump())

    @fastapi_app.exception_handler(LLMTimeoutError)
    async def llm_timeout_handler(_request: Request, exc: LLMTimeoutError) -> JSONResponse:
        req_id = request_id_var.get()
        logger.error("LLM timeout error", extra={"event": "llm_timeout", "error": str(exc)})
        payload = ErrorResponse(error="llm_timeout", message=str(exc), request_id=req_id)
        return JSONResponse(status_code=504, content=payload.model_dump())

    @fastapi_app.exception_handler(LLMProviderError)
    async def llm_provider_handler(_request: Request, exc: LLMProviderError) -> JSONResponse:
        req_id = request_id_var.get()
        logger.error("LLM provider error", extra={"event": "llm_provider_error", "error": str(exc)})
        payload = ErrorResponse(error="llm_provider_error", message=str(exc), request_id=req_id)
        return JSONResponse(status_code=502, content=payload.model_dump())

    @fastapi_app.exception_handler(CopilotError)
    async def copilot_error_handler(_request: Request, exc: CopilotError) -> JSONResponse:
        req_id = request_id_var.get()
        logger.error("Copilot service error", extra={"event": "copilot_error", "error": str(exc)})
        payload = ErrorResponse(error="service_unavailable", message=str(exc), request_id=req_id)
        return JSONResponse(status_code=503, content=payload.model_dump())

    @fastapi_app.exception_handler(Exception)
    async def unhandled_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
        req_id = request_id_var.get()
        logger.exception("Unhandled server exception", extra={"event": "unhandled_error"})
        payload = ErrorResponse(
            error="internal_server_error",
            message="An unexpected internal error occurred.",
            request_id=req_id,
        )
        return JSONResponse(status_code=500, content=payload.model_dump())

    @fastapi_app.get("/")
    def root(request: Request) -> dict[str, str]:
        container = _get_container(request)
        return {
            "status": "ok",
            "service": container.settings.app_name,
            "version": container.settings.app_version,
        }

    @fastapi_app.get("/health", response_model=HealthResponse)
    def health(request: Request) -> JSONResponse:
        container = _get_container(request)
        components: dict[str, ComponentHealth] = {}
        overall_ok = True

        try:
            chunk_count = container.rag_service.collection_count()
            if chunk_count > 0:
                components["chromadb"] = ComponentHealth(
                    status="ok",
                    details=f"{chunk_count} chunks indexed",
                )
            else:
                overall_ok = False
                components["chromadb"] = ComponentHealth(
                    status="degraded",
                    details="collection is empty (0 chunks)",
                )
        except VectorStoreError as exc:
            overall_ok = False
            components["chromadb"] = ComponentHealth(status="error", details=str(exc))

        try:
            order_count = check_orders_db_health(container.settings.orders_db_path)
            components["orders_db"] = ComponentHealth(
                status="ok",
                details=f"{order_count} orders available",
            )
        except OrderDatabaseError as exc:
            overall_ok = False
            components["orders_db"] = ComponentHealth(status="error", details=str(exc))

        payload = HealthResponse(
            status="ok" if overall_ok else "degraded",
            version=container.settings.app_version,
            llm_provider=container.settings.llm_provider,
            llm_model=container.agent.llm_client.model_name,
            components=components,
        )
        return JSONResponse(status_code=200 if overall_ok else 503, content=payload.model_dump())

    @fastapi_app.post("/ask", response_model=QuestionResponse)
    def ask_question(payload: QuestionRequest, request: Request) -> QuestionResponse:
        container = _get_container(request)
        result = container.agent.run(payload.question)
        return QuestionResponse(
            answer=result.answer,
            context=result.context,
            sources=[
                RetrievalSource(
                    doc_id=chunk.doc_id,
                    title=chunk.title,
                    doc_type=chunk.doc_type,
                    similarity=chunk.similarity,
                )
                for chunk in result.chunks
            ],
            tools_used=result.tools_used,
            fallback_triggered=result.fallback_triggered,
            provider=result.provider,
            latency_ms=result.latency_ms,
            request_id=request_id_var.get(),
        )

    return fastapi_app


app = create_app()
