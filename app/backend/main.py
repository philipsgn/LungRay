"""LungRay FastAPI microservice backend."""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import os
import time
import uuid
from contextvars import ContextVar
from typing import Any, Optional

from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Request, Response, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool
from starlette.formparsers import MultiPartException

from app.backend.database import create_db_engine, init_database
from app.backend.gradio_mount import execute_model
from app.backend.repository import (
    ClinicalRepository,
    build_operating_threshold_map,
    is_model_calibrated_v2,
    load_operating_thresholds,
)
from app.backend.schemas import (
    AuditResponse,
    ClinicianReviewRequest,
    ClinicianReviewResponse,
    ExplainResponse,
    HealthResponse,
    HitlExportResponse,
    MetricsSummaryResponse,
    ModelInfo,
    PredictionResponse,
    PrivacySummary,
    RagQueryRequest,
    RagQueryResponse,
    StudyDetailResponse,
    StudyListResponse,
)
from app.backend.services import LungRayService
from app.backend.v5_serving import V5_ID
from src.safety.privacy_gate import (
    EmbeddedMedDeidGate,
    PUBLIC_DISCLAIMER_EN,
    PUBLIC_DISCLAIMER_VI,
    PrivacyGateError,
    PrivacyGateOutcome,
    PrivacyStatus,
)
from src.safety.reject_policy import safety_bypass_allowed
from src.safety.rag_knowledge import query_clinical_rag

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
_current_request_id: ContextVar[str] = ContextVar("lungray_request_id", default="")

WRITE_ROLES = frozenset({"clinician", "radiologist", "admin"})
READ_ROLES = WRITE_ROLES | frozenset({"auditor", "viewer"})
_UPLOAD_CHUNK_BYTES = 1024 * 1024
_NO_STORE_HEADERS = {"Cache-Control": "no-store", "Pragma": "no-cache"}

try:
    from dotenv import load_dotenv

    load_dotenv(override=False)
except ImportError:  # pragma: no cover - optional in slim container images
    pass

service = LungRayService()
privacy_gate = EmbeddedMedDeidGate.from_env()
engine = create_db_engine()
session_factory = init_database(engine)
repository = ClinicalRepository(session_factory)
calibration_version, operating_thresholds = load_operating_thresholds()

try:
    repository.sync_model_registry(service.list_models(), calibration_version, operating_thresholds)
except Exception as exc:  # pragma: no cover - defensive startup fallback
    logger.warning("Initial model registry sync skipped: %s", exc)

app = FastAPI(
    title="LungRay FastAPI Backend",
    version=service.version,
    description="RESTful microservice for multi-task CXR inference, Grad-CAM, HITL audit persistence, and Corrective RAG.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


_UPLOAD_PROTECTED_PATHS = frozenset({"/api/v1/predict", "/api/v1/explain", "/api/v1/audit"})
_MULTIPART_OVERHEAD_BYTES = 512 * 1024


class _UploadTooLargeError(MultiPartException):
    """Raised when a streaming upload body exceeds the configured byte cap.

    Subclasses Starlette's ``MultiPartException`` so ``MultiPartParser.parse()``
    closes every spooled temporary upload file on early abort.
    """


def _upload_too_large_response(request_id: str) -> JSONResponse:
    resp = JSONResponse(
        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
        content={
            "code": "UPLOAD_TOO_LARGE",
            "message": "The uploaded file exceeds the maximum allowed size.",
            "reasons": ["UPLOAD_TOO_LARGE"],
        },
        headers=_NO_STORE_HEADERS,
    )
    resp.headers["X-Request-ID"] = request_id
    resp.headers["Access-Control-Allow-Origin"] = "*"
    resp.headers["Access-Control-Expose-Headers"] = "X-Request-ID"
    return resp


class _UploadSizeLimitMiddleware:
    """Pure ASGI middleware enforcing upload caps on both Content-Length and chunked bodies."""

    def __init__(self, asgi_app: Any) -> None:
        self.app = asgi_app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if (
            scope.get("type") != "http"
            or scope.get("method") != "POST"
            or scope.get("path") not in _UPLOAD_PROTECTED_PATHS
        ):
            await self.app(scope, receive, send)
            return

        raw_headers = list(scope.get("headers", []))
        headers = {k.lower(): v for k, v in raw_headers}
        raw_rid = headers.get(b"x-request-id")
        if raw_rid:
            request_id = raw_rid.decode("latin-1")
        else:
            request_id = str(uuid.uuid4())
            raw_headers.append((b"x-request-id", request_id.encode("latin-1")))
            scope["headers"] = raw_headers

        max_allowed = int(privacy_gate.max_upload_bytes) + int(_MULTIPART_OVERHEAD_BYTES)
        started = time.perf_counter()

        raw_cl = headers.get(b"content-length")
        if raw_cl:
            try:
                content_length = int(raw_cl)
            except ValueError:
                content_length = -1
            if content_length > max_allowed:
                elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
                logger.info(
                    json.dumps(
                        {
                            "event": "http_request",
                            "request_id": request_id,
                            "method": scope.get("method"),
                            "path": scope.get("path"),
                            "status_code": status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                            "duration_ms": elapsed_ms,
                        }
                    )
                )
                resp = _upload_too_large_response(request_id)
                await resp(scope, receive, send)
                return

        received = 0
        response_started = False
        too_large = False

        async def bounded_receive() -> dict[str, Any]:
            nonlocal received, too_large
            message = await receive()
            if message.get("type") == "http.request":
                chunk = message.get("body", b"")
                received += len(chunk)
                if received > max_allowed:
                    too_large = True
                    scope["_lungray_upload_too_large"] = True
                    raise _UploadTooLargeError("Upload too large")
            return message

        async def tracking_send(message: dict[str, Any]) -> None:
            nonlocal response_started
            if too_large:
                return
            if message.get("type") == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self.app(scope, bounded_receive, tracking_send)
        except _UploadTooLargeError:
            pass

        if too_large and not response_started:
            resp = _upload_too_large_response(request_id)
            await resp(scope, receive, send)


@app.middleware("http")
async def request_id_and_json_log_middleware(request: Request, call_next: Any) -> Any:
    """Attach/propagate X-Request-ID and emit JSON request logs."""
    request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
    request.state.request_id = request_id
    token = _current_request_id.set(request_id)
    started = time.perf_counter()
    try:
        response = await call_next(request)
    finally:
        _current_request_id.reset(token)
    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
    response.headers["X-Request-ID"] = request_id
    logged_status = (
        status.HTTP_413_REQUEST_ENTITY_TOO_LARGE
        if request.scope.get("_lungray_upload_too_large")
        else response.status_code
    )
    logger.info(
        json.dumps(
            {
                "event": "http_request",
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "status_code": logged_status,
                "duration_ms": elapsed_ms,
            }
        )
    )
    return response


app.add_middleware(_UploadSizeLimitMiddleware)


def _authenticate_request(request: Request, allowed_roles: frozenset[str]) -> tuple[str, str]:
    """Fail-closed authentication with server-bound roles (callers cannot self-elevate)."""
    clinician_key = (os.getenv("LUNGRAY_CLINICIAN_API_KEY") or "").strip()
    viewer_key = (os.getenv("LUNGRAY_VIEWER_API_KEY") or "").strip()
    demo_mode = (os.getenv("LUNGRAY_DEMO_MODE") or "").strip() == "1"
    requested_role = (request.headers.get("X-Clinician-Role") or "").strip().lower()

    if clinician_key or viewer_key:
        provided_key = (request.headers.get("X-API-Key") or "").strip()
        if not provided_key:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Valid X-API-Key is required to access clinical records.",
            )
        if clinician_key and hmac.compare_digest(provided_key, clinician_key):
            bound_role = "clinician"
        elif viewer_key and hmac.compare_digest(provided_key, viewer_key):
            bound_role = "viewer"
        else:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid X-API-Key.",
            )
        # Callers cannot escalate above their server-bound key role; only downgrade to viewer if requested.
        if requested_role and requested_role != bound_role:
            if requested_role in READ_ROLES and bound_role == "clinician" and requested_role == "viewer":
                bound_role = "viewer"
            else:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail=f"Requested role '{requested_role}' exceeds server-bound role '{bound_role}'.",
                )
        identity = f"api_key:{hashlib.sha256(provided_key.encode('utf-8')).hexdigest()[:12]}"
    elif demo_mode:
        bound_role = "viewer" if requested_role == "viewer" else "clinician"
        if requested_role and requested_role not in {"viewer", "clinician"}:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Role '{requested_role}' is not permitted in demo mode.",
            )
        identity = "demo_clinician" if bound_role == "clinician" else "demo_viewer"
    else:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required: configure LUNGRAY_CLINICIAN_API_KEY or set LUNGRAY_DEMO_MODE=1 for local demos.",
        )

    if bound_role not in allowed_roles:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Role '{bound_role}' is not permitted for this endpoint.",
        )
    return identity, bound_role


def _require_clinical_read(request: Request) -> tuple[str, str]:
    return _authenticate_request(request, READ_ROLES)


def _require_clinician_write(request: Request) -> tuple[str, str]:
    return _authenticate_request(request, WRITE_ROLES)


async def _read_upload_bounded(upload: UploadFile, max_bytes: int) -> bytes:
    buf = bytearray()
    while True:
        chunk = await upload.read(_UPLOAD_CHUNK_BYTES)
        if not chunk:
            break
        buf.extend(chunk)
        if len(buf) > max_bytes:
            raise PrivacyGateError(
                http_status=413,
                error_code="UPLOAD_TOO_LARGE",
                public_message="The uploaded file exceeds the maximum allowed size.",
                reason_codes=("UPLOAD_TOO_LARGE",),
            )
    return bytes(buf)


def _privacy_error_response(exc: PrivacyGateError) -> JSONResponse:
    return JSONResponse(
        status_code=exc.http_status,
        content=exc.to_public_payload(),
        headers=_NO_STORE_HEADERS,
    )


def _sanitize_upload(
    raw_bytes: bytes,
    *,
    privacy_receipt: str | None = None,
    expected_study_id: str | None = None,
) -> tuple[bytes, dict[str, Any] | None, PrivacyGateOutcome | None]:
    if privacy_receipt:
        try:
            verified = privacy_gate.verify_receipt(
                privacy_receipt,
                raw_bytes,
                expected_study_id=expected_study_id,
            )
            return raw_bytes, verified, None
        except PrivacyGateError as exc:
            # Only a legitimately signed, digest- and study-matched receipt whose TTL elapsed
            # may fall through to fresh fail-closed re-verification; all other errors block immediately.
            if exc.reason_codes != ("RECEIPT_EXPIRED",):
                raise
    outcome = privacy_gate.process(raw_bytes)
    if outcome.status is not PrivacyStatus.CLEAN or outcome.sanitized_png_bytes is None:
        raise PrivacyGateError(
            http_status=422,
            error_code="PRIVACY_BLOCKED",
            public_message="Unable to verify removal of identifying information. Analysis has stopped.",
            reason_codes=outcome.reasons or ("PRIVACY_BLOCKED",),
        )
    return outcome.sanitized_png_bytes, None, outcome


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    try:
        with engine.connect() as connection:
            database_ready = connection.exec_driver_sql("SELECT 1").scalar() == 1
    except Exception:
        database_ready = False
    loaded = list(service.models)
    gate_ready = bool(privacy_gate.is_ready)
    return HealthResponse(
        status="healthy" if database_ready and gate_ready and "standard" in loaded and service.registry else "degraded",
        database_ready=database_ready,
        privacy_gate_ready=gate_ready,
        models_loaded=loaded,
        registry_loaded=bool(service.registry),
        v5_available=V5_ID in loaded,
        device=str(service.device),
        version=service.version,
        active_checkpoint=getattr(service, "current_checkpoint", "checkpoints/best_model.pth"),
    )


@app.get("/api/v1/models", response_model=list[ModelInfo])
async def list_models() -> list[ModelInfo]:
    models = await run_in_threadpool(execute_model, service.list_models)
    enriched: list[ModelInfo] = []
    for m in models:
        model_id = str(m.get("id", ""))
        calibrated = is_model_calibrated_v2(model_id)
        op_map = (
            build_operating_threshold_map({}, operating_thresholds, is_calibrated_model=True)
            if calibrated
            else {}
        )
        enriched.append(ModelInfo(**{"operating_thresholds": op_map, **m}))
    return enriched


@app.post("/api/v1/models/reload")
async def reload_models() -> dict[str, Any]:
    try:
        result = await run_in_threadpool(execute_model, service.check_and_reload_checkpoints, refresh_v5=True)
        await run_in_threadpool(
            repository.sync_model_registry,
            service.list_models(),
            calibration_version,
            operating_thresholds,
        )
        return result
    except Exception as exc:
        logger.exception("Model hot-reloading failed")
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc))


@app.post("/api/v1/predict", response_model=PredictionResponse)
async def predict(
    request: Request,
    response: Response,
    file: UploadFile = File(...),
    model: str = Query(
        default="standard",
        description="Model ID returned by /api/v1/models, including standard and optional convnext_tiny; ConvNeXt uses validation-calibrated single-view T=1 scores",
    ),
    demo: bool = Query(default=False, description="Limit clinical output to NIH and TB"),
    failsafe_enabled: bool = Query(default=True, description="Whether OOD Fail-Safe policy is enforced"),
    tta_enabled: bool = Query(default=True, description="Use three test-time views"),
) -> Any:
    if not failsafe_enabled and not safety_bypass_allowed():
        raise HTTPException(status_code=403, detail="Safety bypass is disabled in production.")
    try:
        raw_bytes = await _read_upload_bounded(file, privacy_gate.max_upload_bytes)
        sanitized_bytes, _verified, outcome = await run_in_threadpool(_sanitize_upload, raw_bytes)
        assert outcome is not None and outcome.sanitized_sha256 is not None
        result = await run_in_threadpool(
            execute_model,
            service.predict,
            sanitized_bytes,
            model_name=model,
            failsafe_enabled=failsafe_enabled,
            tta_enabled=tta_enabled,
            **({"demo": True} if demo else {}),
        )
        request_id = getattr(request.state, "request_id", str(uuid.uuid4()))
        opaque_filename = f"{outcome.pseudonym_id}.png"
        study_id, effective_cal_ver, resolved_thresholds = await run_in_threadpool(
            repository.record_prediction,
            result,
            sanitized_bytes,
            opaque_filename,
            request_id,
            calibration_version,
            operating_thresholds,
        )
        receipt = privacy_gate.issue_receipt(
            sanitized_sha256=outcome.sanitized_sha256,
            pseudonym_id=outcome.pseudonym_id,
            input_format=outcome.input_format,
            redacted_regions=outcome.redacted_regions,
            study_id=study_id,
        )
        result["study_id"] = study_id
        result["calibration_version"] = effective_cal_ver
        result["operating_thresholds"] = resolved_thresholds
        result["privacy"] = PrivacySummary(
            status=outcome.status.value,
            input_format=outcome.input_format,
            pseudonym_id=outcome.pseudonym_id,
            redacted_regions=outcome.redacted_regions,
            profile_version=outcome.profile_version,
            disclaimer_vi=PUBLIC_DISCLAIMER_VI,
            disclaimer_en=PUBLIC_DISCLAIMER_EN,
        ).model_dump()
        result["sanitized_image_base64"] = base64.b64encode(sanitized_bytes).decode("ascii")
        result["privacy_receipt"] = receipt
        for k, v in _NO_STORE_HEADERS.items():
            response.headers[k] = v
        return PredictionResponse(**result)
    except PrivacyGateError as exc:
        return _privacy_error_response(exc)
    except ValueError:
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={"code": "INVALID_INPUT", "message": "Invalid image input."},
            headers=_NO_STORE_HEADERS,
        )
    except Exception:
        logger.exception("Prediction failed")
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"code": "INFERENCE_FAILED", "message": "Analysis failed unexpectedly."},
            headers=_NO_STORE_HEADERS,
        )


@app.post("/api/v1/explain", response_model=ExplainResponse)
async def explain(
    response: Response,
    file: UploadFile = File(...),
    target_head: str = Form(default="head_a"),
    target_class: int = Form(default=0),
    clinical_grounding: bool = Form(default=True),
    target_disease_name: str = Form(default=""),
    model: str = Form(default="standard"),
    study_id: Optional[str] = Form(default=None),
    privacy_receipt: Optional[str] = Form(default=None),
) -> Any:
    try:
        raw_bytes = await _read_upload_bounded(file, privacy_gate.max_upload_bytes)
        sanitized_bytes, _verified, _outcome = await run_in_threadpool(
            lambda: _sanitize_upload(
                raw_bytes,
                privacy_receipt=privacy_receipt,
                expected_study_id=study_id,
            )
        )
        result = await run_in_threadpool(
            execute_model,
            service.explain,
            sanitized_bytes,
            target_head=target_head,
            target_class=target_class,
            clinical_grounding=clinical_grounding,
            target_disease_name=target_disease_name,
            model_name=model,
        )
        if study_id and target_head in {"head_a", "head_b"}:
            await run_in_threadpool(
                repository.record_study_xai,
                study_id,
                sanitized_bytes,
                result.get("in_lung_energy_ratio"),
                result.get("audit_pass"),
                model_id=model,
            )
        for k, v in _NO_STORE_HEADERS.items():
            response.headers[k] = v
        return ExplainResponse(**result)
    except PrivacyGateError as exc:
        return _privacy_error_response(exc)
    except ValueError:
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={"code": "INVALID_INPUT", "message": "Invalid image input."},
            headers=_NO_STORE_HEADERS,
        )
    except Exception:
        logger.exception("Explainability failed")
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"code": "EXPLAIN_FAILED", "message": "Explanation generation failed."},
            headers=_NO_STORE_HEADERS,
        )


@app.post("/api/v1/audit", response_model=AuditResponse)
async def audit(
    response: Response,
    file: UploadFile = File(...),
    privacy_receipt: Optional[str] = Form(default=None),
) -> Any:
    try:
        raw_bytes = await _read_upload_bounded(file, privacy_gate.max_upload_bytes)
        sanitized_bytes, _verified, _outcome = await run_in_threadpool(
            lambda: _sanitize_upload(raw_bytes, privacy_receipt=privacy_receipt)
        )
        result = await run_in_threadpool(execute_model, service.audit, sanitized_bytes)
        for k, v in _NO_STORE_HEADERS.items():
            response.headers[k] = v
        return AuditResponse(**result)
    except PrivacyGateError as exc:
        return _privacy_error_response(exc)
    except ValueError:
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={"code": "INVALID_INPUT", "message": "Invalid image input."},
            headers=_NO_STORE_HEADERS,
        )
    except Exception:
        logger.exception("Shortcut audit failed")
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"code": "AUDIT_FAILED", "message": "Audit failed."},
            headers=_NO_STORE_HEADERS,
        )


@app.post("/api/v1/rag-query", response_model=RagQueryResponse)
async def rag_query(payload: RagQueryRequest) -> RagQueryResponse:
    """Execute the LangGraph Corrective RAG workflow, enforcing persisted study safety when linked."""
    rag_kwargs = payload.model_dump(exclude={"study_id"})
    if payload.study_id:
        persisted = await run_in_threadpool(repository.get_study_safety, payload.study_id)
        if persisted is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Study not found")
        rag_kwargs["is_safe"] = bool(payload.is_safe and persisted["strict_safe"])
        # A client may supply a caution, never upgrade a missing or failed audit.
        ratio = payload.in_lung_ratio
        if ratio is not None and ratio >= 0.80 and ratio != persisted["in_lung_energy_ratio"]:
            rag_kwargs["in_lung_ratio"] = None

    result = await run_in_threadpool(query_clinical_rag, **rag_kwargs, include_timing=True)
    request_id = _current_request_id.get() or str(uuid.uuid4())
    await run_in_threadpool(
        repository.record_rag_audit,
        payload.study_id,
        request_id,
        payload.question,
        result,
    )
    return RagQueryResponse(**result)


@app.get("/api/v1/studies", response_model=StudyListResponse)
async def list_studies(
    limit: int = Query(default=25, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    model_id: Optional[str] = Query(default=None),
    is_safe: Optional[bool] = Query(default=None),
    review_status: Optional[str] = Query(default=None),
    _auth: tuple[str, str] = Depends(_require_clinical_read),
) -> StudyListResponse:
    """Return persisted study audit history (authenticated read access required)."""
    result = await run_in_threadpool(
        repository.list_studies,
        limit=limit,
        offset=offset,
        model_id=model_id,
        is_safe=is_safe,
        review_status=review_status,
    )
    return StudyListResponse(**result)


@app.get("/api/v1/studies/{study_id}", response_model=StudyDetailResponse)
async def get_study(
    study_id: str,
    auth: tuple[str, str] = Depends(_require_clinical_read),
) -> StudyDetailResponse:
    """Return full provenance, predictions, and verified review chain (redacted for viewers)."""
    _identity, role = auth
    detail = await run_in_threadpool(repository.get_study, study_id, redact_for_viewer=(role not in WRITE_ROLES))
    if detail is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Study not found")
    return StudyDetailResponse(**detail)


@app.post(
    "/api/v1/studies/{study_id}/review",
    response_model=ClinicianReviewResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_study_review(
    study_id: str,
    payload: ClinicianReviewRequest,
    auth: tuple[str, str] = Depends(_require_clinician_write),
) -> ClinicianReviewResponse:
    """Append an immutable v2 SHA-256 hash-chained clinician review with server-derived identity."""
    reviewer_id, role = auth
    try:
        review = await run_in_threadpool(
            repository.append_clinician_review,
            study_id=study_id,
            status=payload.status,
            agreement=payload.agreement,
            impression=payload.impression,
            overrides=payload.overrides,
            reviewer_id=reviewer_id,
            reviewer_role=role,
        )
        return ClinicianReviewResponse(**review)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))
    except PermissionError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc))


@app.get("/api/v1/metrics/summary", response_model=MetricsSummaryResponse)
async def metrics_summary() -> MetricsSummaryResponse:
    """Return aggregate operational telemetry computed via SQL (no PII or study identifiers)."""
    summary = await run_in_threadpool(repository.get_metrics_summary)
    return MetricsSummaryResponse(**summary)


@app.get("/api/v1/exports/hitl-dataset", response_model=HitlExportResponse)
async def export_hitl_dataset(
    limit: int = Query(default=500, ge=1, le=5000),
    _auth: tuple[str, str] = Depends(_require_clinician_write),
) -> HitlExportResponse:
    """Export anonymized HITL feedback records (safe studies + verified hash chains only)."""
    try:
        data = await run_in_threadpool(repository.export_hitl_dataset, limit=limit)
        return HitlExportResponse(**data)
    except RuntimeError as exc:
        logger.exception("HITL export aborted due to hash chain integrity failure")
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc))
