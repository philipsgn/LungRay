"""Repository layer for persistent clinical studies, HITL reviews, telemetry, and RAG logs."""
from __future__ import annotations

import hashlib
import json
import math
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import and_, case, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import selectinload, sessionmaker

from app.backend.database import (
    ClinicianReviewRecord,
    ModelRegistryEntry,
    RagAuditLogRecord,
    StudyPredictionRecord,
    StudyRecord,
    utc_now,
)
from app.backend.v5_serving import V5_ID

DEFAULT_OPERATING_THRESHOLDS_PATH = Path("configs/operating_thresholds_v2.json")
FALLBACK_OPERATING_THRESHOLDS_PATH = Path("eval_results/phase_a_calibration/calibrated_thresholds_v2.json")

# Legacy served checkpoints (standard / convnext_tiny / ag_mtcnet) are NOT the Phase A v2 ensemble.
# Add a model_id here ONLY once its exact checkpoint SHA-256 and Platt transform pipeline are wired.
CALIBRATED_V2_MODEL_IDS: set[str] = set()
UNCALIBRATED_VERSION = "model_native_uncalibrated"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _iso_utc(dt: datetime) -> str:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat()


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(float(ordered[0]), 2)
    rank = (p / 100.0) * (len(ordered) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    weight = rank - lo
    interp = ordered[lo] * (1.0 - weight) + ordered[hi] * weight
    return round(float(interp), 2)


def _model_metrics(session) -> tuple[dict, list]:
    """All-time study rates, with latency bounded to the latest 1000 per model."""
    s, p = StudyRecord, StudyPredictionRecord
    accepted = and_(s.is_safe.is_(True), s.ood_decision == "ACCEPT")
    audit_ok = s.in_lung_energy_ratio.between(.80, 1.)
    counts = select(
        s.model_id, func.count(), func.sum(case((accepted, 1), else_=0)),
        func.count(s.in_lung_energy_ratio), func.sum(case((audit_ok, 1), else_=0)),
    ).group_by(s.model_id).order_by(s.model_id)
    # Count only available, thresholded TB decisions on unblocked studies.
    tb = select(
        s.model_id, func.count(), func.sum(case((p.operating_tier == "CONFIRM", 1), else_=0)),
    ).join(p, p.study_id == s.id).where(
        accepted, s.report_is_blocked.is_(False), p.head == "head_b",
        p.confirm_threshold.isnot(None), p.operating_tier != "UNAVAILABLE",
    ).group_by(s.model_id)
    tb_counts = {model: (n, positive) for model, n, positive in session.execute(tb)}
    ranked = select(s.model_id, s.inference_ms, func.row_number().over(
        partition_by=s.model_id, order_by=(s.created_at.desc(), s.id.desc())
    ).label("position")).subquery()
    times = {}
    for model, ms in session.execute(select(ranked.c.model_id, ranked.c.inference_ms).where(
            ranked.c.position <= 1000)):
        times.setdefault(model, []).append(float(ms))

    by_model, alerts = {}, []
    for model, count, safe, evaluated, passed in session.execute(counts):
        latencies = times.get(model, [])
        p95 = _percentile(latencies, 95)
        rejected = (count - safe) / count
        screened, positive = tb_counts.get(model, (0, 0))
        by_model[model] = {
            "count": count, "p50_ms": _percentile(latencies, 50), "p95_ms": p95,
            "ood_reject_rate": rejected, "xai_evaluated_count": evaluated,
            "xai_audit_pass_rate": passed / evaluated if evaluated else None,
            "tb_evaluated_count": screened, "tb_positive_rate": positive / screened if screened else None,
        }
        for metric, value, threshold, n, minimum in (
            ("latency_p95_ms", p95, 2000., len(latencies), 1),
            ("ood_reject_rate", rejected, .02, count, 20),
            ("xai_failure_rate", (evaluated - passed) / evaluated if evaluated else 0., .05, evaluated, 20),
        ):
            if n >= minimum and value > threshold:
                alerts.append(dict(model_id=model, metric=metric, value=value, threshold=threshold, count=n))
    return by_model, alerts


def is_model_calibrated_v2(model_id: str) -> bool:
    """Return True only when the model ID matches the Phase A Platt-L2 calibrated pipeline."""
    return model_id.strip() in CALIBRATED_V2_MODEL_IDS


def load_operating_thresholds(
    path: Path | None = None,
) -> tuple[str, dict[str, dict[str, float | None]]]:
    """Load Phase A Platt-L2 dual operating thresholds (`triage` / `confirm`)."""
    candidates = [path] if path is not None else [DEFAULT_OPERATING_THRESHOLDS_PATH, FALLBACK_OPERATING_THRESHOLDS_PATH]
    for candidate in candidates:
        if candidate is None or not candidate.exists():
            continue
        raw = json.loads(candidate.read_text(encoding="utf-8"))
        version = str(raw.get("calibration_version") or "phase_a_platt_l2_v2")
        if "triage_thresholds" in raw and "confirm_thresholds" in raw:
            triage_map = raw["triage_thresholds"]
            confirm_map = raw["confirm_thresholds"]
        elif "majority" in raw:
            triage_map = raw["majority"].get("triage_thresholds", {})
            confirm_map = raw["majority"].get("confirm_thresholds", {})
        else:
            continue
        all_keys = sorted(set(triage_map.keys()) | set(confirm_map.keys()))
        pairs: dict[str, dict[str, float | None]] = {}
        for disease in all_keys:
            t_val = triage_map.get(disease)
            c_val = confirm_map.get(disease)
            pairs[disease] = {
                "triage": float(t_val) if t_val is not None else None,
                "confirm": float(c_val) if c_val is not None else None,
            }
        return version, pairs
    return UNCALIBRATED_VERSION, {}


def resolve_dual_thresholds(
    pathology: str,
    model_thresholds: dict[str, float],
    operating_thresholds: dict[str, dict[str, float | None]],
    *,
    is_calibrated_model: bool = False,
) -> tuple[float | None, float | None, str]:
    """Resolve honest `(triage_threshold, confirm_threshold, provenance)` without inventing cutoffs."""
    if is_calibrated_model:
        pair = operating_thresholds.get(pathology) or {}
        t_raw = pair.get("triage")
        c_raw = pair.get("confirm")
        triage = round(float(t_raw), 6) if t_raw is not None else None
        confirm = round(float(c_raw), 6) if c_raw is not None else None
        if triage is not None and confirm is not None and confirm < triage:
            confirm = triage
        return triage, confirm, "phase_a_platt_l2_v2"

    native_raw = model_thresholds.get(pathology)
    native = round(float(native_raw), 6) if native_raw is not None else None
    return None, native, "model_native_threshold"


def classify_operating_tier(
    prob: float,
    triage_threshold: float | None,
    confirm_threshold: float | None,
) -> str:
    """Classify a probability into `CONFIRM`, `TRIAGE`, or `NORMAL` using only real thresholds."""
    if confirm_threshold is not None and prob >= confirm_threshold:
        return "CONFIRM"
    if triage_threshold is not None and prob >= triage_threshold:
        return "TRIAGE"
    return "NORMAL"


def build_operating_threshold_map(
    model_thresholds: dict[str, float],
    operating_thresholds: dict[str, dict[str, float | None]],
    *,
    is_calibrated_model: bool = False,
) -> dict[str, dict[str, Any]]:
    """Build honest per-disease `{triage, confirm, provenance}` map for API responses."""
    keys = (
        sorted(set(model_thresholds.keys()) | set(operating_thresholds.keys()))
        if is_calibrated_model
        else sorted(model_thresholds.keys())
    )
    resolved: dict[str, dict[str, Any]] = {}
    for disease in keys:
        if disease == "Tuberculosis":
            continue
        triage, confirm, provenance = resolve_dual_thresholds(
            disease,
            model_thresholds,
            operating_thresholds,
            is_calibrated_model=is_calibrated_model,
        )
        if triage is None and confirm is None:
            continue
        resolved[disease] = {"triage": triage, "confirm": confirm, "provenance": provenance}
    return resolved


def compute_review_hash(
    prev_hash: str,
    study_id: str,
    revision_no: int,
    status: str,
    agreement: str,
    impression: str,
    overrides_json: str,
    reviewer_id: str,
    reviewer_role: str,
    created_at_iso: str,
    hash_version: str = "v2",
) -> str:
    """Compute a deterministic tamper-evident SHA-256 link covering all audit-critical fields."""
    canonical = json.dumps(
        {
            "hash_version": hash_version,
            "prev_hash": prev_hash,
            "study_id": study_id,
            "revision_no": revision_no,
            "status": status,
            "agreement": agreement,
            "impression": impression,
            "overrides_json": overrides_json,
            "reviewer_id": reviewer_id,
            "reviewer_role": reviewer_role,
            "created_at": created_at_iso,
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return _sha256_text(canonical)


def verify_review_chain(reviews: list[ClinicianReviewRecord]) -> bool:
    """Verify sequential numbering, predecessor linkage, and recomputed SHA-256 integrity."""
    expected_prev = "GENESIS"
    for idx, rev in enumerate(reviews, start=1):
        if rev.revision_no != idx:
            return False
        if rev.prev_hash != expected_prev:
            return False
        recomputed = compute_review_hash(
            prev_hash=rev.prev_hash,
            study_id=rev.study_id,
            revision_no=rev.revision_no,
            status=rev.status,
            agreement=rev.agreement,
            impression=rev.impression,
            overrides_json=rev.overrides_json or "{}",
            reviewer_id=rev.reviewer_id,
            reviewer_role=rev.reviewer_role,
            created_at_iso=_iso_utc(rev.created_at),
            hash_version=rev.hash_version or "v2",
        )
        if recomputed != rev.record_hash:
            return False
        expected_prev = rev.record_hash
    return True


def _is_study_strictly_safe(study: StudyRecord) -> bool:
    """Require explicit ACCEPT, is_safe=True, and unblocked report."""
    return bool(study.is_safe and study.ood_decision == "ACCEPT" and not study.report_is_blocked)


def _is_study_xai_verified(study: StudyRecord) -> bool:
    """Require present, finite, and >= 80% in-lung Grad-CAM energy for clinical finalization."""
    ratio = study.in_lung_energy_ratio
    return ratio is not None and math.isfinite(ratio) and 0.80 <= ratio <= 1.0


class ClinicalRepository:
    """Thread-safe repository backing LungRay's persistent clinical audit trail."""

    def __init__(self, session_factory: sessionmaker) -> None:
        self.session_factory = session_factory

    def sync_model_registry(
        self,
        models: list[dict[str, Any]],
        calibration_version: str,
        operating_thresholds: dict[str, dict[str, float | None]],
    ) -> int:
        """Upsert active models with honest per-model calibration provenance."""
        now = utc_now()
        with self.session_factory() as session:
            seen_ids: set[str] = set()
            for model in models:
                model_id = str(model.get("id", "")).strip()
                if not model_id:
                    continue
                seen_ids.add(model_id)
                ckpt_path = str(model.get("checkpoint", ""))
                ckpt_sha = ""
                if ckpt_path and Path(ckpt_path).is_file():
                    try:
                        ckpt_sha = _sha256_bytes(Path(ckpt_path).read_bytes())
                    except OSError:
                        ckpt_sha = ""
                calibrated = is_model_calibrated_v2(model_id)
                model_cal_version = calibration_version if calibrated else UNCALIBRATED_VERSION
                resolved_pairs = (
                    build_operating_threshold_map({}, operating_thresholds, is_calibrated_model=True)
                    if calibrated
                    else {}
                )
                if model_id == V5_ID:
                    model_cal_version = model["calibration_version"]
                    resolved_pairs = model["operating_thresholds"]
                entry = session.execute(
                    select(ModelRegistryEntry).where(ModelRegistryEntry.model_id == model_id)
                ).scalar_one_or_none()
                if entry is None:
                    entry = ModelRegistryEntry(model_id=model_id)
                    session.add(entry)
                entry.display_name = str(model.get("name", model_id))
                entry.role = str(model.get("role", ""))
                entry.checkpoint_path = ckpt_path
                if ckpt_sha:
                    entry.checkpoint_sha256 = ckpt_sha
                entry.calibration_version = model_cal_version
                entry.operating_thresholds_json = json.dumps(resolved_pairs, sort_keys=True)
                entry.metrics_json = json.dumps(model.get("metrics", {}), sort_keys=True, default=str)
                entry.is_active = True
                entry.updated_at = now
            session.commit()
            return len(seen_ids)

    def record_prediction(
        self,
        prediction_payload: dict[str, Any],
        image_bytes: bytes,
        filename: str,
        request_id: str,
        calibration_version: str,
        operating_thresholds: dict[str, dict[str, float | None]],
    ) -> tuple[str, str, dict[str, dict[str, Any]]]:
        """Persist a study inference record with fail-closed safety & honest threshold provenance.

        Returns `(study_id, effective_calibration_version, resolved_operating_thresholds)`.
        """
        study_id = str(uuid.uuid4())
        safety = prediction_payload.get("safety") or {}
        report = prediction_payload.get("report") or {}
        model_id = str(prediction_payload.get("active_model") or "standard")
        model_thresholds = prediction_payload.get("head_a_thresholds") or {}
        head_a_probs = prediction_payload.get("head_a_prediction") or {}

        calibrated = is_model_calibrated_v2(model_id)
        effective_cal_version = calibration_version if calibrated else UNCALIBRATED_VERSION
        if model_id == V5_ID:
            # Already verified and calibrated by the unified adapter. Preserve nulls and precision.
            effective_cal_version = prediction_payload["calibration_version"]
            resolved_map = prediction_payload["operating_thresholds"]
        else:
            resolved_map = build_operating_threshold_map(
                model_thresholds, operating_thresholds, is_calibrated_model=calibrated,
            )

        # Fail closed on missing/ambiguous safety or bypassed decisions
        ood_decision = str(safety.get("decision") or "UNKNOWN")
        is_safe = bool(safety.get("is_safe") is True and ood_decision == "ACCEPT")
        report_is_blocked = report.get("is_blocked") is not False or report.get("status") != "GENERATED"
        report_status = str(report.get("status") or ("BLOCKED" if report_is_blocked else "GENERATED"))

        record = StudyRecord(
            id=study_id,
            request_id=request_id,
            image_sha256=_sha256_bytes(image_bytes),
            filename=(filename or "study.png")[:256],
            model_id=model_id,
            model_version=str(prediction_payload.get("model_display_name") or model_id)[:128],
            calibration_version=effective_cal_version,
            ood_decision=ood_decision,
            is_safe=is_safe,
            energy_score=float(safety["energy_score"]) if safety.get("energy_score") is not None else None,
            entropy_score=float(safety["entropy_score"]) if safety.get("entropy_score") is not None else None,
            inference_ms=float(prediction_payload.get("inference_time_ms") or 0.0),
            in_lung_energy_ratio=(
                float(prediction_payload["in_lung_energy_ratio"])
                if prediction_payload.get("in_lung_energy_ratio") is not None
                else None
            ),
            report_status=report_status,
            report_is_blocked=report_is_blocked,
            created_at=utc_now(),
        )
        strict_safe = is_safe and not report_is_blocked

        with self.session_factory() as session:
            session.add(record)
            for pathology, raw_prob in sorted(head_a_probs.items()):
                prob_val = float(raw_prob)
                pair = resolved_map.get(pathology, {})
                triage_thr, confirm_thr = pair.get("triage"), pair.get("confirm")
                provenance = pair.get("provenance", "model_native_threshold")
                fitted = calibrated or (model_id == V5_ID and pair.get("fitted")
                                        and prediction_payload.get("passes_executed", 0) > 0)
                if model_id == V5_ID and triage_thr is None and confirm_thr is None:
                    tier = "UNAVAILABLE"
                else:
                    tier = classify_operating_tier(prob_val, triage_thr, confirm_thr) if strict_safe else "NORMAL"
                session.add(
                    StudyPredictionRecord(
                        study_id=study_id,
                        head="head_a",
                        pathology=pathology,
                        raw_prob=prediction_payload.get("head_a_raw", {}).get(pathology, prob_val),
                        calibrated_prob=prob_val if fitted else None,
                        triage_threshold=triage_thr,
                        confirm_threshold=confirm_thr,
                        threshold_provenance=provenance,
                        operating_tier=tier,
                    )
                )
            head_b = prediction_payload.get("head_b_tb_screening") or {}
            if "tb_probability" in head_b:
                tb_prob = float(head_b["tb_probability"])
                tb_thr_raw = head_b.get("threshold")
                tb_thr = round(float(tb_thr_raw), 6) if tb_thr_raw is not None else None
                session.add(
                    StudyPredictionRecord(
                        study_id=study_id,
                        head="head_b",
                        pathology="Tuberculosis",
                        raw_prob=tb_prob,
                        calibrated_prob=None,
                        triage_threshold=None,
                        confirm_threshold=tb_thr,
                        threshold_provenance="unfitted" if model_id == V5_ID else "model_native_threshold",
                        operating_tier=(
                            "UNAVAILABLE" if model_id == V5_ID else
                            classify_operating_tier(tb_prob, None, tb_thr) if strict_safe else "NORMAL"
                        ),
                    )
                )
            session.commit()
        return study_id, effective_cal_version, resolved_map

    def record_study_xai(
        self,
        study_id: str,
        image_bytes: bytes,
        in_lung_energy_ratio: float | None,
        audit_pass: bool | None,
        *,
        model_id: str,
    ) -> bool:
        """Persist verified XAI energy onto a study ONLY if image SHA-256 matches and ratio is valid."""
        image_hash = _sha256_bytes(image_bytes)
        with self.session_factory() as session:
            study = session.get(StudyRecord, study_id)
            if study is None or study.image_sha256 != image_hash or study.model_id != model_id:
                return False
            if (
                isinstance(in_lung_energy_ratio, (int, float))
                and not isinstance(in_lung_energy_ratio, bool)
                and math.isfinite(float(in_lung_energy_ratio))
                and (
                    (audit_pass is True and 0.80 <= float(in_lung_energy_ratio) <= 1.0)
                    or (audit_pass is False and 0.0 <= float(in_lung_energy_ratio) < 0.80)
                )
            ):
                study.in_lung_energy_ratio = float(in_lung_energy_ratio)
            else:
                study.in_lung_energy_ratio = None
            session.commit()
            return True

    def get_study_safety(self, study_id: str) -> dict[str, Any] | None:
        """Return persisted safety state for a study, or None if not found."""
        with self.session_factory() as session:
            study = session.get(StudyRecord, study_id)
            if study is None:
                return None
            return {
                "id": study.id,
                "is_safe": bool(study.is_safe),
                "ood_decision": study.ood_decision,
                "report_is_blocked": bool(study.report_is_blocked),
                "in_lung_energy_ratio": study.in_lung_energy_ratio,
                "strict_safe": _is_study_strictly_safe(study),
            }

    @staticmethod
    def _serialize_review(review: ClinicianReviewRecord, *, redact: bool = False) -> dict[str, Any]:
        return {
            "id": review.id,
            "study_id": review.study_id,
            "revision_no": review.revision_no,
            "reviewer_id": "redacted" if redact else review.reviewer_id,
            "reviewer_role": review.reviewer_role,
            "status": review.status,
            "agreement": review.agreement,
            "impression": "" if redact else review.impression,
            "overrides": {} if redact else json.loads(review.overrides_json or "{}"),
            "hash_version": review.hash_version or "v2",
            "prev_hash": review.prev_hash,
            "record_hash": review.record_hash,
            "created_at": _iso_utc(review.created_at),
        }

    def list_studies(
        self,
        limit: int = 25,
        offset: int = 0,
        model_id: str | None = None,
        is_safe: bool | None = None,
        review_status: str | None = None,
    ) -> dict[str, Any]:
        """List persisted studies using SQL pagination, eager-loaded counts, and latest review status."""
        limit = max(1, min(int(limit), 100))
        offset = max(0, int(offset))
        with self.session_factory() as session:
            latest_rev_sq = (
                select(
                    ClinicianReviewRecord.study_id.label("study_id"),
                    func.max(ClinicianReviewRecord.revision_no).label("max_rev"),
                )
                .group_by(ClinicianReviewRecord.study_id)
                .subquery()
            )
            latest_rev = (
                select(
                    ClinicianReviewRecord.study_id.label("study_id"),
                    ClinicianReviewRecord.status.label("status"),
                    ClinicianReviewRecord.agreement.label("agreement"),
                    ClinicianReviewRecord.revision_no.label("revision_no"),
                )
                .join(
                    latest_rev_sq,
                    and_(
                        ClinicianReviewRecord.study_id == latest_rev_sq.c.study_id,
                        ClinicianReviewRecord.revision_no == latest_rev_sq.c.max_rev,
                    ),
                )
                .subquery()
            )

            filters: list[Any] = []
            if model_id:
                filters.append(StudyRecord.model_id == model_id)
            if is_safe is not None:
                filters.append(StudyRecord.is_safe == is_safe)
            if review_status:
                norm_status = review_status.upper()
                if norm_status == "UNREVIEWED":
                    filters.append(latest_rev.c.status.is_(None))
                else:
                    filters.append(latest_rev.c.status == norm_status)

            count_stmt = (
                select(func.count(StudyRecord.id))
                .select_from(StudyRecord)
                .outerjoin(latest_rev, StudyRecord.id == latest_rev.c.study_id)
            )
            if filters:
                count_stmt = count_stmt.where(*filters)
            total = int(session.execute(count_stmt).scalar_one())

            page_stmt = (
                select(
                    StudyRecord,
                    latest_rev.c.status,
                    latest_rev.c.agreement,
                    latest_rev.c.revision_no,
                )
                .outerjoin(latest_rev, StudyRecord.id == latest_rev.c.study_id)
                .order_by(StudyRecord.created_at.desc())
                .limit(limit)
                .offset(offset)
            )
            if filters:
                page_stmt = page_stmt.where(*filters)
            rows = session.execute(page_stmt).all()

            study_ids = [r[0].id for r in rows]
            tier_map: dict[str, dict[str, int]] = {}
            if study_ids:
                tier_rows = session.execute(
                    select(
                        StudyPredictionRecord.study_id,
                        StudyPredictionRecord.operating_tier,
                        func.count(StudyPredictionRecord.id),
                    )
                    .where(StudyPredictionRecord.study_id.in_(study_ids))
                    .group_by(StudyPredictionRecord.study_id, StudyPredictionRecord.operating_tier)
                ).all()
                for sid, tier, cnt in tier_rows:
                    tier_map.setdefault(sid, {})[tier] = int(cnt)

            items = [
                {
                    "id": study.id,
                    "request_id": study.request_id,
                    "image_sha256": study.image_sha256,
                    "filename": study.filename,
                    "model_id": study.model_id,
                    "model_version": study.model_version,
                    "calibration_version": study.calibration_version,
                    "ood_decision": study.ood_decision,
                    "is_safe": study.is_safe,
                    "inference_ms": study.inference_ms,
                    "report_status": study.report_status,
                    "report_is_blocked": study.report_is_blocked,
                    "confirm_count": tier_map.get(study.id, {}).get("CONFIRM", 0),
                    "triage_count": tier_map.get(study.id, {}).get("TRIAGE", 0),
                    "review_status": rev_status or "UNREVIEWED",
                    "review_agreement": rev_agreement,
                    "revision_count": int(rev_count or 0),
                    "created_at": _iso_utc(study.created_at),
                }
                for study, rev_status, rev_agreement, rev_count in rows
            ]
            return {"total": total, "limit": limit, "offset": offset, "items": items}

    def get_study(self, study_id: str, *, redact_for_viewer: bool = False) -> dict[str, Any] | None:
        """Retrieve complete study provenance, predictions, verified review chain, and RAG audit count."""
        with self.session_factory() as session:
            study = session.execute(
                select(StudyRecord)
                .where(StudyRecord.id == study_id)
                .options(selectinload(StudyRecord.predictions), selectinload(StudyRecord.reviews))
            ).scalar_one_or_none()
            if study is None:
                return None
            predictions = [
                {
                    "head": p.head,
                    "pathology": p.pathology,
                    "raw_prob": p.raw_prob,
                    "calibrated_prob": p.calibrated_prob,
                    "triage_threshold": p.triage_threshold,
                    "confirm_threshold": p.confirm_threshold,
                    "threshold_provenance": p.threshold_provenance,
                    "operating_tier": p.operating_tier,
                }
                for p in sorted(study.predictions, key=lambda r: (r.head, r.pathology))
            ]
            chain_ok = verify_review_chain(study.reviews)
            reviews = []
            for r in study.reviews:
                item = self._serialize_review(r)
                if redact_for_viewer:
                    item["reviewer_id"] = "redacted"
                    item["impression"] = ""
                    item["overrides"] = {}
                reviews.append(item)
            rag_count = session.execute(
                select(func.count(RagAuditLogRecord.id)).where(RagAuditLogRecord.study_id == study_id)
            ).scalar_one()
            return {
                "id": study.id,
                "request_id": study.request_id,
                "image_sha256": study.image_sha256,
                "filename": study.filename,
                "model_id": study.model_id,
                "model_version": study.model_version,
                "calibration_version": study.calibration_version,
                "ood_decision": study.ood_decision,
                "is_safe": study.is_safe,
                "energy_score": study.energy_score,
                "entropy_score": study.entropy_score,
                "inference_ms": study.inference_ms,
                "in_lung_energy_ratio": study.in_lung_energy_ratio,
                "report_status": study.report_status,
                "report_is_blocked": study.report_is_blocked,
                "created_at": _iso_utc(study.created_at),
                "predictions": predictions,
                "reviews": reviews,
                "chain_verified": chain_ok,
                "rag_audit_count": int(rag_count),
            }

    def append_clinician_review(
        self,
        study_id: str,
        status: str,
        agreement: str,
        impression: str,
        overrides: dict[str, Any],
        reviewer_id: str,
        reviewer_role: str,
    ) -> dict[str, Any]:
        """Append an immutable, v2 SHA-256 hash-chained clinician review revision.

        Enforces strict OOD / bypass / low-in-lung-energy lockouts and retries on
        concurrent revision_no collisions.
        """
        norm_status = status.strip().upper()
        norm_agreement = agreement.strip().upper()
        if norm_status not in {"DRAFT", "SIGNED", "OVERRIDDEN"}:
            raise ValueError(f"Unsupported review status: {norm_status}")
        if norm_agreement not in {"AGREE", "PARTIAL", "DISAGREE", "FALSE_POSITIVE"}:
            raise ValueError(f"Unsupported review agreement: {norm_agreement}")

        overrides_json = json.dumps(overrides or {}, sort_keys=True, ensure_ascii=False)
        for attempt in range(3):
            with self.session_factory() as session:
                stmt = select(StudyRecord).where(StudyRecord.id == study_id)
                if session.bind is not None and session.bind.dialect.name == "postgresql":
                    stmt = stmt.with_for_update()
                study = session.execute(stmt).scalar_one_or_none()
                if study is None:
                    raise KeyError(f"Study not found: {study_id}")

                strict_safe = _is_study_strictly_safe(study)
                if not strict_safe and norm_status in {"SIGNED", "OVERRIDDEN"}:
                    raise PermissionError(
                        "Cannot sign off or clinically override an OOD-rejected, bypassed, or safety-blocked study."
                    )
                if norm_status in {"SIGNED", "OVERRIDDEN"} and not _is_study_xai_verified(study):
                    raise PermissionError(
                        "Cannot finalize review or override without verified in-lung activation energy in [80%, 100%]."
                    )

                last_review = session.execute(
                    select(ClinicianReviewRecord)
                    .where(ClinicianReviewRecord.study_id == study_id)
                    .order_by(ClinicianReviewRecord.revision_no.desc())
                    .limit(1)
                ).scalar_one_or_none()
                revision_no = (last_review.revision_no + 1) if last_review else 1
                prev_hash = last_review.record_hash if last_review else "GENESIS"
                created_at = utc_now()
                created_iso = _iso_utc(created_at)
                record_hash = compute_review_hash(
                    prev_hash=prev_hash,
                    study_id=study_id,
                    revision_no=revision_no,
                    status=norm_status,
                    agreement=norm_agreement,
                    impression=impression,
                    overrides_json=overrides_json,
                    reviewer_id=reviewer_id,
                    reviewer_role=reviewer_role,
                    created_at_iso=created_iso,
                    hash_version="v2",
                )
                review = ClinicianReviewRecord(
                    id=str(uuid.uuid4()),
                    study_id=study_id,
                    revision_no=revision_no,
                    reviewer_id=reviewer_id,
                    reviewer_role=reviewer_role,
                    status=norm_status,
                    agreement=norm_agreement,
                    impression=impression,
                    overrides_json=overrides_json,
                    hash_version="v2",
                    prev_hash=prev_hash,
                    record_hash=record_hash,
                    created_at=created_at,
                )
                session.add(review)
                try:
                    session.commit()
                    session.refresh(review)
                    return self._serialize_review(review)
                except IntegrityError:
                    session.rollback()
                    if attempt == 2:
                        raise RuntimeError("Concurrent review conflict; please retry.")

        raise RuntimeError("Concurrent review conflict; please retry.")  # pragma: no cover

    def record_rag_audit(
        self,
        study_id: str | None,
        request_id: str,
        question: str,
        response_payload: dict[str, Any],
    ) -> str:
        """Record a Corrective RAG query execution in `rag_audit_logs`."""
        audit_id = str(uuid.uuid4())
        with self.session_factory() as session:
            valid_study_id = None
            if study_id and session.get(StudyRecord, study_id) is not None:
                valid_study_id = study_id
            log = RagAuditLogRecord(
                id=audit_id,
                study_id=valid_study_id,
                request_id=request_id,
                question_sha256=_sha256_text(question),
                status=str(response_payload.get("status") or "UNKNOWN"),
                synthesis_mode=str(response_payload.get("synthesis_mode") or "offline_extractive"),
                faithfulness_verified=bool(response_payload.get("faithfulness_verified", False)),
                hallucination_guard_triggered=bool(response_payload.get("hallucination_guard_triggered", False)),
                latency_ms=(
                    float(response_payload["latency_ms"])
                    if response_payload.get("latency_ms") is not None
                    else None
                ),
                created_at=utc_now(),
            )
            session.add(log)
            session.commit()
        return audit_id

    def get_metrics_summary(self) -> dict[str, Any]:
        """Compute live operational telemetry using SQL aggregations (no full ORM graph load)."""
        with self.session_factory() as session:
            total_studies = int(session.execute(select(func.count(StudyRecord.id))).scalar_one())
            safe_studies = int(
                session.execute(
                    select(func.count(StudyRecord.id)).where(
                        StudyRecord.is_safe.is_(True),
                        StudyRecord.ood_decision == "ACCEPT",
                    )
                ).scalar_one()
            )
            ood_rejected = total_studies - safe_studies

            # Bound latency percentile query to latest 1000 studies
            latencies = [
                float(val)
                for val in session.execute(
                    select(StudyRecord.inference_ms).order_by(StudyRecord.created_at.desc()).limit(1000)
                ).scalars().all()
                if val is not None
            ]

            tier_counts = {"CONFIRM": 0, "TRIAGE": 0, "NORMAL": 0}
            for tier, cnt in session.execute(
                select(StudyPredictionRecord.operating_tier, func.count(StudyPredictionRecord.id)).group_by(
                    StudyPredictionRecord.operating_tier
                )
            ).all():
                tier_counts[str(tier)] = int(cnt)

            # Agreement metrics ONLY count finalized reviews on strictly safe, XAI-verified studies with intact hash chains
            total_reviews = int(session.execute(select(func.count(ClinicianReviewRecord.id))).scalar_one())
            safe_reviewed_studies = session.execute(
                select(StudyRecord)
                .join(ClinicianReviewRecord, ClinicianReviewRecord.study_id == StudyRecord.id)
                .where(
                    ClinicianReviewRecord.status.in_(["SIGNED", "OVERRIDDEN"]),
                    StudyRecord.is_safe.is_(True),
                    StudyRecord.ood_decision == "ACCEPT",
                    StudyRecord.report_is_blocked.is_(False),
                    StudyRecord.in_lung_energy_ratio.isnot(None),
                    StudyRecord.in_lung_energy_ratio >= 0.80,
                    StudyRecord.in_lung_energy_ratio <= 1.0,
                )
                .distinct()
                .order_by(StudyRecord.created_at.desc())
                .limit(1000)
                .options(selectinload(StudyRecord.reviews))
            ).scalars().all()
            verified_agreements: list[str] = []
            tampered_excluded = 0
            for study in safe_reviewed_studies:
                if not verify_review_chain(study.reviews):
                    tampered_excluded += 1
                    continue
                finalized = [r for r in study.reviews if r.status in {"SIGNED", "OVERRIDDEN"}]
                if finalized:
                    verified_agreements.append(finalized[-1].agreement)
            reviewed_studies = len(verified_agreements)
            agree_count = sum(1 for agr in verified_agreements if agr == "AGREE")

            rag_total = int(session.execute(select(func.count(RagAuditLogRecord.id))).scalar_one())
            rag_blocked_ood = int(
                session.execute(
                    select(func.count(RagAuditLogRecord.id)).where(RagAuditLogRecord.status == "BLOCKED_OOD")
                ).scalar_one()
            )
            rag_guard = int(
                session.execute(
                    select(func.count(RagAuditLogRecord.id)).where(
                        RagAuditLogRecord.hallucination_guard_triggered.is_(True)
                    )
                ).scalar_one()
            )

            by_model, drift_alerts = _model_metrics(session)
            return {
                "by_model": by_model,
                "drift_alerts": drift_alerts,
                "total_studies": total_studies,
                "safe_studies": safe_studies,
                "ood_rejected_studies": ood_rejected,
                "ood_rejection_rate": round(ood_rejected / total_studies, 4) if total_studies else 0.0,
                "p50_inference_ms": _percentile(latencies, 50.0),
                "p95_inference_ms": _percentile(latencies, 95.0),
                "total_reviews": total_reviews,
                "reviewed_studies": reviewed_studies,
                "tampered_studies_excluded": tampered_excluded,
                "clinician_agreement_rate": round(agree_count / reviewed_studies, 4) if reviewed_studies else None,
                "tier_counts": tier_counts,
                "rag_queries_total": rag_total,
                "rag_blocked_ood_total": rag_blocked_ood,
                "rag_hallucination_guard_total": rag_guard,
            }

    def export_hitl_dataset(self, limit: int = 500) -> dict[str, Any]:
        """Export anonymized HITL feedback rows ONLY for safe studies with verified hash chains."""
        limit = max(1, min(int(limit), 5000))
        with self.session_factory() as session:
            finalized_sq = (
                select(
                    ClinicianReviewRecord.study_id.label("study_id"),
                    func.max(ClinicianReviewRecord.revision_no).label("max_rev"),
                )
                .join(StudyRecord, StudyRecord.id == ClinicianReviewRecord.study_id)
                .where(
                    ClinicianReviewRecord.status.in_(["SIGNED", "OVERRIDDEN"]),
                    StudyRecord.is_safe.is_(True),
                    StudyRecord.ood_decision == "ACCEPT",
                    StudyRecord.report_is_blocked.is_(False),
                    StudyRecord.in_lung_energy_ratio.isnot(None),
                    StudyRecord.in_lung_energy_ratio >= 0.80,
                    StudyRecord.in_lung_energy_ratio <= 1.0,
                )
                .group_by(ClinicianReviewRecord.study_id)
                .subquery()
            )
            study_ids = session.execute(
                select(finalized_sq.c.study_id).limit(limit)
            ).scalars().all()
            if not study_ids:
                return {"count": 0, "records": []}

            studies = session.execute(
                select(StudyRecord)
                .where(StudyRecord.id.in_(study_ids))
                .options(selectinload(StudyRecord.predictions), selectinload(StudyRecord.reviews))
            ).scalars().all()

            records: list[dict[str, Any]] = []
            for study in studies:
                if not verify_review_chain(study.reviews):
                    raise RuntimeError(f"Tampered review hash chain detected for study {study.id}.")
                finalized = [r for r in study.reviews if r.status in {"SIGNED", "OVERRIDDEN"}]
                if not finalized:
                    continue
                latest = finalized[-1]
                records.append(
                    {
                        "study_id": study.id,
                        "image_sha256": study.image_sha256,
                        "model_id": study.model_id,
                        "calibration_version": study.calibration_version,
                        "is_safe": study.is_safe,
                        "review_status": latest.status,
                        "agreement": latest.agreement,
                        "revision_no": latest.revision_no,
                        "hash_version": latest.hash_version or "v2",
                        "record_hash": latest.record_hash,
                        "overrides": json.loads(latest.overrides_json or "{}"),
                        "predictions": [
                            {
                                "head": p.head,
                                "pathology": p.pathology,
                                "raw_prob": p.raw_prob,
                                "calibrated_prob": p.calibrated_prob,
                                "threshold_provenance": p.threshold_provenance,
                                "operating_tier": p.operating_tier,
                            }
                            for p in study.predictions
                        ],
                    }
                )
            return {"count": len(records), "records": records}
