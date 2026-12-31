"""Regression tests for LungRay's persistent DB, Alembic, server-bound RBAC, OOD/XAI lockout, calibration integrity, and HITL chain."""
from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import inspect

import app.backend.main as backend_main
from app.backend.database import (
    ClinicianReviewRecord,
    create_db_engine,
    init_database,
    normalize_database_url,
)
from app.backend.repository import (
    UNCALIBRATED_VERSION,
    ClinicalRepository,
    classify_operating_tier,
    load_operating_thresholds,
    resolve_dual_thresholds,
)


def _sample_png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("L", (64, 64), color=128).save(buf, format="PNG")
    return buf.getvalue()


def _fake_prediction_payload(
    *,
    is_safe: bool = True,
    decision: str | None = None,
    report_blocked: bool | None = None,
    in_lung_ratio: float | None = 0.91,
    model_id: str = "standard",
) -> dict[str, Any]:
    eff_decision = decision if decision is not None else ("ACCEPT" if is_safe else "REJECT")
    eff_blocked = report_blocked if report_blocked is not None else (not is_safe)
    return {
        "active_model": model_id,
        "model_display_name": "Standard CADx (Test)",
        "head_a_prediction": {
            "Atelectasis": 0.12,
            "Cardiomegaly": 0.62,
            "Effusion": 0.15,
            "Infiltration": 0.01,
            "Mass": 0.05,
            "Nodule": 0.03,
            "Pneumonia": 0.04,
            "Pneumothorax": 0.02,
            "Consolidation": 0.01,
            "Edema": 0.02,
            "Emphysema": 0.01,
            "Fibrosis": 0.01,
            "Pleural_Thickening": 0.02,
            "Hernia": 0.005,
        },
        "head_a_thresholds": {
            "Cardiomegaly": 0.45,
            "Effusion": 0.40,
            "Atelectasis": 0.42,
        },
        "head_b_tb_screening": {"tb_probability": 0.08, "threshold": 0.5, "is_positive": False},
        "head_c_covidx": {"available": False, "status": "RETIRED"},
        "inference_time_ms": 123.4,
        "in_lung_energy_ratio": in_lung_ratio,
        "tta_enabled": True,
        "passes_executed": 3,
        "calibration_temperature": 1.0,
        "safety": {
            "decision": eff_decision,
            "is_safe": is_safe,
            "energy_score": 0.12 if is_safe else 0.95,
            "entropy_score": 0.25 if is_safe else 0.88,
            "rejection_reasons": [] if is_safe else ["OOD_HIGH_ENERGY"],
        },
        "report": {
            "status": "BLOCKED" if eff_blocked else "GENERATED",
            "is_blocked": eff_blocked,
            "findings": [] if eff_blocked else ["Cardiomegaly"],
            "active_findings": [] if eff_blocked else ["Cardiomegaly"],
            "anatomical_locations": [] if eff_blocked else ["cardiac silhouette"],
            "icd10_codes": [] if eff_blocked else ["I51.7"],
            "impression": "Blocked." if eff_blocked else "Enlarged cardiac silhouette.",
            "recommendations": [],
            "disclaimer": "Draft AI report.",
        },
    }


def test_normalize_database_url_and_sqlalchemy14_postgres_engine() -> None:
    for raw in (
        "postgres://u:p@localhost:5432/db",
        "postgresql://u:p@localhost:5432/db",
        "postgresql+psycopg://u:p@localhost:5432/db",
    ):
        norm = normalize_database_url(raw)
        assert norm.startswith("postgresql+psycopg2://")
        eng = create_db_engine(raw)
        assert eng.dialect.name == "postgresql"
        eng.dispose()


def test_sqlite_startup_and_alembic_upgrade_downgrade_clean(tmp_path: Path) -> None:
    db_file = tmp_path / "alembic_startup.db"
    db_url = f"sqlite:///{db_file.as_posix()}"

    # init_database auto-upgrades uninitialized file-backed SQLite via Alembic
    eng0 = create_db_engine(db_url)
    init_database(eng0)
    assert "alembic_version" in set(inspect(eng0).get_table_names())
    eng0.dispose()

    # Subsequent `alembic upgrade head` must be a clean no-op (no table-already-exists)
    cfg = Config("alembic.ini")
    cfg.set_main_option("sqlalchemy.url", db_url)
    command.upgrade(cfg, "head")

    eng = create_db_engine(db_url)
    tables = set(inspect(eng).get_table_names())
    assert {
        "model_registry",
        "studies",
        "study_predictions",
        "clinician_reviews",
        "rag_audit_logs",
        "knowledge_chunks",
    }.issubset(tables)
    pred_cols = {c["name"]: c for c in inspect(eng).get_columns("study_predictions")}
    assert pred_cols["calibrated_prob"]["nullable"] is True
    assert pred_cols["triage_threshold"]["nullable"] is True
    assert "threshold_provenance" in pred_cols
    eng.dispose()

    command.downgrade(cfg, "base")
    eng2 = create_db_engine(db_url)
    assert "studies" not in set(inspect(eng2).get_table_names())
    eng2.dispose()


def test_honest_dual_thresholds_no_fabricated_cutoffs() -> None:
    version, pairs = load_operating_thresholds()
    assert version == "phase_a_platt_l2_v2"
    t_mass, c_mass, prov_mass = resolve_dual_thresholds(
        "Mass", {"Mass": 0.4}, pairs, is_calibrated_model=True
    )
    assert prov_mass == "phase_a_platt_l2_v2"
    assert t_mass is None
    assert c_mass is None

    t_leg, c_leg, prov_leg = resolve_dual_thresholds(
        "Cardiomegaly", {"Cardiomegaly": 0.45}, pairs, is_calibrated_model=False
    )
    assert prov_leg == "model_native_threshold"
    assert t_leg is None
    assert c_leg == 0.45

    assert classify_operating_tier(0.46, t_leg, c_leg) == "CONFIRM"
    assert classify_operating_tier(0.40, t_leg, c_leg) == "NORMAL"
    assert classify_operating_tier(0.99, None, None) == "NORMAL"


def test_api_server_bound_rbac_xai_lockout_tamper_telemetry_and_rag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_url = f"sqlite:///{(tmp_path / 'api_test.db').as_posix()}"
    eng = create_db_engine(db_url)
    sf = init_database(eng)
    repo = ClinicalRepository(sf)

    monkeypatch.setattr(backend_main, "repository", repo)
    monkeypatch.delenv("LUNGRAY_CLINICIAN_API_KEY", raising=False)
    monkeypatch.delenv("LUNGRAY_VIEWER_API_KEY", raising=False)
    monkeypatch.delenv("LUNGRAY_DEMO_MODE", raising=False)

    next_payload: dict[str, Any] = _fake_prediction_payload(is_safe=True)
    monkeypatch.setattr(backend_main.service, "predict", lambda _b, **_kw: dict(next_payload))

    client = TestClient(backend_main.app)

    # 1. Safe predict returns honest uncalibrated provenance
    r1 = client.post(
        "/api/v1/predict?model=standard",
        headers={"X-Request-ID": "req-safe-001"},
        files={"file": ("cxr_safe.png", _sample_png_bytes(), "image/png")},
    )
    assert r1.status_code == 200
    assert r1.headers["X-Request-ID"] == "req-safe-001"
    study_safe = r1.json()["study_id"]
    assert r1.json()["calibration_version"] == UNCALIBRATED_VERSION
    assert r1.json()["operating_thresholds"]["Cardiomegaly"]["triage"] is None

    # 2. Fail-closed auth without keys or LUNGRAY_DEMO_MODE=1
    assert client.get("/api/v1/studies").status_code == 401
    assert client.post(f"/api/v1/studies/{study_safe}/review", json={"status": "SIGNED"}).status_code == 401
    assert client.get("/api/v1/exports/hitl-dataset").status_code == 401

    # 3. Server-bound keys (clinician vs read-only viewer)
    monkeypatch.setenv("LUNGRAY_CLINICIAN_API_KEY", "clinician-secret")
    monkeypatch.setenv("LUNGRAY_VIEWER_API_KEY", "viewer-secret")
    clin_hdr = {"X-API-Key": "clinician-secret"}
    view_hdr = {"X-API-Key": "viewer-secret"}
    escalate_hdr = {"X-API-Key": "viewer-secret", "X-Clinician-Role": "clinician"}

    # Persist OOD, Bypassed, Low-XAI (0.20), and Missing-XAI (None) studies
    next_payload = _fake_prediction_payload(is_safe=False)
    study_ood = client.post("/api/v1/predict?model=standard", files={"file": ("ood.png", _sample_png_bytes(), "image/png")}).json()["study_id"]

    next_payload = _fake_prediction_payload(is_safe=True, decision="ACCEPT (Bypassed)", report_blocked=False)
    study_bypassed = client.post("/api/v1/predict?model=standard", files={"file": ("bypass.png", _sample_png_bytes(), "image/png")}).json()["study_id"]

    next_payload = _fake_prediction_payload(is_safe=True, in_lung_ratio=0.20)
    study_low_xai = client.post("/api/v1/predict?model=standard", files={"file": ("low.png", _sample_png_bytes(), "image/png")}).json()["study_id"]

    next_payload = _fake_prediction_payload(is_safe=True, in_lung_ratio=None)
    study_no_xai = client.post("/api/v1/predict?model=standard", files={"file": ("noxai.png", _sample_png_bytes(), "image/png")}).json()["study_id"]

    # Simulate a corrupted persisted study row with out-of-range XAI energy (1.2 > 1.0)
    next_payload = _fake_prediction_payload(is_safe=True, in_lung_ratio=0.90)
    study_bad_xai = client.post("/api/v1/predict?model=standard", files={"file": ("badxai.png", _sample_png_bytes(), "image/png")}).json()["study_id"]
    with sf() as session:
        from app.backend.database import StudyRecord

        bad_rec = session.get(StudyRecord, study_bad_xai)
        assert bad_rec is not None
        bad_rec.in_lung_energy_ratio = 1.2
        session.commit()

    # 4. Caller CANNOT escalate viewer key to clinician role via header
    assert client.get("/api/v1/studies", headers=escalate_hdr).status_code == 403
    assert client.post(f"/api/v1/studies/{study_safe}/review", headers=view_hdr, json={"status": "SIGNED"}).status_code == 403
    assert client.post(f"/api/v1/studies/{study_safe}/review", headers=escalate_hdr, json={"status": "SIGNED"}).status_code == 403

    # 5. ALL unsafe / bypassed / low-XAI / missing-XAI / invalid-range (>1.0) studies refuse BOTH SIGNED and OVERRIDDEN
    for sid in (study_ood, study_bypassed, study_low_xai, study_no_xai, study_bad_xai):
        assert client.post(f"/api/v1/studies/{sid}/review", headers=clin_hdr, json={"status": "SIGNED"}).status_code == 409
        assert client.post(f"/api/v1/studies/{sid}/review", headers=clin_hdr, json={"status": "OVERRIDDEN"}).status_code == 409

    # 5b. /explain binds verified XAI energy ONLY when image SHA-256 matches and audit_pass is True
    explain_stub: dict[str, Any] = {
        "active_model": "standard",
        "heatmap_base64": "AA==",
        "overlay_base64": "AA==",
        "target_head": "head_a",
        "target_class": 1,
        "in_lung_energy_ratio": 0.88,
        "audit_pass": False,
    }
    monkeypatch.setattr(backend_main.service, "explain", lambda _b, **_kw: dict(explain_stub))

    # audit_pass=False does NOT unlock study_no_xai
    r_exp_fail = client.post(
        "/api/v1/explain",
        files={"file": ("noxai.png", _sample_png_bytes(), "image/png")},
        data={"target_head": "head_a", "target_class": "1", "study_id": study_no_xai},
    )
    assert r_exp_fail.status_code == 200
    assert client.post(f"/api/v1/studies/{study_no_xai}/review", headers=clin_hdr, json={"status": "SIGNED"}).status_code == 409

    # mismatched image bytes do NOT unlock study_no_xai
    explain_stub["audit_pass"] = True
    other_buf = io.BytesIO()
    Image.new("L", (64, 64), color=200).save(other_buf, format="PNG")
    r_exp_mismatch = client.post(
        "/api/v1/explain",
        files={"file": ("other.png", other_buf.getvalue(), "image/png")},
        data={"target_head": "head_a", "target_class": "1", "study_id": study_no_xai},
    )
    assert r_exp_mismatch.status_code == 200
    assert client.post(f"/api/v1/studies/{study_no_xai}/review", headers=clin_hdr, json={"status": "SIGNED"}).status_code == 409

    # A different model or retired head cannot authorize this study.
    for model, head in [("resnet50", "head_a"), ("standard", "head_c")]:
        response = client.post(
            "/api/v1/explain", files={"file": ("noxai.png", _sample_png_bytes(), "image/png")},
            data={"target_head": head, "model": model, "study_id": study_no_xai},
        )
        assert response.status_code == 200
        assert client.post(f"/api/v1/studies/{study_no_xai}/review", headers=clin_hdr, json={"status": "SIGNED"}).status_code == 409

    # matching image + audit_pass=True + valid ratio=0.88 DOES persist and unlock review
    r_exp_ok = client.post(
        "/api/v1/explain",
        files={"file": ("noxai.png", _sample_png_bytes(), "image/png")},
        data={"target_head": "head_a", "target_class": "1", "study_id": study_no_xai},
    )
    assert r_exp_ok.status_code == 200
    rev_xai = client.post(f"/api/v1/studies/{study_no_xai}/review", headers=clin_hdr, json={"status": "SIGNED", "agreement": "AGREE"})
    assert rev_xai.status_code == 201

    # DRAFT on OOD stays excluded from export & agreement metrics
    assert client.post(f"/api/v1/studies/{study_ood}/review", headers=clin_hdr, json={"status": "DRAFT", "agreement": "DISAGREE"}).status_code == 201

    # 6. Safe, XAI-verified study accepts immutable v2 hash-chained reviews
    rev1 = client.post(
        f"/api/v1/studies/{study_safe}/review",
        headers=clin_hdr,
        json={"status": "SIGNED", "agreement": "AGREE", "impression": "Private clinical note."},
    )
    assert rev1.status_code == 201
    d1 = rev1.json()
    assert d1["reviewer_id"].startswith("api_key:")
    assert d1["hash_version"] == "v2"
    assert d1["prev_hash"] == "GENESIS"

    # Viewer receives redacted review fields on GET /api/v1/studies/{id}
    viewer_detail = client.get(f"/api/v1/studies/{study_safe}", headers=view_hdr).json()
    assert viewer_detail["reviews"][0]["impression"] == ""
    assert viewer_detail["reviews"][0]["reviewer_id"] == "redacted"
    assert viewer_detail["reviews"][0]["overrides"] == {}

    # Clinician receives unredacted detail & verified chain
    clin_detail = client.get(f"/api/v1/studies/{study_safe}", headers=clin_hdr).json()
    assert clin_detail["chain_verified"] is True
    assert clin_detail["reviews"][0]["impression"] == "Private clinical note."
    assert all(p["calibrated_prob"] is None for p in clin_detail["predictions"])

    # 7. RAG enforces persisted OOD safety & rejects unknown study_id with 404
    assert client.post("/api/v1/rag-query", json={"question": "cardiomegaly", "is_safe": True, "study_id": "missing-id"}).status_code == 404
    assert client.post("/api/v1/rag-query", json={"question": "cardiomegaly", "is_safe": True, "study_id": study_ood}).json()["status"] == "BLOCKED_OOD"

    # 8. Intact HITL export works and metrics count both verified reviews (study_safe + study_no_xai)
    assert client.get("/api/v1/exports/hitl-dataset", headers=clin_hdr).json()["count"] == 2
    m_ok = client.get("/api/v1/metrics/summary").json()
    assert m_ok["reviewed_studies"] == 2
    assert m_ok["tampered_studies_excluded"] == 0
    assert m_ok["clinician_agreement_rate"] == 1.0

    # 9. Tampered review aborts export (500) AND is excluded from agreement telemetry!
    with sf() as session:
        rec = session.get(ClinicianReviewRecord, d1["id"])
        assert rec is not None
        rec.impression = "TAMPERED"
        session.commit()
    assert client.get("/api/v1/exports/hitl-dataset", headers=clin_hdr).status_code == 500
    m_tamp = client.get("/api/v1/metrics/summary").json()
    assert m_tamp["reviewed_studies"] == 1
    assert m_tamp["tampered_studies_excluded"] == 1
    assert m_tamp["clinician_agreement_rate"] == 1.0
    eng.dispose()
