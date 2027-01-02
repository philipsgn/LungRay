"""Regression tests for provisional OOD profiles, telemetry and HF readiness."""
import json
from pathlib import Path
import shutil

import numpy as np
import pytest
from sqlalchemy import inspect

from app.backend.database import StudyRecord, StudyPredictionRecord, create_db_engine, init_database
from app.backend.repository import ClinicalRepository
from app.backend.schemas import MetricsSummaryResponse
from app.backend.v5_serving import V5_ID
from deploy.hf.start import ensure_database_ready, validate_serving_artifacts
from scripts.calibrate_per_model_ood import fit_bounds, scores, split_half
from src.safety.reject_policy import SafetyPolicy

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("model", [V5_ID, "convnext_tiny", "standard"])
def test_calibrated_profiles_and_provenance(model):
    report = json.loads((ROOT / "configs/ood_calibration_report.json").read_bytes())
    result = report["models"][model]
    path = ROOT / "configs/ood_thresholds.json"
    profile = json.loads(path.read_bytes())["profiles"][model]
    policy = SafetyPolicy(path, model_id=model)
    assert policy.ood_policy_status == profile["calibration_status"] == "provisional_multi_cohort_calibrated"
    assert profile == result["profile"]
    assert 0 < policy.energy_threshold < policy.energy_upper_threshold
    assert 0 < policy.entropy_threshold <= np.log(2)
    assert policy.energy_threshold == profile["energy_score"]["threshold"]
    assert policy.energy_upper_threshold == profile["energy_score"]["upper_threshold"]
    assert policy.entropy_threshold == profile["entropy_score"]["threshold"]
    assert report["bootstrap_replicates"] >= 1000
    for cohort in result["cohorts"].values():
        assert cohort["fit_n"] == cohort["eval_n"]
        assert 0 <= cohort["ci95"][0] <= cohort["eval_retention"] <= cohort["ci95"][1] <= 1
    assert len(result["probes"]) == 5
    assert result["p2_2_trigger"] == (not result["retention_target_met"] or result["score_rejected_rate"] < 1)
    legacy = SafetyPolicy()
    assert (legacy.energy_threshold, legacy.energy_upper_threshold, legacy.entropy_threshold) == (5.5, 24., .68)


def test_score_columns_saturation_and_fit_isolation():
    groups = np.repeat(np.arange(20), 2)
    mask = split_half(groups)
    assert mask.sum() == 20 and not set(groups[mask]) & set(groups[~mask])
    matrix = np.zeros((40, 15), dtype=np.float32)
    matrix[:, 14] = 1000
    x, _ = scores(V5_ID, matrix)
    np.testing.assert_allclose(x[:, 0], 14 * np.log(2))
    np.testing.assert_allclose(x[:, 2], np.log(2))
    before = fit_bounds([x[mask]])
    x[~mask] = 999
    assert fit_bounds([x[mask]]) == before
    matrix[:, 14] = 0
    matrix[:, 0] = 1
    y, info = scores("standard", matrix)
    assert np.isfinite(y).all() and info["ones"] == 40
    np.testing.assert_allclose(y[:, 0], -np.log(1e-7))


def test_telemetry_thresholds_and_denominators():
    engine = create_db_engine("sqlite:///:memory:")
    repo = ClinicalRepository(init_database(engine))
    assert repo.get_metrics_summary()["by_model"] == {}
    with repo.session_factory() as session:
        for model, n, latency, failures, evaluated in [
            ("boundary", 50, 2000., 1, 20), ("small", 19, 10., 19, 19),
            ("drift", 20, 2001., 2, 20), ("missing", 1, 20., 0, 0),
        ]:
            for i in range(n):
                safe = i != 0 or model == "missing"
                study = StudyRecord(id=f"{model}-{i}", model_id=model, image_sha256="0" * 64,
                    is_safe=safe, ood_decision="ACCEPT" if safe else "REJECT", report_is_blocked=not safe,
                    inference_ms=latency, in_lung_energy_ratio=(.79 if i < failures else .8) if i < evaluated else None)
                if model == "drift" and i < 3:
                    study.predictions.append(StudyPredictionRecord(head="head_b", pathology="Tuberculosis",
                        raw_prob=.9 if i == 1 else .1, confirm_threshold=.5,
                        operating_tier="CONFIRM" if i == 1 else "NORMAL"))
                session.add(study)
        session.commit()
    summary = repo.get_metrics_summary()
    response = MetricsSummaryResponse(**summary)
    assert response.total_studies == 90
    assert response.by_model["missing"].xai_audit_pass_rate is None
    assert response.by_model["missing"].tb_positive_rate is None
    drift = response.by_model["drift"]
    assert drift.count == drift.xai_evaluated_count == 20
    assert drift.p50_ms == drift.p95_ms == 2001.
    assert drift.ood_reject_rate == .05 and drift.xai_audit_pass_rate == .9
    assert drift.tb_positive_rate == .5 and drift.tb_evaluated_count == 2
    assert len(response.drift_alerts) == 3
    assert {a.model_id for a in response.drift_alerts} == {"drift"}
    assert {a.metric for a in response.drift_alerts} == {"latency_p95_ms", "ood_reject_rate", "xai_failure_rate"}
    engine.dispose()


def test_hf_bundle_and_hash_checks(tmp_path):
    allowed = (ROOT / "Dockerfile.hf.dockerignore").read_text().splitlines()
    assert {"!alembic/", "!alembic/**", "!alembic.ini", "!configs/v5_serving/", "!configs/v5_serving/**",
            "!configs/privacy/", "!configs/privacy/**", "!configs/model_registry.json"} <= set(allowed)
    requirements = (ROOT / "requirements.hf.txt").read_text().lower().splitlines()
    for dependency in ("sqlalchemy", "alembic"):
        assert any(line.startswith(dependency + ">=") for line in requirements)
    with pytest.raises(RuntimeError, match="model_registry.json"):
        validate_serving_artifacts(tmp_path)
    config = tmp_path / "configs"
    shutil.copytree(ROOT / "configs/v5_serving", config / "v5_serving")
    shutil.copytree(ROOT / "configs/privacy", config / "privacy")
    shutil.copytree(ROOT / "src/vendor", tmp_path / "src/vendor")
    for name in ("model_registry.json", "optimal_thresholds_20_11.json", "optimal_thresholds_convnext.json"):
        shutil.copyfile(ROOT / "configs" / name, config / name)
    validate_serving_artifacts(tmp_path)
    for artifact in (config / "v5_serving").glob("*.json"):
        original = artifact.read_bytes()
        artifact.write_bytes(original + b" ")
        with pytest.raises(RuntimeError, match="SHA-256"):
            validate_serving_artifacts(tmp_path)
        artifact.write_bytes(original)
    (config / "model_registry.json").write_text("{}")
    with pytest.raises(RuntimeError, match="model_registry.json"):
        validate_serving_artifacts(tmp_path)


def test_database_ready_idempotent(tmp_path, monkeypatch):
    url = f"sqlite:///{(tmp_path / 'hf.db').as_posix()}"
    monkeypatch.setenv("LUNGRAY_DATABASE_URL", url)
    with pytest.raises(RuntimeError, match="alembic.ini"):
        ensure_database_ready(tmp_path)
    ensure_database_ready(ROOT)
    ensure_database_ready(ROOT)
    engine = create_db_engine(url)
    assert {"studies", "study_predictions", "alembic_version"} <= set(inspect(engine).get_table_names())
    engine.dispose()


def test_record_study_xai_persists_failed_ratios_for_drift_alerts(tmp_path):
    url = f"sqlite:///{(tmp_path / 'xai_telemetry.db').as_posix()}"
    engine = create_db_engine(url)
    repo = ClinicalRepository(init_database(engine, auto_create=True))
    for i in range(20):
        img = f"case-{i}".encode()
        sid, _, _ = repo.record_prediction(
            prediction_payload={
                "active_model": "standard",
                "inference_time_ms": 100.0,
                "safety": {"decision": "ACCEPT", "is_safe": True, "energy_score": 6.0, "entropy_score": 0.4},
                "head_a_prediction": {"Effusion": 0.1},
                "head_b_tb_screening": {"tb_probability": 0.1, "threshold": 0.5, "is_positive": False},
                "report": {"status": "GENERATED", "is_blocked": False},
            },
            image_bytes=img,
            filename=f"{i}.png",
            request_id=f"req-{i}",
            calibration_version="model_native_threshold",
            operating_thresholds={},
        )
        passed = i >= 2
        ratio = 0.88 if passed else 0.42
        assert repo.record_study_xai(sid, img, ratio, passed, model_id="standard") is True
    summary = MetricsSummaryResponse(**repo.get_metrics_summary())
    model_stats = summary.by_model["standard"]
    assert model_stats.xai_evaluated_count == 20
    assert model_stats.xai_audit_pass_rate == pytest.approx(0.90)
    assert any(a.model_id == "standard" and a.metric == "xai_failure_rate" for a in summary.drift_alerts)
    # Invalid/contradictory audit (ratio >= 0.80 with audit_pass=False) is still rejected as None
    bad_img = b"contradictory"
    bad_sid, _, _ = repo.record_prediction(
        prediction_payload={
            "active_model": "standard",
            "inference_time_ms": 100.0,
            "safety": {"decision": "ACCEPT", "is_safe": True, "energy_score": 6.0, "entropy_score": 0.4},
            "head_a_prediction": {"Effusion": 0.1},
            "report": {"status": "GENERATED", "is_blocked": False},
        },
        image_bytes=bad_img,
        filename="bad.png",
        request_id="req-bad",
        calibration_version="model_native_threshold",
        operating_thresholds={},
    )
    assert repo.record_study_xai(bad_sid, bad_img, 0.91, False, model_id="standard") is True
    assert repo.get_study_safety(bad_sid)["in_lung_energy_ratio"] is None
    engine.dispose()


def test_dockerfile_hf_enforces_production_env_and_healthy_check():
    dockerfile = (ROOT / "Dockerfile.hf").read_text(encoding="utf-8")
    assert "LUNGRAY_ENV=production" in dockerfile
    assert "status')=='healthy'" in dockerfile or 'status")=="healthy"' in dockerfile

