"""Pydantic request/response schemas for the LungRay FastAPI backend."""
from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    database_ready: bool = False
    privacy_gate_ready: bool = False
    models_loaded: list[str] = Field(default_factory=list)
    registry_loaded: bool = False
    v5_available: bool = False
    status: str = Field(..., description="Service health status")
    device: str = Field(..., description="torch device used for inference")
    version: str = Field(..., description="API version")
    ood_failsafe_enabled: bool = Field(default=True, description="Whether OOD Fail-Safe policy is active")
    active_checkpoint: str = Field(default="checkpoints/best_model.pth", description="Active checkpoint path")


class PrivacySummary(BaseModel):
    status: str = Field(..., description="CLEAN after passing fail-closed privacy verification")
    input_format: str = Field(..., description="Detected format: dicom, png, jpeg, or webp")
    pseudonym_id: str = Field(..., description="Opaque pseudonymized case identifier")
    redacted_regions: int = Field(default=0, ge=0, description="Number of redacted pixel regions")
    profile_version: str = Field(..., description="Applied privacy profile version")
    disclaimer_vi: str = Field(default="")
    disclaimer_en: str = Field(default="")


class SafetyDecisionSchema(BaseModel):
    ood_policy_profile: str | None = None
    ood_policy_status: str | None = None
    decision: str = Field(..., description="ACCEPT or REJECT")
    is_safe: bool = Field(..., description="True if accepted, False if rejected")
    energy_score: float = Field(..., description="Sigmoid energy score")
    entropy_score: float = Field(..., description="Mean Shannon entropy")
    rejection_reasons: list[str] = Field(default_factory=list, description="List of rejection reasons")


class ReportResponse(BaseModel):
    status: str = Field(..., description="GENERATED or BLOCKED")
    is_blocked: bool = Field(..., description="Whether report was blocked by safety fail-safe")
    findings: list[str] = Field(default_factory=list)
    active_findings: list[str] = Field(default_factory=list)
    anatomical_locations: list[str] = Field(default_factory=list)
    icd10_codes: list[str] = Field(default_factory=list)
    impression: str = Field(default="")
    recommendations: list[str] = Field(default_factory=list)
    disclaimer: str = Field(default="")


class ModelInfo(BaseModel):
    ood_policy_profile: str | None = None
    ood_policy_status: str | None = None
    calibration_version: str | None = None
    id: str = Field(..., description="Model identifier ('standard', 'wsol', 'resnet50', 'ensemble', 'ag_mtcnet')")
    name: str = Field(..., description="Human-readable model name")
    role: str = Field(..., description="Clinical specialization and primary domain")
    checkpoint: str = Field(..., description="Underlying PyTorch weights checkpoint")
    metrics: dict[str, Any] = Field(default_factory=dict, description="Summary performance metrics")
    operating_thresholds: dict[str, dict[str, Any]] = Field(
        default_factory=dict,
        description="Per-pathology dual operating thresholds ({triage, confirm, provenance}); null when unavailable",
    )


class PredictionResponse(BaseModel):
    study_id: Optional[str] = Field(default=None, description="Persisted study UUID in the clinical audit DB")
    calibration_version: Optional[str] = Field(default=None, description="Calibration manifest bound to this exact model checkpoint")
    operating_thresholds: dict[str, dict[str, Any]] = Field(
        default_factory=dict,
        description="Per-pathology operating thresholds ({triage, confirm, provenance}); null when unavailable",
    )
    active_model: str = Field(default="standard", description="Model variant used for inference")
    model_display_name: str = Field(default="Standard CADx (SOTA AUC 0.91)", description="Model variant display title")
    head_a_prediction: dict[str, float] = Field(
        ..., description="Map of 14 NIH pathology names to predicted probabilities"
    )
    head_a_thresholds: dict[str, float | None] = Field(
        default_factory=dict,
        description="Calibrated per-pathology decision thresholds used by the active model",
    )
    head_b_tb_screening: dict = Field(
        ..., description="TB screening result with probability and binary flag"
    )
    head_c_covidx: dict = Field(
        ..., description="COVID-19 model probability, configured threshold, and clinical guardrail status"
    )
    inference_time_ms: float = Field(..., ge=0.0, description="Pure inference latency in ms")
    in_lung_energy_ratio: Optional[float] = Field(
        default=None, ge=0.0, le=1.0, description="COVID Grad-CAM energy fraction inside the trained lung mask when audited"
    )
    tta_enabled: bool = Field(default=True, description="Whether 3-pass clinical TTA was applied for domain robustness")
    passes_executed: int = Field(default=3, description="Number of clinical augmentation passes executed")
    calibration_temperature: float = Field(default=1.20, description="Temperature scaling factor for confidence calibration")
    ensemble_agreement: Optional[float] = Field(None, description="Consensus agreement percentage across ensemble models [0, 1]")
    ensemble_models: list[str] = Field(default_factory=list, description="Participating ensemble backbones")
    individual_model_predictions: Optional[dict[str, Any]] = Field(None, description="Individual model outputs")
    safety: SafetyDecisionSchema = Field(
        ..., description="OOD Fail-Safe evaluation and rejection decision"
    )
    report: ReportResponse = Field(
        ..., description="Preliminary grounded clinical report"
    )
    privacy: Optional[PrivacySummary] = Field(
        default=None, description="PHI-free privacy verification summary"
    )
    sanitized_image_base64: Optional[str] = Field(
        default=None, description="Base64-encoded metadata-free sanitized PNG for display and XAI handoff"
    )
    privacy_receipt: Optional[str] = Field(
        default=None, description="Short-lived server-signed receipt binding sanitized PNG bytes"
    )


class ExplainResponse(BaseModel):
    localization_method: str | None = None
    spatial_alpha: float | None = None
    active_model: str = Field(default="standard", description="Model variant used for explanation")
    heatmap_base64: str = Field(..., description="Base64-encoded Grad-CAM heatmap PNG")
    heatmap_rgba_base64: str | None = Field(default=None, description="Grad-CAM PNG with activation-weighted alpha")
    heatmap_has_activation: bool | None = Field(default=None, description="Whether the rendered map contains nonzero activation")
    mask_source: str = Field(default="", description="Lung mask method used for this explanation")
    mask_warning: str = Field(default="", description="Warning when an approximate fallback mask is used")
    overlay_base64: str = Field(..., description="Base64-encoded heatmap overlay PNG")
    contour_base64: str = Field(default="", description="Base64-encoded clinical lesion iso-contour overlay PNG")
    contour_rgba_base64: str = Field(default="", description="Transparent lesion contour PNG")
    lesion_bounding_boxes: list[dict] = Field(default_factory=list, description="Detected lesion bounding boxes and centroids")
    lesion_area_ratio: float = Field(default=0.0, description="Ratio of detected lesion area to total pulmonary field")
    cam_resolution: str = Field(default="", description="Spatial resolution of multi-scale CAM")
    target_head: str = Field(..., description="Head used for explanation")
    target_class: int = Field(..., description="Class index used for explanation")
    target_disease_name: str = Field(default="", description="Name of the pathology explained")
    target_probability: float = Field(default=1.0, ge=0.0, le=1.0, description="Model predicted probability for target")
    target_threshold: float | None = Field(default=None, ge=0.0, le=1.0, description="Decision threshold for target")
    is_target_positive: bool | None = Field(default=None, description="Whether target probability exceeds decision threshold")
    in_lung_energy_ratio: float | None = Field(default=None, ge=0.0, le=1.0, description="Activation energy inside anatomy ratio [0, 1]")
    audit_pass: bool | None = Field(default=None, description="Whether in-lung energy ratio is >= 80%; null for an approximate mask")
    is_grounded: bool = Field(default=True, description="Whether clinical anatomical grounding was applied")


class AuditResponse(BaseModel):
    in_lung_energy_ratio: float = Field(..., ge=0.0, le=1.0)
    pass_80_percent: bool = Field(..., description="Whether the in-lung ratio meets the 80% threshold")
    lung_mask_base64: str = Field(..., description="Base64-encoded lung mask PNG")


PredictionResponse.model_rebuild()
ModelInfo.model_rebuild()
ExplainResponse.model_rebuild()
AuditResponse.model_rebuild()


class RagKnowledgeCard(BaseModel):
    disease: str
    icd10: str
    hallmarks: str
    differential: str
    followup: str
    coding_note: str
    citations: list[str]


class RagQueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    use_llm: bool = False
    active_findings: list[str] = Field(default_factory=list, max_length=32)
    anatomical_locations: list[str] = Field(default_factory=list, max_length=16)
    is_safe: bool = Field(default=False, strict=True)
    in_lung_ratio: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    study_id: Optional[str] = Field(default=None, max_length=64)


class RagEvidenceChunk(BaseModel):
    chunk_id: str
    disease: str
    facet: str
    icd10: str
    text: str
    bm25_score: float = 0.0
    tfidf_cosine: float = 0.0
    rrf_score: float = 0.0
    relevance_score: float = 0.0
    citations: list[str] = Field(default_factory=list)


class RagQueryResponse(BaseModel):
    status: str
    answer: str
    citations: list[str]
    retrieved_cards: list[RagKnowledgeCard]
    retrieval_chunks: list[RagEvidenceChunk] = Field(default_factory=list)
    graph_trace: list[str] = Field(default_factory=list)
    graph_engine: str = Field(default="unknown")
    verification_scope: str = Field(default="not_verified")
    synthesis_mode: str = Field(default="offline_extractive")
    faithfulness_verified: bool = Field(default=False)
    hallucination_guard_triggered: bool = Field(default=False)
    latency_ms: Optional[float] = Field(default=None)


class StudyPredictionItem(BaseModel):
    head: str
    pathology: str
    raw_prob: float
    calibrated_prob: Optional[float] = None
    triage_threshold: Optional[float] = None
    confirm_threshold: Optional[float] = None
    threshold_provenance: str = "model_native_threshold"
    operating_tier: str


class ClinicianReviewRequest(BaseModel):
    status: str = Field(default="SIGNED", description="DRAFT | SIGNED | OVERRIDDEN")
    agreement: str = Field(default="AGREE", description="AGREE | PARTIAL | DISAGREE | FALSE_POSITIVE")
    impression: str = Field(default="", max_length=4000)
    overrides: dict[str, Any] = Field(default_factory=dict)


class ClinicianReviewResponse(BaseModel):
    id: str
    study_id: str
    revision_no: int
    reviewer_id: str
    reviewer_role: str
    status: str
    agreement: str
    impression: str
    overrides: dict[str, Any] = Field(default_factory=dict)
    hash_version: str = "v2"
    prev_hash: str
    record_hash: str
    created_at: str


class StudySummary(BaseModel):
    id: str
    request_id: str
    image_sha256: str
    filename: str
    model_id: str
    model_version: str
    calibration_version: str
    ood_decision: str
    is_safe: bool
    inference_ms: float
    report_status: str
    report_is_blocked: bool
    confirm_count: int
    triage_count: int
    review_status: str
    review_agreement: Optional[str] = None
    revision_count: int
    created_at: str


class StudyListResponse(BaseModel):
    total: int
    limit: int
    offset: int
    items: list[StudySummary]


class StudyDetailResponse(BaseModel):
    id: str
    request_id: str
    image_sha256: str
    filename: str
    model_id: str
    model_version: str
    calibration_version: str
    ood_decision: str
    is_safe: bool
    energy_score: Optional[float] = None
    entropy_score: Optional[float] = None
    inference_ms: float
    in_lung_energy_ratio: Optional[float] = None
    report_status: str
    report_is_blocked: bool
    created_at: str
    predictions: list[StudyPredictionItem] = Field(default_factory=list)
    reviews: list[ClinicianReviewResponse] = Field(default_factory=list)
    chain_verified: bool = True
    rag_audit_count: int = 0


class ModelMetrics(BaseModel):
    count: int
    p50_ms: float
    p95_ms: float
    ood_reject_rate: float
    xai_evaluated_count: int
    xai_audit_pass_rate: Optional[float] = None
    tb_evaluated_count: int
    tb_positive_rate: Optional[float] = None


class DriftAlert(BaseModel):
    model_id: str
    metric: str
    value: float
    threshold: float
    count: int


class MetricsSummaryResponse(BaseModel):
    by_model: dict[str, ModelMetrics] = Field(default_factory=dict)
    drift_alerts: list[DriftAlert] = Field(default_factory=list)
    total_studies: int
    safe_studies: int
    ood_rejected_studies: int
    ood_rejection_rate: float
    p50_inference_ms: float
    p95_inference_ms: float
    total_reviews: int
    reviewed_studies: int
    tampered_studies_excluded: int = 0
    clinician_agreement_rate: Optional[float] = None
    tier_counts: dict[str, int] = Field(default_factory=dict)
    rag_queries_total: int
    rag_blocked_ood_total: int
    rag_hallucination_guard_total: int


class HitlExportResponse(BaseModel):
    count: int
    records: list[dict[str, Any]] = Field(default_factory=list)
