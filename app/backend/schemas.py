"""Pydantic request/response schemas for the LungRay FastAPI backend."""
from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = Field(..., description="Service health status")
    device: str = Field(..., description="torch device used for inference")
    version: str = Field(..., description="API version")
    ood_failsafe_enabled: bool = Field(default=True, description="Whether OOD Fail-Safe policy is active")
    active_checkpoint: str = Field(default="checkpoints/best_model.pth", description="Active checkpoint path")


class SafetyDecisionSchema(BaseModel):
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
    id: str = Field(..., description="Model identifier ('standard', 'wsol', 'resnet50', 'ensemble', 'ag_mtcnet')")
    name: str = Field(..., description="Human-readable model name")
    role: str = Field(..., description="Clinical specialization and primary domain")
    checkpoint: str = Field(..., description="Underlying PyTorch weights checkpoint")
    metrics: dict[str, Any] = Field(default_factory=dict, description="Summary performance metrics")


class PredictionResponse(BaseModel):
    active_model: str = Field(default="standard", description="Model variant used for inference")
    model_display_name: str = Field(default="Standard CADx (SOTA AUC 0.91)", description="Model variant display title")
    head_a_prediction: dict[str, float] = Field(
        ..., description="Map of 14 NIH pathology names to predicted probabilities"
    )
    head_a_thresholds: dict[str, float] = Field(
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


class ExplainResponse(BaseModel):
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
    target_threshold: float = Field(default=0.5, ge=0.0, le=1.0, description="Decision threshold for target")
    is_target_positive: bool = Field(default=True, description="Whether target probability exceeds decision threshold")
    in_lung_energy_ratio: float = Field(default=1.0, ge=0.0, le=1.0, description="Activation energy inside anatomy ratio [0, 1]")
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
    is_safe: bool = True
    in_lung_ratio: Optional[float] = Field(default=None, ge=0.0, le=1.0)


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
