export interface HealthResponse {
  status: string;
  device: string;
  version: string;
  ood_failsafe_enabled?: boolean;
}

export type OperatingMode = "triage" | "confirm";
export type OperatingTier = "NORMAL" | "TRIAGE" | "CONFIRM";

export interface OperatingThresholdPair {
  triage: number | null;
  confirm: number | null;
  provenance?: string;
  fitted?: boolean;
}

export interface ModelInfo {
  id: string;
  name: string;
  role: string;
  metrics: Record<string, unknown>;
  description?: string;
  best_for?: string;
  checkpoint: string;
  operating_thresholds?: Record<string, OperatingThresholdPair>;
}

export interface SafetyDecision {
  decision: "ACCEPT" | "REJECT";
  is_safe: boolean;
  energy_score: number;
  entropy_score: number;
  rejection_reasons: string[];
}

export interface ClinicalReport {
  status: "GENERATED" | "BLOCKED";
  is_blocked: boolean;
  findings: string[];
  active_findings?: string[];
  anatomical_locations: string[];
  icd10_codes: string[];
  impression: string;
  recommendations: string[];
  disclaimer: string;
}

export interface HeadBScreening {
  tb_probability: number;
  threshold?: number | null;
  fitted?: boolean;
  is_positive: boolean | null;
}

export interface HeadCScreening {
  available?: boolean;
  status?: string;
  message?: string;
  covid_probability?: number;
  threshold?: number;
  is_positive?: boolean;
  model_is_positive?: boolean;
  clinical_suspicion?: boolean;
  guardrail_reasons?: string[];
  in_lung_energy_ratio?: number | null;
}

export interface PrivacySummary {
  status: "CLEAN";
  input_format: string;
  pseudonym_id: string;
  redacted_regions: number;
  profile_version: string;
  disclaimer_vi?: string;
  disclaimer_en?: string;
}

export interface PredictionResponse {
  study_id?: string | null;
  calibration_version?: string | null;
  operating_thresholds?: Record<string, OperatingThresholdPair>;
  inference_source?: "backend" | "unavailable";
  privacy?: PrivacySummary | null;
  sanitized_image_base64?: string | null;
  privacy_receipt?: string | null;
  head_a_prediction: Record<string, number>;
  head_a_thresholds?: Record<string, number | null>;
  head_b_tb_screening: HeadBScreening;
  head_c_covidx: HeadCScreening;
  inference_time_ms: number;
  tta_enabled?: boolean;
  passes_executed?: number;
  calibration_temperature?: number;
  active_model?: string;
  model_display_name?: string;
  ensemble_agreement?: number;
  ensemble_models?: string[];
  individual_model_predictions?: Record<string, unknown>;
  safety?: SafetyDecision;
  report?: ClinicalReport;
  in_lung_energy_ratio?: number | null;
}

export interface LesionBBox {
  x: number;
  y: number;
  width: number;
  height: number;
  x2: number;
  y2: number;
}

export interface LesionMetadata {
  bbox: LesionBBox;
  centroid: { x: number; y: number };
  area_pixels: number;
  area_percent: number;
  confidence: number;
}

export interface ExplainResponse {
  active_model?: string;
  inference_source?: "backend" | "unavailable";
  heatmap_base64: string;
  heatmap_rgba_base64?: string | null;
  heatmap_has_activation?: boolean | null;
  mask_source?: string;
  mask_warning?: string;
  overlay_base64: string;
  contour_base64?: string;
  contour_rgba_base64?: string;
  lesion_bounding_boxes?: LesionMetadata[];
  lesion_area_ratio?: number;
  cam_resolution?: string;
  target_head: string;
  target_class: number;
  target_disease_name?: string;
  target_probability?: number;
  target_threshold?: number | null;
  is_target_positive?: boolean | null;
  in_lung_energy_ratio?: number | null;
  spatial_alpha?: number | null;
  localization_method?: string;
  audit_pass?: boolean | null;
  is_grounded?: boolean;
}

export interface AuditResponse {
  in_lung_energy_ratio: number;
  pass_80_percent: boolean;
  lung_mask_base64: string;
}


export interface RagKnowledgeCard {
  disease: string;
  icd10: string;
  hallmarks: string;
  differential: string;
  followup: string;
  coding_note: string;
  citations: string[];
}
export interface RagQueryRequest {
  use_llm?: boolean;
  question: string;
  active_findings: string[];
  anatomical_locations: string[];
  is_safe: boolean;
  in_lung_ratio?: number | null;
  study_id?: string | null;
}
export interface RagEvidenceChunk {
  chunk_id: string;
  disease: string;
  facet: string;
  icd10: string;
  text: string;
  bm25_score: number;
  tfidf_cosine: number;
  rrf_score: number;
  relevance_score: number;
  citations: string[];
}
export interface RagQueryResponse {
  status: string;
  answer: string;
  citations: string[];
  retrieved_cards: RagKnowledgeCard[];
  retrieval_chunks?: RagEvidenceChunk[];
  graph_trace?: string[];
  graph_engine?: string;
  verification_scope?: string;
  synthesis_mode?: string;
  faithfulness_verified?: boolean;
  hallucination_guard_triggered?: boolean;
  latency_ms?: number | null;
}

export interface StudySummary {
  id: string;
  request_id: string;
  image_sha256: string;
  filename: string;
  model_id: string;
  model_version: string;
  calibration_version: string;
  ood_decision: string;
  is_safe: boolean;
  inference_ms: number;
  report_status: string;
  report_is_blocked: boolean;
  confirm_count: number;
  triage_count: number;
  review_status: string;
  review_agreement?: string | null;
  revision_count: number;
  created_at: string;
}

export interface StudyListResponse {
  total: number;
  limit: number;
  offset: number;
  items: StudySummary[];
}

export interface ClinicianReviewRequest {
  status: "DRAFT" | "SIGNED" | "OVERRIDDEN";
  agreement: "AGREE" | "PARTIAL" | "DISAGREE" | "FALSE_POSITIVE";
  impression?: string;
  overrides?: Record<string, unknown>;
}

export interface ClinicianReviewResponse {
  id: string;
  study_id: string;
  revision_no: number;
  reviewer_id: string;
  reviewer_role: string;
  status: string;
  agreement: string;
  impression: string;
  overrides: Record<string, unknown>;
  hash_version?: string;
  prev_hash: string;
  record_hash: string;
  created_at: string;
}

export interface ReviewSubmitResult {
  ok: boolean;
  data?: ClinicianReviewResponse;
  status?: number;
  error?: string;
  networkError?: boolean;
}

export interface MetricsSummary {
  total_studies: number;
  safe_studies: number;
  ood_rejected_studies: number;
  ood_rejection_rate: number;
  p50_inference_ms: number;
  p95_inference_ms: number;
  total_reviews: number;
  reviewed_studies: number;
  clinician_agreement_rate: number | null;
  tier_counts: Record<string, number>;
  rag_queries_total: number;
  rag_blocked_ood_total: number;
  rag_hallucination_guard_total: number;
}
