"use client";

import {
  AuditResponse,
  ClinicianReviewRequest,
  ClinicianReviewResponse,
  ExplainResponse,
  HealthResponse,
  MetricsSummary,
  ModelInfo,
  PredictionResponse,
  RagQueryRequest,
  RagQueryResponse,
  ReviewSubmitResult,
  StudyListResponse,
} from "../types";
import {
  edgeExplainImage,
  edgePredictImage,
  edgeQueryClinicalRag,
} from "./edgeFallback";

const API_BASE = process.env.NEXT_PUBLIC_API_BASE || "http://localhost:8000";

async function fetchWithTimeout<T>(url: string, options: RequestInit, timeoutMs: number): Promise<T> {
  const controller = new AbortController();
  const caller = options.signal;
  const onAbort = () => controller.abort(caller?.reason);
  if (caller?.aborted) onAbort();
  else caller?.addEventListener("abort", onAbort, { once: true });
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    if (caller?.aborted) throw new DOMException("Request canceled", "AbortError");
    const response = await fetch(url, { ...options, signal: controller.signal });
    return await handleResponse<T>(response);
  } finally {
    clearTimeout(timer);
    caller?.removeEventListener("abort", onAbort);
  }
}

export class ApiError extends Error {
  constructor(public status: number, message: string, public code?: string) { super(message); }
}

export function isSafeBrowserRaster(file: File): boolean {
  const name = typeof file?.name === "string" ? file.name : "";
  const type = typeof file?.type === "string" ? file.type : "";
  if (/\.dcm$/i.test(name) || type === "application/dicom") return false;
  return /^image\/(png|jpe?g|webp)$/i.test(type) || /\.(png|jpe?g|webp)$/i.test(name);
}

export function isDicomUpload(file: File): boolean {
  const name = typeof file?.name === "string" ? file.name : "";
  const type = typeof file?.type === "string" ? file.type : "";
  if (!name && !type) return false; // Preserve bare mock objects in unit tests.
  return !isSafeBrowserRaster(file);
}

function shouldUseEdgeFallback(error: unknown, file?: File): boolean {
  // Never downgrade DICOM or controlled privacy/validation responses to edge placeholders.
  if (file && isDicomUpload(file)) return false;
  if (!(error instanceof ApiError)) return true;
  if ([413, 415, 422].includes(error.status)) return false;
  if (error.code && ["UPLOAD_TOO_LARGE", "UNSUPPORTED_FORMAT", "PRIVACY_BLOCKED", "PRIVACY_UNAVAILABLE"].includes(error.code)) {
    return false;
  }
  return error.status >= 500;
}

async function handleResponse<T>(response: Response): Promise<T> {
  if (!response.ok) {
    let code: string | undefined;
    try {
      const parsed = await response.json();
      if (parsed && typeof parsed === "object" && typeof parsed.code === "string") {
        code = parsed.code;
      }
    } catch {
      // Never propagate raw backend response body or stack traces to UI.
    }
    throw new ApiError(response.status, code || `HTTP_${response.status}`, code);
  }
  return response.json() as Promise<T>;
}

export async function checkBackendHealth(signal?: AbortSignal): Promise<HealthResponse> {
  const response = await fetchWithTimeout<HealthResponse>(`${API_BASE}/health`, {
    method: "GET",
    cache: "no-store",
    signal,
  }, 10000);
  return response;
}

export const checkHealth = checkBackendHealth;

export async function getModels(signal?: AbortSignal): Promise<ModelInfo[]> {
  const response = await fetchWithTimeout<ModelInfo[]>(`${API_BASE}/api/v1/models`, {
    method: "GET",
    cache: "no-store",
    signal,
  }, 10000);
  return response;
}

export async function predictImage(
  file: File,
  model: string = "standard",
  failsafeEnabled: boolean = true,
  ttaEnabled: boolean = true,
  signal?: AbortSignal
): Promise<PredictionResponse> {
  try {
    const formData = new FormData();
    formData.append("file", file);
    const response = await fetchWithTimeout<PredictionResponse>(
      `${API_BASE}/api/v1/predict?model=${encodeURIComponent(model)}&failsafe_enabled=${failsafeEnabled}&tta_enabled=${ttaEnabled}&demo=true`,
      {
        method: "POST",
        body: formData,
        signal,
      },
      120000
    );
    return response;
  } catch (error) {
    if (signal?.aborted) throw new DOMException("Request canceled", "AbortError");
    if (!shouldUseEdgeFallback(error, file)) throw error;
    return edgePredictImage(file, model, failsafeEnabled, ttaEnabled);
  }
}

export async function explainImage(
  file: File,
  targetHead: string,
  targetClass: number,
  clinicalGrounding: boolean = true,
  targetDiseaseName: string = "",
  model: string = "standard",
  signal?: AbortSignal,
  studyId?: string | null,
  privacyReceipt?: string | null
): Promise<ExplainResponse> {
  try {
    const formData = new FormData();
    formData.append("file", file);
    formData.append("target_head", targetHead);
    formData.append("target_class", String(targetClass));
    formData.append("clinical_grounding", String(clinicalGrounding));
    formData.append("model", model);
    if (targetDiseaseName) {
      formData.append("target_disease_name", targetDiseaseName);
    }
    if (studyId) {
      formData.append("study_id", studyId);
    }
    if (privacyReceipt) {
      formData.append("privacy_receipt", privacyReceipt);
    }
    const response = await fetchWithTimeout<ExplainResponse>(`${API_BASE}/api/v1/explain`, {
      method: "POST",
      body: formData,
      signal,
    }, 120000);
    return response;
  } catch (error) {
    if (signal?.aborted) throw new DOMException("Request canceled", "AbortError");
    if (!shouldUseEdgeFallback(error, file)) throw error;
    return edgeExplainImage(file, targetHead, targetClass, targetDiseaseName);
  }
}

export async function auditImage(file: File): Promise<AuditResponse> {
  const formData = new FormData();
  formData.append("file", file);
  const response = await fetch(`${API_BASE}/api/v1/audit`, {
    method: "POST",
    body: formData,
  });
  return handleResponse<AuditResponse>(response);
}


export async function queryClinicalRag(payload: RagQueryRequest, signal?: AbortSignal): Promise<RagQueryResponse> {
  try {
    const response = await fetchWithTimeout<RagQueryResponse>(`${API_BASE}/api/v1/rag-query`, {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal,
    }, 6000);
    return response;
  } catch (error) {
    if (signal?.aborted) throw new DOMException("Request canceled", "AbortError");
    if (!shouldUseEdgeFallback(error)) throw error;
    return edgeQueryClinicalRag(payload);
  }
}

function buildAuthHeaders(extra?: Record<string, string>): Record<string, string> {
  const headers: Record<string, string> = { ...(extra ?? {}) };
  if (typeof window !== "undefined") {
    try {
      const apiKey = window.sessionStorage?.getItem("lungray_api_key")?.trim();
      if (apiKey) headers["X-API-Key"] = apiKey;
    } catch {
      // Ignore storage access errors in restricted/private contexts.
    }
  }
  return headers;
}

export async function listStudies(
  params?: { limit?: number; offset?: number; model_id?: string; is_safe?: boolean },
  signal?: AbortSignal
): Promise<StudyListResponse | null> {
  try {
    const qs = new URLSearchParams();
    if (params?.limit !== undefined) qs.set("limit", String(params.limit));
    if (params?.offset !== undefined) qs.set("offset", String(params.offset));
    if (params?.model_id) qs.set("model_id", params.model_id);
    if (params?.is_safe !== undefined) qs.set("is_safe", String(params.is_safe));
    const suffix = qs.toString() ? `?${qs.toString()}` : "";
    return await fetchWithTimeout<StudyListResponse>(
      `${API_BASE}/api/v1/studies${suffix}`,
      { method: "GET", headers: buildAuthHeaders(), cache: "no-store", signal },
      10000
    );
  } catch {
    return null;
  }
}

export async function getMetricsSummary(signal?: AbortSignal): Promise<{ ok: boolean; data: MetricsSummary | null }> {
  try {
    const data = await fetchWithTimeout<MetricsSummary>(
      `${API_BASE}/api/v1/metrics/summary`,
      { method: "GET", cache: "no-store", signal },
      10000
    );
    return { ok: true, data };
  } catch {
    return { ok: false, data: null };
  }
}

export async function submitStudyReview(
  studyId: string,
  payload: ClinicianReviewRequest,
  signal?: AbortSignal
): Promise<ReviewSubmitResult> {
  try {
    const data = await fetchWithTimeout<ClinicianReviewResponse>(
      `${API_BASE}/api/v1/studies/${encodeURIComponent(studyId)}/review`,
      {
        method: "POST",
        headers: buildAuthHeaders({ "Content-Type": "application/json" }),
        body: JSON.stringify(payload),
        signal,
      },
      15000
    );
    return { ok: true, data, status: 201 };
  } catch (error) {
    if (error instanceof ApiError) {
      return {
        ok: false,
        status: error.status,
        error: error.message,
        // Never downgrade HTTP server errors (e.g., 500) to local approval fallback.
        networkError: false,
      };
    }
    return {
      ok: false,
      error: error instanceof Error ? error.message : "Network error",
      networkError: true,
    };
  }
}
