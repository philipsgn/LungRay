"use client";

import {
  AuditResponse,
  ExplainResponse,
  HealthResponse,
  ModelInfo,
  PredictionResponse,
  RagQueryRequest,
  RagQueryResponse,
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

class ApiError extends Error {
  constructor(public status: number, message: string) { super(message); }
}
function shouldUseEdgeFallback(error: unknown): boolean {
  // Preserve validation/authentication errors; only service failures use fallback.
  return !(error instanceof ApiError) || error.status >= 500;
}

async function handleResponse<T>(response: Response): Promise<T> {
  if (!response.ok) {
    const text = await response.text().catch(() => "Unknown error");
    throw new ApiError(response.status, `API error ${response.status}: ${text}`);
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
      `${API_BASE}/api/v1/predict?model=${encodeURIComponent(model)}&failsafe_enabled=${failsafeEnabled}&tta_enabled=${ttaEnabled}`,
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
    if (!shouldUseEdgeFallback(error)) throw error;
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
  signal?: AbortSignal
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
    const response = await fetchWithTimeout<ExplainResponse>(`${API_BASE}/api/v1/explain`, {
      method: "POST",
      body: formData,
      signal,
    }, 120000);
    return response;
  } catch (error) {
    if (signal?.aborted) throw new DOMException("Request canceled", "AbortError");
    if (!shouldUseEdgeFallback(error)) throw error;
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
