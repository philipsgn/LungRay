export function cardiothoracicRatio(cardiacWidth: number, thoracicWidth: number): number {
  return Math.abs(cardiacWidth) / Math.max(0.1, Math.abs(thoracicWidth));
}

/** Accept both model descriptors and the legacy list of model IDs. */
export function availableModelIds(entries: unknown): string[] {
  if (!Array.isArray(entries)) return [];
  const ids = entries.map(entry => typeof entry === "string" ? entry : entry?.id)
    .filter((id): id is string => typeof id === "string" && id.trim().length > 0)
    .map(id => id.trim());
  return Array.from(new Set(ids));
}

export function installPopoverDismissal(element: HTMLElement, close: () => void): () => void {
  const outside = (event: MouseEvent) => { if (!element.contains(event.target as Node)) close(); };
  const keyboard = (event: KeyboardEvent) => {
    if (event.key === "Escape") { close(); element.querySelector("button")?.focus(); }
  };
  document.addEventListener("mousedown", outside);
  document.addEventListener("keydown", keyboard);
  return () => {
    document.removeEventListener("mousedown", outside);
    document.removeEventListener("keydown", keyboard);
  };
}

const retiredFinding = /covid|head[ _-]?c\b|U07\.1/i;

export function pacsPrediction(prediction: import("../types").PredictionResponse) {
  const report = prediction.report;
  if (!report || !retiredFinding.test(JSON.stringify(report))) return prediction;
  const visible = (text: string) => !retiredFinding.test(text);
  return { ...prediction, report: {
    ...report,
    findings: report.findings?.filter(visible) ?? [],
    active_findings: report.active_findings?.filter(visible),
    icd10_codes: report.icd10_codes?.filter(visible) ?? [],
    impression: visible(report.impression) ? report.impression : "Review NIH and TB findings separately.",
    recommendations: report.recommendations?.filter(visible) ?? [],
  }};
}

export function pacsHistoryItem(item: import("../components/ScanHistoryDrawer").ScanHistoryItem) {
  const prediction = pacsPrediction(item.prediction);
  const retired = item.selectedHead === "head_c" || retiredFinding.test(item.selectedDiseaseName);
  const oldSummary = retiredFinding.test(item.summaryLabel);
  if (!retired && !oldSummary && prediction === item.prediction) return item;
  return { ...item, prediction, signedRevision: null, signedOffAt: null,
    summaryLabel: oldSummary ? "Review required" : item.summaryLabel,
    customImpression: item.customImpression === item.prediction.report?.impression
      ? prediction.report?.impression : item.customImpression,
    ...(retired ? { selectedHead: "head_a", selectedClass: 0, selectedDiseaseName: "Atelectasis",
      heatmapUrl: null, contourUrl: null, inLungRatio: null, auditPass: null,
      maskWarning: "Select a finding to generate a new explanation.", noActivation: true } : {}),
  };
}

export interface ThresholdAwarePrediction {
  head_a_prediction?: Record<string, number>;
  head_a_thresholds?: Record<string, number>;
  operating_thresholds?: Record<string, { triage: number | null; confirm: number | null; provenance?: string }>;
  head_b_tb_screening?: { is_positive?: boolean };
  head_c_covidx?: { is_positive?: boolean };
  safety?: { decision?: string; is_safe?: boolean };
  inference_source?: string;
}

export function resolveDiseaseThreshold(
  prediction: ThresholdAwarePrediction | null | undefined,
  diseaseId: string,
  fallbackThresholds: Record<string, number>
): number {
  return prediction?.head_a_thresholds?.[diseaseId] ?? fallbackThresholds[diseaseId] ?? 0.35;
}

export function resolveOperatingThreshold(
  diseaseId: string,
  mode: "triage" | "confirm",
  prediction: ThresholdAwarePrediction | null | undefined,
  fallbackThresholds: Record<string, number>
): number {
  const pair = prediction?.operating_thresholds?.[diseaseId];
  if (pair) {
    const val = mode === "triage" ? pair.triage : pair.confirm;
    if (typeof val === "number" && Number.isFinite(val)) return val;
    // Never fabricate a heuristic 0.8× cutoff when the requested tier is null;
    // fall back honestly to the paired confirm/model-native threshold.
    if (mode === "triage" && typeof pair.confirm === "number" && Number.isFinite(pair.confirm)) {
      return pair.confirm;
    }
  }
  return resolveDiseaseThreshold(prediction, diseaseId, fallbackThresholds);
}

export function classifyOperatingTier(
  probability: number | undefined,
  diseaseId: string,
  prediction: ThresholdAwarePrediction | null | undefined,
  fallbackThresholds: Record<string, number>
): "NORMAL" | "TRIAGE" | "CONFIRM" {
  if (typeof probability !== "number" || !Number.isFinite(probability)) return "NORMAL";
  const pair = prediction?.operating_thresholds?.[diseaseId];
  if (pair) {
    const triage = typeof pair.triage === "number" && Number.isFinite(pair.triage) ? pair.triage : null;
    const confirm = typeof pair.confirm === "number" && Number.isFinite(pair.confirm) ? pair.confirm : null;
    const orderedConfirm = triage !== null && confirm !== null ? Math.max(triage, confirm) : confirm;
    if (orderedConfirm !== null && probability >= orderedConfirm) return "CONFIRM";
    if (triage !== null && probability >= triage) return "TRIAGE";
    if (orderedConfirm !== null || triage !== null) return "NORMAL";
  }
  const fallback = resolveDiseaseThreshold(prediction, diseaseId, fallbackThresholds);
  return probability >= fallback ? "CONFIRM" : "NORMAL";
}

export function countOperatingFindings(
  prediction: ThresholdAwarePrediction | null | undefined,
  mode: "triage" | "confirm",
  fallbackThresholds: Record<string, number>
): number {
  if (!prediction || prediction.safety?.decision !== "ACCEPT" || prediction.safety.is_safe !== true || prediction.inference_source === "unavailable") return 0;
  let count = 0;
  if (prediction.head_b_tb_screening?.is_positive) count += 1;
  if (prediction.head_a_prediction) {
    for (const [diseaseId, prob] of Object.entries(prediction.head_a_prediction)) {
      if (typeof prob === "number" && Number.isFinite(prob) && prob >= resolveOperatingThreshold(diseaseId, mode, prediction, fallbackThresholds)) {
        count += 1;
      }
    }
  }
  return count;
}

export function countDetectedFindings(
  prediction: ThresholdAwarePrediction | null | undefined,
  fallbackThresholds: Record<string, number>
): number {
  if (!prediction || prediction.safety?.decision !== "ACCEPT" || prediction.safety.is_safe !== true || prediction.inference_source === "unavailable") return 0;
  let count = 0;
  if (prediction.head_b_tb_screening?.is_positive) count += 1;
  if (prediction.head_a_prediction) {
    for (const [diseaseId, prob] of Object.entries(prediction.head_a_prediction)) {
      if (prob >= resolveDiseaseThreshold(prediction, diseaseId, fallbackThresholds)) {
        count += 1;
      }
    }
  }
  return count;
}
