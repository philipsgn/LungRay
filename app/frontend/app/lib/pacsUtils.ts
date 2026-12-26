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
