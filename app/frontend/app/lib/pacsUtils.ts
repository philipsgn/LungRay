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
    anatomical_locations: report.anatomical_locations?.filter(visible) ?? [],
    disclaimer: visible(report.disclaimer) ? report.disclaimer : "",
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
  const unsafe = prediction.safety?.decision !== "ACCEPT" || prediction.safety.is_safe !== true || prediction.inference_source === "unavailable";
  const retiredEdit = retiredFinding.test(item.customImpression ?? "");
  if (!unsafe && !retired && !retiredEdit && !oldSummary && prediction === item.prediction) return item;
  return { ...item, prediction, signedRevision: null, signedOffAt: null,
    ...(unsafe ? { tone: "rejected" as const } : {}),
    summaryLabel: unsafe || oldSummary ? "Review required" : item.summaryLabel,
    customImpression: unsafe ? "" : retiredEdit || item.customImpression === item.prediction.report?.impression
      ? prediction.report?.impression : item.customImpression,
    ...(unsafe || retired ? { selectedHead: "head_a", selectedClass: 0, selectedDiseaseName: "Atelectasis",
      heatmapUrl: null, contourUrl: null, inLungRatio: null, auditPass: null,
      maskWarning: "Select a finding to generate a new explanation.", noActivation: true } : {}),
  };
}

// Legacy scans predate per-study thresholds. Current responses take precedence.
export const NIH_THRESHOLDS: Record<string, number> = {
  Atelectasis: 0.4658,
  Cardiomegaly: 0.485,
  Effusion: 0.4844,
  Infiltration: 0.5367,
  Mass: 0.3831,
  Nodule: 0.3891,
  Pneumonia: 0.3957,
  Pneumothorax: 0.4578,
  Consolidation: 0.4419,
  Edema: 0.4633,
  Emphysema: 0.4284,
  Fibrosis: 0.4309,
  Pleural_Thickening: 0.4169,
  Hernia: 0.3854,
};

export interface ThresholdAwarePrediction {
  active_model?: string;
  head_a_prediction?: Record<string, number>;
  head_a_thresholds?: Record<string, number | null>;
  operating_thresholds?: Record<string, { triage: number | null; confirm: number | null; provenance?: string }>;
  head_b_tb_screening?: { is_positive?: boolean | null; tb_probability?: number; threshold?: number | null; fitted?: boolean };
  head_c_covidx?: { is_positive?: boolean };
  safety?: { decision?: string; is_safe?: boolean };
  inference_source?: string;
}

export function resolveDiseaseThreshold(
  prediction: ThresholdAwarePrediction | null | undefined,
  diseaseId: string,
  fallbackThresholds: Record<string, number>
): number {
  // Only legacy records without model identity may use the legacy cutoffs.
  if (prediction?.head_a_thresholds?.[diseaseId] === null) return Number.NaN;
  const threshold = prediction?.head_a_thresholds?.[diseaseId] ??
    (prediction?.active_model ? Number.NaN : fallbackThresholds[diseaseId] ?? NIH_THRESHOLDS[diseaseId]);
  return Number.isFinite(threshold) && threshold >= 0 && threshold <= 1 ? threshold : Number.NaN;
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
    return Number.NaN;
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
    return "NORMAL";
  }
  const fallback = resolveDiseaseThreshold(prediction, diseaseId, fallbackThresholds);
  return probability >= fallback ? "CONFIRM" : "NORMAL";
}

function isValidTbPositive(tb: ThresholdAwarePrediction["head_b_tb_screening"] | undefined): boolean {
  return Boolean(
    tb &&
    tb.fitted !== false &&
    tb.is_positive === true &&
    typeof tb.tb_probability === "number" &&
    Number.isFinite(tb.tb_probability) &&
    tb.tb_probability >= 0 &&
    tb.tb_probability <= 1 &&
    typeof tb.threshold === "number" &&
    Number.isFinite(tb.threshold) &&
    tb.threshold >= 0 &&
    tb.threshold <= 1
  );
}

export function countOperatingFindings(
  prediction: ThresholdAwarePrediction | null | undefined,
  mode: "triage" | "confirm",
  fallbackThresholds: Record<string, number>
): number {
  if (!prediction || prediction.safety?.decision !== "ACCEPT" || prediction.safety.is_safe !== true || prediction.inference_source === "unavailable") return 0;
  let count = 0;
  if (isValidTbPositive(prediction.head_b_tb_screening)) count += 1;
  if (prediction.head_a_prediction) {
    for (const [diseaseId, prob] of Object.entries(prediction.head_a_prediction)) {
      if (typeof prob === "number" && Number.isFinite(prob) && prob >= 0 && prob <= 1 && prob >= resolveOperatingThreshold(diseaseId, mode, prediction, fallbackThresholds)) {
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
  if (isValidTbPositive(prediction.head_b_tb_screening)) count += 1;
  if (prediction.head_a_prediction) {
    for (const [diseaseId, prob] of Object.entries(prediction.head_a_prediction)) {
      if (Number.isFinite(prob) && prob >= 0 && prob <= 1 && prob >= resolveDiseaseThreshold(prediction, diseaseId, fallbackThresholds)) {
        count += 1;
      }
    }
  }
  return count;
}

/** Prefer a threshold-positive target, then rank by score within each group. */
export function selectExplanationTarget(
  prediction: ThresholdAwarePrediction & { head_b_tb_screening?: { tb_probability?: number; threshold?: number | null; fitted?: boolean } },
  diseases: readonly { id: string }[],
  fallback: Record<string, number>
) {
  const targets = diseases.map(({ id }, index) => {
    const score = prediction.head_a_prediction?.[id];
    if (score == null || !Number.isFinite(score) || score < 0 || score > 1) return null;
    return { head: "head_a", index, name: id, score, positive: score >= resolveDiseaseThreshold(prediction, id, fallback) };
  }).filter(target => target !== null);
  const tb = prediction.head_b_tb_screening;
  if (isValidTbPositive(tb)) {
    targets.push({ head: "head_b", index: 0, name: "Tuberculosis", score: tb!.tb_probability as number, positive: true });
  }
  return targets.sort((a, b) => Number(b.positive) - Number(a.positive) || b.score - a.score)[0] ?? null;
}
