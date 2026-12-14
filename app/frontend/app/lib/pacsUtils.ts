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
  if (prediction.head_c_covidx?.is_positive) count += 1;
  if (prediction.head_a_prediction) {
    for (const [diseaseId, prob] of Object.entries(prediction.head_a_prediction)) {
      if (prob >= resolveDiseaseThreshold(prediction, diseaseId, fallbackThresholds)) {
        count += 1;
      }
    }
  }
  return count;
}
