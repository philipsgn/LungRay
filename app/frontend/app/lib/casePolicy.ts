import type { PredictionResponse } from "../types";

export type CasePolicyInput = {
  prediction: PredictionResponse | null;
  busy: boolean;
  inLungRatio: number | null;
  auditPass: boolean | null;
  maskWarning: string;
  noActivation: boolean;
};

/** One case/report policy consumed by every tab; explanation quality never relabels OOD. */
export function deriveCaseCapabilities(input: CasePolicyInput) {
  const { prediction, busy, inLungRatio, auditPass, maskWarning, noActivation } = input;
  const caseSafe = Boolean(prediction && prediction.inference_source !== "unavailable"
    && prediction.safety?.is_safe === true && prediction.safety.decision === "ACCEPT");
  let reason: "no_case" | "busy" | "unsafe" | "backend_withheld" | "unverified_xai" | "low_energy" | null = null;
  if (!prediction) reason = "no_case";
  else if (busy) reason = "busy";
  else if (!caseSafe) reason = "unsafe";
  else if (prediction.report?.is_blocked !== false || (prediction.report.status != null && prediction.report.status !== "GENERATED")) reason = "backend_withheld";
  else if (maskWarning || noActivation || auditPass === null || inLungRatio === null
    || !Number.isFinite(inLungRatio) || inLungRatio < 0 || inLungRatio > 1) reason = "unverified_xai";
  else if (inLungRatio < 0.80) reason = "low_energy";
  else if (auditPass !== true) reason = "unverified_xai";
  return { caseSafe, canQueryReferences: caseSafe, canShowImpression: reason === null,
    canSignOff: reason === null, canExport: reason === null, reason };
}

export function hasCurrentReview(revision: number | undefined, signedRevision: number | null | undefined, signedAt: string | null | undefined) {
  return Boolean(signedAt && Number.isInteger(revision) && (revision as number) >= 0 && signedRevision === revision);
}
