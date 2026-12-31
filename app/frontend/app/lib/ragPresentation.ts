import type { PredictionResponse, RagQueryResponse } from "../types";

/** A changed case or audit ratio must start a fresh RAG request/session. */
export function clinicalRagContextKey(prediction: PredictionResponse, ratio: number | null): string {
  return JSON.stringify([prediction, ratio !== null && !Number.isFinite(ratio) ? "invalid" : ratio]);
}

/** A context-only answer has no extracts to verify, even if retrieval succeeded. */
export function hasCitedExtracts(result: RagQueryResponse): boolean {
  const { extracts, trailingText } = parseStructuredRagAnswer(result.answer);
  const normalize = (text: string) => text.replace(/\s+/g, " ").trim();
  return Boolean(result.citations?.length && extracts.length && !trailingText &&
    extracts.every(({ chunkId, label, body }) => result.retrieval_chunks?.some(chunk =>
      chunk.chunk_id === chunkId && chunk.citations?.some(source => result.citations.includes(source)) &&
      normalize(chunk.text) === normalize(label === chunkId ? body : `${label}: ${body}`))));
}

/** Legacy/offline responses never gain an unearned verification badge. */
export function ragVerificationLabel(result: RagQueryResponse | null): string {
  if (result?.status === "BLOCKED_OOD") return "OOD blocked";
  if (result?.status === "UNAVAILABLE") return "Reference unavailable";
  if (result?.status === "NO_MATCH") return "No evidence matched";
  if (result?.status === "GROUNDED_REFERENCE" && result.faithfulness_verified === true && result.verification_scope === "extractive_source_match") return "Source text checked";
  return "Not verified";
}

export function ragSynthesisLabel(result: RagQueryResponse | null): string | null {
  if (result?.synthesis_mode === "gemini_grounded") return "Gemini source selection";
  if (result?.synthesis_mode === "offline_extractive_fallback") return "Offline fallback";
  if (result?.synthesis_mode === "offline_extractive") return "Offline extractive";
  return null;
}

export interface ParsedRagExtract {
  label: string;
  body: string;
  chunkId: string;
}

export interface ParsedRagAnswer {
  safetyContext: string;
  hasLowLungEnergy: boolean;
  extracts: ParsedRagExtract[];
  trailingText: string;
}

/**
 * Split dense backend extractive answers into an isolated clinical safety context
 * banner and discrete per-chunk evidence items without altering backend strings.
 */
export function parseStructuredRagAnswer(answer: string | null | undefined): ParsedRagAnswer {
  const raw = (answer ?? "").trim();
  if (!raw) {
    return { safetyContext: "", hasLowLungEnergy: false, extracts: [], trailingText: "" };
  }

  const chunkRegex = /(.+?)\s*\[([A-Za-z0-9_]+)\]/g;
  const matches = Array.from(raw.matchAll(chunkRegex));

  if (matches.length === 0) {
    return {
      safetyContext: "",
      hasLowLungEnergy: /below 80%|<\s*80%/i.test(raw),
      extracts: [],
      trailingText: raw,
    };
  }

  const firstIndex = matches[0].index ?? 0;
  let safetyContext = raw.slice(0, firstIndex).trim();

  // Separate trailing context prefix before the first chunk when the first match
  // greedily spans from index 0 across the caller-supplied safety preamble.
  const firstBody = matches[0][1].trim();
  const anchorMatch = firstBody.match(
    /(Caller-supplied anatomical regions:\s*[^.]+\.)\s+(.+)$/
  );
  const extracts: ParsedRagExtract[] = [];

  matches.forEach((match, idx) => {
    let segment = match[1].trim();
    const chunkId = match[2];

    if (idx === 0 && anchorMatch) {
      const prefixEnd = firstBody.indexOf(anchorMatch[1]) + anchorMatch[1].length;
      safetyContext = [safetyContext, firstBody.slice(0, prefixEnd).trim()]
        .filter(Boolean)
        .join(" ");
      segment = anchorMatch[2].trim();
    }

    const colonIdx = segment.indexOf(":");
    const label = colonIdx > 0 && colonIdx < 80 ? segment.slice(0, colonIdx).trim() : chunkId;
    const body = colonIdx > 0 && colonIdx < 80 ? segment.slice(colonIdx + 1).trim() : segment;
    extracts.push({ label, body, chunkId });
  });

  const lastMatch = matches[matches.length - 1];
  const trailingStart = (lastMatch.index ?? 0) + lastMatch[0].length;
  const trailingText = raw.slice(trailingStart).trim();

  return {
    safetyContext,
    hasLowLungEnergy: /below 80%|<\s*80%/i.test(safetyContext),
    extracts,
    trailingText,
  };
}
