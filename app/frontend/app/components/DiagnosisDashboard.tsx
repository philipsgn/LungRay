"use client";

import { useMemo, useState } from "react";
import { Activity, AlertTriangle, ArrowRight, ChevronDown, ChevronUp, Lock, Search } from "lucide-react";
import { NIH_THRESHOLDS, classifyOperatingTier, countOperatingFindings, resolveOperatingThreshold } from "../lib/pacsUtils";
import { useLocale } from "../lib/locale";
import { OperatingMode, PredictionResponse } from "../types";
import PlainSummaryCallout from "./PlainSummaryCallout";

export type ClinicalTier = "core" | "airspace" | "research";

export interface DiseaseMeta {
  id: string;
  name: string;
  icd10: string;
  category: string;
  tier: ClinicalTier;
}

export const NIH_14_DISEASES: DiseaseMeta[] = [
  { id: "Atelectasis", name: "Atelectasis", icd10: "J98.11", category: "Volume Loss", tier: "core" },
  { id: "Cardiomegaly", name: "Cardiomegaly", icd10: "I51.7", category: "Cardiac", tier: "core" },
  { id: "Effusion", name: "Pleural Effusion", icd10: "J90", category: "Pleural", tier: "core" },
  { id: "Infiltration", name: "Infiltration", icd10: "R91", category: "Parenchyma", tier: "airspace" },
  { id: "Mass", name: "Lung Mass", icd10: "R91", category: "Focal Lesion", tier: "core" },
  { id: "Nodule", name: "Pulmonary Nodule", icd10: "R91", category: "Focal Lesion", tier: "core" },
  { id: "Pneumonia", name: "Pneumonia", icd10: "J18.9", category: "Infection", tier: "airspace" },
  { id: "Pneumothorax", name: "Pneumothorax", icd10: "J93.9", category: "Pleural", tier: "core" },
  { id: "Consolidation", name: "Consolidation", icd10: "R91", category: "Parenchyma", tier: "airspace" },
  { id: "Edema", name: "Pulmonary Edema", icd10: "J81", category: "Vascular/Interstitial", tier: "research" },
  { id: "Emphysema", name: "Emphysema", icd10: "J43.9", category: "Airway", tier: "research" },
  { id: "Fibrosis", name: "Pulmonary Fibrosis", icd10: "J84.1", category: "Interstitial", tier: "research" },
  { id: "Pleural_Thickening", name: "Pleural Thickening", icd10: "J94.9", category: "Pleural", tier: "research" },
  { id: "Hernia", name: "Diaphragmatic Hernia", icd10: "K44.9", category: "Diaphragm", tier: "research" },
];

const TIER_BADGE_STYLE: Record<ClinicalTier, string> = {
  core: "border-[var(--accent)]/30 bg-[var(--accent)]/10 text-[var(--accent)]",
  airspace: "border-sky-500/30 bg-sky-500/10 text-sky-300",
  research: "border-amber-500/30 bg-amber-500/10 text-amber-200",
};

export { NIH_THRESHOLDS };

interface DiagnosisDashboardProps {
  prediction: PredictionResponse | null;
  auditRatio?: number | null;
  auditPass?: boolean | null;
  selectedHead: string;
  selectedClass: number;
  onSelectPathology: (head: string, classIdx: number, diseaseName: string) => void;
  onNavigateToScan?: () => void;
  onBypassFailsafe?: () => void;
  isExplaining?: boolean;
  query?: string;
  onQueryChange?: (query: string) => void;
}

function validScore(value: unknown): value is number {
  return typeof value === "number" && value >= 0 && value <= 1;
}

function ScoreMeter({ score, threshold, label, active = false }: { score: number | null; threshold: number | null | undefined; label: string; active?: boolean }) {
  const { tr } = useLocale();
  const value = validScore(score) ? score : null;
  const cutoff = validScore(threshold) ? threshold : null;
  return (
    <div className="space-y-2">
      <div className="flex flex-wrap items-baseline justify-between gap-2 text-xs text-[var(--muted)]">
        <span>{label} <strong className="ml-1 text-base font-semibold tabular-nums text-[var(--ink)]">{value === null ? "—" : `${(value * 100).toFixed(1)}%`}</strong></span>
        <span className="font-mono tabular-nums">τ {cutoff === null ? "—" : `${(cutoff * 100).toFixed(1)}%`}</span>
      </div>
      <div role="meter" aria-label={label} aria-valuemin={0} aria-valuemax={100} aria-valuenow={value === null ? undefined : Number((value * 100).toFixed(1))} aria-valuetext={value === null ? tr("Chưa có", "Unavailable") : undefined} className="relative h-2 rounded-full bg-[var(--bg)] ring-1 ring-inset ring-[var(--line)]">
        <div className={`h-full rounded-full transition-[width] duration-200 motion-reduce:transition-none ${active ? "bg-[var(--accent)]" : "bg-slate-500"}`} style={{ width: `${(value ?? 0) * 100}%` }} />
        {cutoff !== null && <span aria-hidden="true" className="absolute -top-1 bottom-[-4px] w-0.5 rounded bg-[var(--gt)]" style={{ left: `${cutoff * 100}%` }} />}
      </div>
    </div>
  );
}

export default function DiagnosisDashboard({ prediction, selectedHead, selectedClass, onSelectPathology, onNavigateToScan, isExplaining = false, query, onQueryChange }: DiagnosisDashboardProps) {
  const { locale, tr } = useLocale();
  const [localQuery, setLocalQuery] = useState("");
  const [tierFilter, setTierFilter] = useState<"all" | ClinicalTier>("all");
  const [operatingMode, setOperatingMode] = useState<OperatingMode>("confirm");
  const [expanded, setExpanded] = useState(true);
  const searchQuery = query ?? localQuery;
  const blocked = Boolean(prediction && (prediction.safety?.is_safe !== true || prediction.safety?.decision !== "ACCEPT" || prediction.inference_source === "unavailable"));
  const calibrated = prediction?.calibration_version === "phase_a_platt_l2_v2" ||
    Object.values(prediction?.operating_thresholds ?? {}).some(pair => pair.fitted === true);
  const positiveCount = blocked ? 0 : countOperatingFindings(prediction, operatingMode, NIH_THRESHOLDS);
  const diseases = useMemo(() => {
    const term = searchQuery.trim().toLowerCase();
    return NIH_14_DISEASES.filter(d => (tierFilter === "all" || d.tier === tierFilter) && (!term || [d.name, d.id, d.icd10, d.category, d.tier].some(v => v.toLowerCase().includes(term)))).sort((a, b) => {
      if (!prediction || blocked) return 0;
      const aScore = prediction.head_a_prediction?.[a.id] ?? 0;
      const bScore = prediction.head_a_prediction?.[b.id] ?? 0;
      const aPositive = aScore >= resolveOperatingThreshold(a.id, operatingMode, prediction, NIH_THRESHOLDS);
      const bPositive = bScore >= resolveOperatingThreshold(b.id, operatingMode, prediction, NIH_THRESHOLDS);
      return Number(bPositive) - Number(aPositive) || bScore - aScore;
    });
  }, [searchQuery, tierFilter, operatingMode, prediction, blocked]);
  const inspect = (head: string, index: number, name: string) => {
    if (!prediction || blocked || isExplaining) return;
    onSelectPathology(head, index, name);
    onNavigateToScan?.();
  };
  const tbCard = () => {
    const data = prediction && !blocked ? prediction : null;
    const score = data?.head_b_tb_screening?.tb_probability;
    const threshold = data?.head_b_tb_screening?.threshold;
    const hasResult = validScore(score) && validScore(threshold) && typeof data?.head_b_tb_screening?.is_positive === "boolean";
    const positive = hasResult && data?.head_b_tb_screening?.is_positive === true;
    return (
      <article className="min-w-0 rounded-2xl border border-[var(--line)] bg-[var(--panel)] p-5 sm:p-6" data-testid="tb-screening-card">
        <div className="mb-5 flex flex-wrap items-start justify-between gap-3">
          <div><p className="mb-1 text-[11px] font-semibold uppercase tracking-[0.16em] text-[var(--muted)]">HEAD B · TB</p><h3 className="text-lg font-semibold text-[var(--ink)]">{tr("Lao phổi", "Tuberculosis")}</h3><p className="mt-1 text-xs text-[var(--muted)]">ICD-10 A15.0 / A16.2</p></div>
          <span className={`rounded-full border px-3 py-1.5 text-xs font-medium ${blocked ? "border-rose-500/30 bg-rose-500/10 text-rose-300" : positive ? "border-amber-500/30 bg-amber-500/10 text-amber-200" : "border-[var(--line)] text-[var(--muted)]"}`}>{blocked ? tr("Đã khóa", "Blocked") : data?.head_b_tb_screening?.fitted === false ? tr("Chưa hiệu chuẩn", "Uncalibrated") : !hasResult ? tr("Chưa có kết quả", "Pending") : positive ? tr("Vượt ngưỡng", "Above cutoff") : tr("Dưới ngưỡng", "Below cutoff")}</span>
        </div>
        <ScoreMeter score={typeof score === "number" ? score : null} threshold={threshold} label={tr("Điểm mô hình", "Model score")} active={positive} />
        <p className="mt-4 text-xs leading-relaxed text-[var(--muted)]">{data?.head_b_tb_screening?.fitted === false ? tr("Điểm nghiên cứu chưa có ngưỡng phân loại lao.", "Research score only. No TB cutoff is available.") : tr("Huấn luyện từ bộ Tawsifur Rahman TB (đa nguồn Normal/TB; cần kiểm chứng độc lập external holdout).", "Trained on Tawsifur Rahman TB dataset (multi-source normal/TB; external holdout pending).")}</p>
        <button type="button" onClick={() => inspect("head_b", 0, "Tuberculosis")} disabled={!hasResult || isExplaining} className="mt-5 inline-flex min-h-11 w-full items-center justify-center gap-2 rounded-xl border border-[var(--line)] bg-[var(--panel-card)] px-4 py-2 text-sm font-medium text-[var(--ink)] transition hover:border-[var(--accent)] focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)] disabled:cursor-not-allowed disabled:opacity-40">{tr("Xem bản đồ kích hoạt", "View heatmap")}<ArrowRight aria-hidden="true" className="h-4 w-4" /></button>
      </article>
    );
  };

  return (
    <div className="space-y-5" data-testid="findings-panel">
      <header className="flex flex-wrap items-center justify-between gap-4 rounded-2xl border border-[var(--line)] bg-[var(--panel)] p-5 sm:p-6">
        <div className="flex items-center gap-4"><span className="flex h-12 w-12 shrink-0 items-center justify-center rounded-xl border border-[var(--accent)]/20 bg-[var(--accent)]/10 text-[var(--accent)]"><Activity aria-hidden="true" className="h-5 w-5" /></span><div><p className="text-[11px] font-semibold uppercase tracking-[0.16em] text-[var(--muted)]">{tr("Kết quả mô hình", "Model findings")}</p><h2 className="mt-1 text-lg font-semibold tracking-tight text-[var(--ink)]">{calibrated ? tr("Đọc kết quả theo ngưỡng đã hiệu chuẩn", "Review calibrated model outputs") : tr("Đọc kết quả theo ngưỡng gốc của mô hình", "Review model-native threshold outputs")}</h2><p className="mt-1 text-sm text-[var(--muted)]">{tr("14 nhãn NIH phân tầng · Sàng lọc Lao phổi", "14 tiered NIH labels · TB screening")}</p></div></div>
        <span aria-live="polite" className={`inline-flex items-center gap-2 rounded-full border px-3.5 py-2 text-sm font-medium ${blocked ? "border-rose-500/30 bg-rose-500/10 text-rose-300" : "border-[var(--line)] bg-[var(--panel-card)] text-[var(--accent)]"}`}>{blocked ? <Lock aria-hidden="true" className="h-4 w-4" /> : null}{!prediction ? tr("Chờ phân tích", "Awaiting analysis") : blocked ? tr("Đã khóa · 0 phát hiện", "Blocked · 0 findings") : `${positiveCount} ${tr("nhãn vượt ngưỡng", "threshold-positive findings")}`}</span>
      </header>
      <PlainSummaryCallout tab="findings" prediction={prediction} locale={locale ?? "en"} operatingMode={operatingMode} fallbackThresholds={NIH_THRESHOLDS} />
      {blocked && <section role="alert" className="flex gap-3 rounded-2xl border border-rose-500/30 bg-rose-500/10 p-5 text-sm text-rose-100"><AlertTriangle aria-hidden="true" className="mt-0.5 h-5 w-5 shrink-0" /><div><h3 className="font-semibold">{tr("Không phát hành kết luận tự động", "Automated conclusions withheld")}</h3><p className="mt-1 text-rose-200/90">{tr("Dữ liệu bị từ chối hoặc chưa có kết quả an toàn đã xác nhận.", "Input was rejected or a verified safety decision is unavailable.")}</p>{prediction?.safety?.rejection_reasons?.length ? <ul className="mt-3 list-disc space-y-1 pl-4 text-xs leading-relaxed">{prediction.safety.rejection_reasons.map((reason, index) => <li key={index}>{reason}</li>)}</ul> : null}</div></section>}
      <section className="overflow-hidden rounded-2xl border border-[var(--line)] bg-[var(--panel)]">
        <button type="button" onClick={() => setExpanded(v => !v)} aria-expanded={expanded} aria-controls="nih-findings-grid" className="flex min-h-16 w-full items-center justify-between gap-4 px-5 py-4 text-left focus-visible:outline focus-visible:outline-2 focus-visible:outline-[var(--accent)] sm:px-6"><div><h3 className="font-semibold text-[var(--ink)]">{tr("Phân hệ NIH-14", "NIH-14 thoracic panel")}</h3><p className="mt-1 text-xs text-[var(--muted)]">{tr("Mốc vàng là ngưỡng phân loại; không phải giới hạn bình thường.", "The amber marker is the classification cutoff, not a normal-range limit.")}</p></div>{expanded ? <ChevronUp aria-hidden="true" className="h-4 w-4 shrink-0 text-[var(--muted)]" /> : <ChevronDown aria-hidden="true" className="h-4 w-4 shrink-0 text-[var(--muted)]" />}</button>
        {expanded && <div className="border-t border-[var(--line)] p-4 sm:p-6">
          <div className="mb-4 flex flex-col gap-3 lg:flex-row lg:items-center lg:justify-between">
            <label className="relative block flex-1"><span className="sr-only">{tr("Lọc kết quả", "Filter findings")}</span><Search aria-hidden="true" className="absolute left-3.5 top-3.5 h-4 w-4 text-[var(--muted)]" /><input type="search" value={searchQuery} onChange={event => { setLocalQuery(event.target.value); onQueryChange?.(event.target.value); }} placeholder={tr("Tìm tên nhãn, ICD-10 hoặc vùng giải phẫu…", "Search finding, ICD-10 or region…")} className="min-h-11 w-full rounded-xl border border-[var(--line)] bg-[var(--bg)] py-3 pl-10 pr-4 text-sm text-[var(--ink)] placeholder:text-[var(--muted)] focus:border-[var(--accent)] focus:outline-none" /></label>
            <div className="flex flex-wrap items-center gap-2">
              <div role="group" aria-label={tr("Chế độ ngưỡng vận hành", "Operating mode")} data-testid="operating-mode-toggle" className="inline-flex rounded-full border border-[var(--line)] bg-[var(--bg)] p-0.5">
                {([["triage", tr("Sàng lọc (Triage)", "Triage")], ["confirm", tr("Xác nhận (Confirm)", "Confirm")]] as const).map(([mode, label]) => (
                  <button key={mode} type="button" onClick={() => setOperatingMode(mode)} aria-pressed={operatingMode === mode} className={`min-h-8 rounded-full px-3 py-1 text-xs font-medium transition ${operatingMode === mode ? "bg-[var(--accent)] text-[var(--accent-ink)]" : "text-[var(--muted)] hover:text-[var(--ink)]"}`}>{label}</button>
                ))}
              </div>
              <div role="group" aria-label={tr("Phân tầng nhãn lâm sàng", "Clinical tier filter")} className="flex flex-wrap gap-1.5">
                {([["all", tr("Tất cả (14)", "All (14)")], ["core", tr("Cốt lõi (6)", "Core (6)")], ["airspace", tr("Nhu mô J18.9 (3)", "Airspace (3)")], ["research", tr("Nghiên cứu (5)", "Research-Only (5)")]] as const).map(([key, label]) => (
                  <button key={key} type="button" onClick={() => setTierFilter(key)} aria-pressed={tierFilter === key} className={`min-h-9 rounded-full border px-3 py-1.5 text-xs font-medium transition ${tierFilter === key ? "border-[var(--accent)] bg-[var(--accent)]/15 text-[var(--accent)]" : "border-[var(--line)] bg-[var(--panel-card)] text-[var(--muted)] hover:text-[var(--ink)]"}`}>{label}</button>
                ))}
              </div>
            </div>
          </div>
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2 text-[11px] text-[var(--muted)]">
            <span>{!prediction ? tr("Chờ kết quả phân tích.", "Awaiting analysis.") : !calibrated ? tr("Đang dùng ngưỡng gốc của mô hình (chưa hiệu chuẩn Platt-L2 cho checkpoint này).", "Using model-native cutoffs (Platt-L2 not bound to this checkpoint).") : operatingMode === "triage" ? tr("Chế độ Sàng lọc: ưu tiên độ nhạy cao, chấp nhận nhiều cảnh báo hơn.", "Triage mode: sensitivity-first cutoff (fewer missed cases).") : tr("Chế độ Xác nhận: ưu tiên giảm báo động giả (Platt-L2 Confirm).", "Confirm mode: low false-alert cutoff (Platt-L2 calibrated).")}</span>

          </div>
          <div id="nih-findings-grid" className="grid grid-cols-1 gap-3 md:grid-cols-2 xl:grid-cols-3">{diseases.map(d => {
            const index = NIH_14_DISEASES.findIndex(item => item.id === d.id);
            const result = prediction && !blocked ? prediction.head_a_prediction?.[d.id] : undefined;
            const score = validScore(result) ? result : undefined;
            const threshold = score === undefined ? undefined : resolveOperatingThreshold(d.id, operatingMode, prediction, NIH_THRESHOLDS);
            const opTier = blocked ? "NORMAL" : classifyOperatingTier(score, d.id, prediction, NIH_THRESHOLDS);
            const positive = score !== undefined && validScore(threshold) && score >= threshold;
            const selected = score !== undefined && selectedHead === "head_a" && selectedClass === index;
            const tierLabel = d.tier === "core" ? tr("Cốt lõi", "Core") : d.tier === "airspace" ? tr("Nhu mô J18.9", "Airspace") : tr("Nghiên cứu", "Research-only");
            const opBadgeClass = opTier === "CONFIRM"
              ? "border-rose-500/35 bg-rose-500/10 text-rose-300"
              : opTier === "TRIAGE"
              ? "border-amber-500/35 bg-amber-500/10 text-amber-200"
              : "border-[var(--line)] text-[var(--muted)]";
            const opBadgeText = blocked ? tr("Đã khóa", "Blocked") : score === undefined || !validScore(threshold) ? "—" : opTier === "CONFIRM" ? tr("XÁC NHẬN", "CONFIRM") : opTier === "TRIAGE" ? tr("SÀNG LỌC", "TRIAGE") : tr("Dưới ngưỡng", "Below cutoff");
            return <article key={d.id} className={`min-w-0 rounded-xl border p-4 ${selected ? "border-[var(--accent)] bg-[var(--accent)]/5" : "border-[var(--line)] bg-[var(--panel-card)]"}`}>
              <div className="mb-4 flex items-start justify-between gap-2"><div><h4 className="text-sm font-semibold text-[var(--ink)]">{d.name}</h4><p className="mt-1 flex flex-wrap items-center gap-1.5 font-mono text-[11px] text-[var(--muted)]"><span>{d.icd10} · {d.category}</span><span className={`rounded border px-1.5 py-0.5 text-[10px] font-medium ${TIER_BADGE_STYLE[d.tier]}`}>{tierLabel}</span></p></div><span data-testid={`op-tier-${d.id}`} className={`shrink-0 rounded-md border px-2 py-1 text-[10px] font-semibold uppercase tracking-wide ${opBadgeClass}`}>{opBadgeText}</span></div>
              <ScoreMeter score={score ?? null} threshold={threshold} label={tr("Điểm", "Score")} active={positive} />
              <button type="button" onClick={() => inspect("head_a",index,d.id)} disabled={score === undefined || isExplaining} aria-pressed={selected} className="mt-4 flex min-h-10 w-full items-center justify-between gap-2 border-t border-[var(--line)] pt-3 text-xs font-medium text-[var(--accent)] focus-visible:outline focus-visible:outline-2 focus-visible:outline-[var(--accent)] disabled:cursor-not-allowed disabled:opacity-40"><span>{selected ? tr("Đang xem trên ảnh", "Active in viewport") : tr("Xem bản đồ kích hoạt", "View heatmap")}</span><ArrowRight aria-hidden="true" className="h-3.5 w-3.5" /></button>
            </article>;
          })}</div>{diseases.length === 0 && <p role="status" className="py-10 text-center text-sm text-[var(--muted)]">{tr("Không có nhãn phù hợp với bộ lọc.", "No findings match this filter.")}</p>}
        </div>}
      </section>
      <div className="grid grid-cols-1 gap-5">{tbCard()}</div>
      <p className="px-1 text-xs leading-relaxed text-[var(--muted)]">{tr("Bản trình diễn nghiên cứu. Các điểm số không thay thế đánh giá chuyên môn và không xác nhận chẩn đoán.", "Research demonstration. Scores do not replace specialist review or establish a diagnosis.")}</p>
    </div>
  );
}
