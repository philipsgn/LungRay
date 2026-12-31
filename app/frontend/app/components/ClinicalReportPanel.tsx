"use client";

import { useLayoutEffect, useRef, useState } from "react";
import Image from "next/image";
import { ArrowRight, CheckCircle2, ClipboardCheck, FileText, Lock, Printer, ShieldAlert } from "lucide-react";
import { submitStudyReview } from "../lib/api";
import { useLocale } from "../lib/locale";
import { resolveDiseaseThreshold } from "../lib/pacsUtils";
import { PredictionResponse } from "../types";
import { NIH_14_DISEASES, NIH_THRESHOLDS } from "./DiagnosisDashboard";
import PlainSummaryCallout from "./PlainSummaryCallout";

export interface ClinicalReportPanelProps {
  prediction: PredictionResponse | null;
  filename: string;
  selectedModel: string;
  previewUrl: string | null;
  heatmapUrl: string | null;
  targetDiseaseName: string;
  inLungRatio: number | null;
  maskWarning: string;
  isExplaining: boolean;
  customImpression: string;
  onImpressionChange: (value: string) => void;
  signedOffAt: string | null;
  canSignOff: boolean;
  canExport: boolean;
  withheldReason: string | null;
  onSignOff: () => void;
  onOpenRag: () => void;
  onReopenReview?: () => void;
  reportRevision?: number;
  alpha?: number;
  heatmapHasAlpha?: boolean;
}

const sourceText = (value: string | undefined) => value?.replace(/<[^>]*>/g, "") ?? "";

/** The shared case controller owns safety/action policy; this panel only presents it. */
export default function ClinicalReportPanel({ prediction, filename, selectedModel, previewUrl, heatmapUrl, targetDiseaseName, inLungRatio, maskWarning, isExplaining, customImpression, onImpressionChange, signedOffAt, canSignOff: allowReview, canExport: allowExport, withheldReason: reason, onSignOff, onOpenRag, onReopenReview, reportRevision, alpha = 45, heatmapHasAlpha = true }: ClinicalReportPanelProps) {
  const { locale, tr } = useLocale();
  const [hitlAgreement, setHitlAgreement] = useState<"AGREE" | "FALSE_POSITIVE">("AGREE");
  const [syncMessage, setSyncMessage] = useState<string>("");
  const [syncError, setSyncError] = useState<string>("");
  const [submitting, setSubmitting] = useState<boolean>(false);
  const submitGenRef = useRef(0);
  const studyKey = prediction?.study_id ?? `${filename}:${prediction?.inference_time_ms ?? 0}`;

  useLayoutEffect(() => {
    submitGenRef.current += 1;
    setHitlAgreement("AGREE");
    setSyncMessage("");
    setSyncError("");
    setSubmitting(false);
  }, [studyKey]);

  // A late acknowledgement must never approve another revision or an unmounted case.
  useLayoutEffect(() => {
    setSubmitting(false);
    setSyncMessage("");
    setSyncError("");
    return () => { submitGenRef.current += 1; };
  }, [studyKey, reportRevision, allowReview, isExplaining]);

  const accepted = prediction?.safety?.decision === "ACCEPT" && prediction.safety.is_safe === true
    && prediction.inference_source !== "unavailable";
  const withheldReason = reason || (!accepted || prediction?.report?.is_blocked !== false || prediction.report.status !== "GENERATED"
    ? tr("Chưa thể xác nhận an toàn cho báo cáo.", "Report clearance could not be confirmed.") : null);
  const canExport = allowExport && !withheldReason && !isExplaining;
  const canSignOff = allowReview && !withheldReason && !isExplaining;
  // The controller seeds the review draft with the source impression, including on history restore.
  const sourceImpression = sourceText(prediction?.report?.impression);
  const hideDraft = Boolean((withheldReason || isExplaining) && sourceImpression && customImpression?.includes(sourceImpression));
  const print = () => { if (canExport) window.print(); };
  const canSubmitReview = canSignOff && !submitting && !signedOffAt;
  const approve = async () => {
    if (!canSubmitReview) return;
    setSyncError("");
    setSyncMessage("");
    if (prediction?.study_id && prediction.safety?.is_safe === true && !prediction.report?.is_blocked) {
      const gen = ++submitGenRef.current;
      setSubmitting(true);
      try {
        const result = await submitStudyReview(prediction.study_id, {
          status: hitlAgreement === "FALSE_POSITIVE" ? "OVERRIDDEN" : "SIGNED",
          agreement: hitlAgreement,
          impression: customImpression,
        });
        if (gen !== submitGenRef.current) return;
        if (result.ok && result.data) {
          onSignOff();
          setSyncMessage(
            tr(
              `Đã lưu kiểm toán (rev #${result.data.revision_no})`,
              `Persisted to audit log (rev #${result.data.revision_no})`
            )
          );
        } else if (result.networkError) {
          onSignOff();
          setSyncMessage(
            tr(
              "Mất kết nối máy chủ — đã lưu cục bộ trên trình duyệt (chưa đồng bộ).",
              "Server unreachable — saved locally in this browser only (unsynced)."
            )
          );
        } else {
          setSyncError(
            tr(
              `Máy chủ từ chối xác nhận (HTTP ${result.status ?? "?"}). Chưa ghi nhận duyệt.`,
              `Server rejected review (HTTP ${result.status ?? "?"}). Sign-off was not recorded.`
            )
          );
        }
      } finally {
        if (gen === submitGenRef.current) setSubmitting(false);
      }
      return;
    }
    onSignOff();
  };
  const finiteRatio = inLungRatio !== null && Number.isFinite(inLungRatio) && inLungRatio >= 0 && inLungRatio <= 1;

  if (!prediction) {
    return <section className="rounded-2xl border border-[var(--line)] bg-[var(--panel)] px-6 py-16 text-center"><FileText aria-hidden="true" className="mx-auto mb-4 h-8 w-8 text-[var(--muted)]" /><h2 className="text-lg font-semibold text-[var(--ink)]">{tr("Chưa có bản báo cáo", "No report available")}</h2><p className="mt-2 text-sm text-[var(--muted)]">{tr("Phân tích một ảnh X-quang để xem báo cáo tham khảo theo ca.", "Analyze a radiograph to review its case-grounded draft.")}</p></section>;
  }

  return (
    <article className="report-document overflow-hidden rounded-2xl border border-[var(--line)] bg-[var(--panel)] text-[var(--ink)] print:rounded-none print:border-0 print:bg-white print:text-black" data-testid="clinical-report-panel">
      <header className="flex flex-wrap items-start justify-between gap-6 border-b border-[var(--line)] p-5 sm:p-8 print:border-black">
        <div className="max-w-xl"><p className="mb-2 text-[11px] font-semibold uppercase tracking-[0.18em] text-[var(--accent)] print:text-black">LungRay · {tr("Báo cáo tham khảo", "Research report")}</p><h2 className="text-xl font-semibold tracking-tight sm:text-2xl">{tr("Bản đọc hỗ trợ theo ca", "Case review workspace")}</h2><p className="mt-2 text-sm leading-relaxed text-[var(--muted)] print:text-black">{tr("Bản trình diễn nghiên cứu · Không dùng để xác nhận chẩn đoán", "Research demonstration · Does not establish a clinical diagnosis")}</p></div>
        <dl className="grid gap-2 text-xs text-[var(--muted)] print:text-black"><div><dt className="inline">{tr("Ảnh", "Study")}: </dt><dd className="inline break-all font-mono text-[var(--ink)] print:text-black">{filename || "—"}</dd></div><div><dt className="inline">{tr("Mô hình", "Model")}: </dt><dd className="inline font-medium text-[var(--ink)] print:text-black">{prediction.model_display_name ?? selectedModel}</dd></div><div><dt className="inline">{tr("Thời gian xử lý", "Processing")}: </dt><dd className="inline font-mono tabular-nums text-[var(--ink)] print:text-black">{Number.isFinite(prediction.inference_time_ms) ? `${prediction.inference_time_ms.toFixed(0)} ms` : "—"}</dd></div>{reportRevision !== undefined && <div><dt className="inline">{tr("Phiên bản báo cáo", "Report revision")}: </dt><dd className="inline font-mono text-[var(--ink)] print:text-black">{reportRevision}</dd></div>}</dl>
      </header>

      <div className="space-y-7 p-5 sm:p-8">
        <PlainSummaryCallout tab="report" prediction={prediction} locale={locale ?? "en"} isExplaining={isExplaining}
          withheldReason={withheldReason} canShowImpression={canExport} fallbackThresholds={NIH_THRESHOLDS} />
        <section aria-labelledby="report-impression-title" className={`rounded-xl border p-4 sm:p-5 ${withheldReason ? "border-amber-500/30 bg-amber-500/10" : "border-[var(--line)] bg-[var(--panel-card)]"} print:border-black print:bg-white`}>
          <div className="mb-3 flex items-center justify-between gap-3"><h3 id="report-impression-title" className="text-xs font-semibold uppercase tracking-[0.12em] text-[var(--muted)] print:text-black">{tr("Kết luận tự động", "Automated impression")}</h3>{withheldReason && <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-amber-200 print:text-black"><Lock aria-hidden="true" className="h-3.5 w-3.5" />{tr("Tạm giữ", "Withheld")}</span>}</div>
          <p data-testid="report-impression" className="text-sm leading-7">{withheldReason || (isExplaining ? tr("Đang tạo bản đồ kích hoạt…", "Generating activation map…") : sourceText(prediction.report?.impression) || tr("Chưa có kết luận cho ca này.", "No impression is available for this study."))}</p>
          {maskWarning && <p className="mt-4 flex gap-2 border-t border-[var(--line)] pt-3 text-xs leading-relaxed text-amber-200 print:border-black print:text-black"><ShieldAlert aria-hidden="true" className="mt-0.5 h-4 w-4 shrink-0" /><span>{maskWarning}</span></p>}
          {finiteRatio && <p className="mt-3 text-xs text-[var(--muted)] print:text-black">{tr("Năng lượng trong vùng giải phẫu đang xem", "Energy inside the selected anatomical region")}: <span className="font-mono tabular-nums">{(inLungRatio! * 100).toFixed(1)}%</span>. {tr("Đây là chỉ số kiểm toán XAI, không phải độ tin cậy chẩn đoán.", "This is an XAI audit measure, not diagnostic confidence.")}</p>}
        </section>

        {previewUrl && <section className="grid grid-cols-1 gap-4 sm:grid-cols-2" aria-label={tr("Ảnh và bản đồ kích hoạt", "Radiograph and activation map")}>
          <figure><div className="relative aspect-square overflow-hidden rounded-xl border border-[var(--line)] bg-black print:border-black"><Image src={previewUrl} alt={tr("Ảnh X-quang gốc", "Original radiograph")} fill className="object-contain" /></div><figcaption className="mt-2 text-xs text-[var(--muted)] print:text-black">{tr("Ảnh X-quang gốc", "Original radiograph")}</figcaption></figure>
          <figure><div className="relative aspect-square overflow-hidden rounded-xl border border-[var(--line)] bg-black print:border-black">{accepted && heatmapUrl ? <><Image src={previewUrl} alt={tr("Ảnh X-quang gốc", "Original radiograph")} fill className="object-contain" /><Image src={heatmapUrl} alt={tr("Lớp phủ định vị", "Localization overlay")} fill className="object-contain" style={{ opacity: Math.max(0, Math.min(100, alpha)) / 100, mixBlendMode: heatmapHasAlpha ? "normal" : "screen" }} /></> : <div className="flex h-full items-center justify-center p-6 text-center text-sm text-slate-400">{tr("Chưa có bản đồ kích hoạt", "Heatmap not generated")}</div>}</div><figcaption className="mt-2 text-xs text-[var(--muted)] print:text-black">{prediction?.active_model === "unified_convnext_v5_fpn64" ? "FPN-64" : "Grad-CAM++"} · {targetDiseaseName}</figcaption></figure>
        </section>}

        {accepted && <section aria-labelledby="report-findings-title"><div className="mb-3 flex flex-wrap items-center justify-between gap-2"><h3 id="report-findings-title" className="text-sm font-semibold">{tr("Các nhãn NIH-14", "NIH-14 findings summary")}</h3><p className="text-xs text-[var(--muted)] print:text-black">{tr("Tên y khoa và nội dung nguồn được giữ nguyên", "Medical names and source content are preserved")}</p></div><div className="overflow-x-auto rounded-xl border border-[var(--line)] print:overflow-visible print:rounded-none print:border-black"><table className="w-full text-left text-xs"><thead className="border-b border-[var(--line)] bg-[var(--panel-card)] text-[var(--muted)] print:border-black print:bg-white print:text-black"><tr><th className="px-4 py-3 font-medium">{tr("Nhãn", "Finding")}</th><th className="px-4 py-3 font-medium">ICD-10</th><th className="px-4 py-3 font-medium">{tr("Điểm / ngưỡng", "Score / cutoff")}</th><th className="px-4 py-3 font-medium">{tr("Trạng thái", "Status")}</th></tr></thead><tbody className="divide-y divide-[var(--line)] print:divide-black">{NIH_14_DISEASES.map(disease => {
          const value = prediction.head_a_prediction?.[disease.id] ?? NaN;
          const score = Number.isFinite(value) && value >= 0 && value <= 1 ? value : undefined;
          const threshold = resolveDiseaseThreshold(prediction,disease.id,NIH_THRESHOLDS);
          const detected = score !== undefined && score >= threshold;
          return <tr key={disease.id}><td className="px-4 py-3 font-medium">{disease.name}</td><td className="px-4 py-3 font-mono text-[var(--muted)] print:text-black">{disease.icd10}</td><td className="whitespace-nowrap px-4 py-3 font-mono tabular-nums">{score === undefined || !Number.isFinite(score) ? "—" : `${(score * 100).toFixed(1)}%`} / {Number.isFinite(threshold) ? (threshold * 100).toFixed(1) + "%" : "—"}</td><td className="px-4 py-3"><span className={detected ? "font-medium text-[var(--accent)] print:text-black" : "text-[var(--muted)] print:text-black"}>{score === undefined || !Number.isFinite(threshold) ? "—" : detected ? tr("Vượt ngưỡng", "Above cutoff") : tr("Dưới ngưỡng", "Below cutoff")}</span></td></tr>;
        })}</tbody></table></div></section>}

        {!withheldReason && !isExplaining && Array.isArray(prediction.report?.recommendations) && prediction.report.recommendations.length ? <section className="rounded-xl border border-[var(--line)] bg-[var(--panel-card)] p-4 sm:p-5 print:border-black print:bg-white"><h3 className="mb-3 text-sm font-semibold">{tr("Khuyến nghị tham khảo từ nguồn", "Source reference recommendations")}</h3><ul className="list-disc space-y-2 pl-4 text-sm leading-relaxed">{prediction.report.recommendations.map((recommendation,index) => <li key={index}>{sourceText(recommendation)}</li>)}</ul></section> : null}

        <section className="rounded-xl border border-[var(--line)] p-4 sm:p-5 print:border-black" aria-labelledby="demo-review-title"><div className="mb-3 flex flex-wrap items-center justify-between gap-3"><h3 id="demo-review-title" className="flex items-center gap-2 text-sm font-semibold"><ClipboardCheck aria-hidden="true" className="h-4 w-4 text-[var(--accent)] print:text-black" />{tr("Ghi chú và duyệt bản demo", "Demo notes and review")}</h3>{signedOffAt && <span data-testid="report-signature" className="inline-flex items-center gap-1.5 rounded-full border border-[var(--accent)]/30 bg-[var(--accent)]/10 px-3 py-1.5 text-xs font-medium text-[var(--accent)] print:border-black print:bg-white print:text-black"><CheckCircle2 aria-hidden="true" className="h-3.5 w-3.5" />{tr("Đã duyệt demo", "Demo reviewed")} · {signedOffAt}</span>}</div><p className="mb-4 text-xs leading-relaxed text-[var(--muted)] print:text-black">{prediction.study_id ? tr("Khi xác nhận, ghi chú và phản hồi sẽ được gửi lên máy chủ kiểm toán nếu được cấp quyền; nếu mất mạng sẽ chỉ lưu tạm trên trình duyệt. Đây không phải chữ ký lâm sàng được xác thực.", "When confirmed, notes and feedback are submitted for review when authorized. If offline, they are saved in this browser only. This is not an authenticated clinical signature.") : tr("Xác nhận chỉ lưu trên trình duyệt này, gắn với phiên bản báo cáo hiện tại. Đây không phải chữ ký lâm sàng được xác thực.", "Review is stored only in this browser and bound to the current report revision. It is not an authenticated clinical signature.")}</p><label className="block print:hidden"><span className="sr-only">{tr("Ghi chú bản demo", "Demo review notes")}</span><textarea rows={4} value={hideDraft ? "" : customImpression} onChange={event => onImpressionChange(event.target.value)} disabled={hideDraft || Boolean(signedOffAt) || submitting} placeholder={tr("Ghi nhận xét cho bản demo; không nhập thông tin định danh bệnh nhân…", "Add demo review notes; do not enter patient-identifying information…")} className="w-full rounded-xl border border-[var(--line)] bg-[var(--bg)] p-3 text-sm leading-relaxed text-[var(--ink)] placeholder:text-[var(--muted)] focus:border-[var(--accent)] focus:outline-none disabled:opacity-60" /></label>{canExport && customImpression && <p className="hidden whitespace-pre-wrap text-sm print:block">{customImpression}</p>}{signedOffAt && onReopenReview && <button type="button" data-testid="report-reopen" onClick={onReopenReview} className="mt-4 inline-flex min-h-11 items-center gap-2 rounded-xl border border-[var(--line)] px-4 py-2 text-sm font-medium text-[var(--accent)] hover:border-[var(--accent)] focus-visible:outline focus-visible:outline-2 focus-visible:outline-[var(--accent)] print:hidden">{tr("Chỉnh sửa thành bản mới", "Reopen as new revision")}</button>}<div className="mt-4 flex flex-wrap items-center justify-between gap-3 print:hidden"><div className="space-y-2"><div role="group" aria-label={tr("Phản hồi HITL", "Clinician HITL feedback")} className="inline-flex rounded-xl border border-[var(--line)] bg-[var(--bg)] p-0.5">{([["AGREE", tr("Đồng ý AI", "Agree")], ["FALSE_POSITIVE", tr("Báo dương tính giả", "Flag False Positive")]] as const).map(([val, label]) => <button key={val} type="button" disabled={!canSubmitReview} aria-pressed={hitlAgreement === val} onClick={() => setHitlAgreement(val)} className={`min-h-8 rounded-lg px-3 py-1 text-xs font-medium transition disabled:cursor-not-allowed disabled:opacity-40 ${hitlAgreement === val ? "bg-[var(--accent)]/20 text-[var(--accent)]" : "text-[var(--muted)] hover:text-[var(--ink)]"}`}>{label}</button>)}</div>{syncError ? <p role="alert" className="max-w-lg text-xs font-medium leading-relaxed text-rose-300">{syncError}</p> : <p role="status" aria-live="polite" className="max-w-lg text-xs leading-relaxed text-[var(--muted)]">{withheldReason ? tr("Chưa thể duyệt hoặc xuất khi kết luận tự động đang bị giữ lại.", "Review and export are locked while the automated impression is withheld.") : syncMessage || tr("Kiểm tra dữ liệu và bản đồ kích hoạt trước khi xác nhận.", "Review the source data and activation map before confirming.")}</p>}</div><button type="button" data-testid="report-signoff" disabled={!canSubmitReview} onClick={approve} className="inline-flex min-h-11 items-center justify-center gap-2 rounded-xl bg-[var(--accent)] px-4 py-2.5 text-sm font-semibold text-[var(--accent-ink)] transition hover:brightness-110 focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)] disabled:cursor-not-allowed disabled:opacity-35"><CheckCircle2 aria-hidden="true" className="h-4 w-4" />{submitting ? tr("Đang lưu…", "Saving…") : tr("Xác nhận bản demo", "Review demo report")}</button></div></section>

        <footer className="space-y-4 border-t border-[var(--line)] pt-5 print:border-black"><p className="text-xs leading-relaxed text-[var(--muted)] print:text-black">{sourceText(prediction.report?.disclaimer) || tr("Chỉ dùng cho nghiên cứu và trình diễn. Không sử dụng cho quyết định lâm sàng.", "For research and demonstration only. Do not use for clinical decisions.")}</p><div className="flex flex-wrap items-center justify-between gap-3 print:hidden"><div className="flex flex-wrap gap-2"><button type="button" data-testid="report-print" disabled={!canExport} onClick={print} className="inline-flex min-h-11 items-center gap-2 rounded-xl border border-[var(--line)] bg-[var(--panel-card)] px-4 py-2 text-sm font-medium hover:border-[var(--accent)] focus-visible:outline focus-visible:outline-2 focus-visible:outline-[var(--accent)] disabled:cursor-not-allowed disabled:opacity-35"><Printer aria-hidden="true" className="h-4 w-4" />{tr("In bản tham khảo", "Print report")}</button><button type="button" data-testid="report-pdf" disabled={!canExport} onClick={print} className="min-h-11 rounded-xl border border-[var(--line)] px-4 py-2 text-sm font-medium hover:border-[var(--accent)] focus-visible:outline focus-visible:outline-2 focus-visible:outline-[var(--accent)] disabled:cursor-not-allowed disabled:opacity-35">{tr("Lưu PDF", "Save as PDF")}</button></div><button type="button" onClick={onOpenRag} className="inline-flex min-h-11 items-center gap-2 rounded-xl px-3 py-2 text-sm font-medium text-[var(--accent)] focus-visible:outline focus-visible:outline-2 focus-visible:outline-[var(--accent)]">{tr("Xem tài liệu tham khảo", "Consult reference sources")}<ArrowRight aria-hidden="true" className="h-4 w-4" /></button></div></footer>
      </div>
    </article>
  );
}
