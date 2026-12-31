"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import { History, Search, X, Clock, CheckCircle2, ShieldAlert, ArrowRight, Trash2 } from "lucide-react";
import { getMetricsSummary } from "../lib/api";
import { MetricsSummary, PredictionResponse } from "../types";
import { useLocale } from "../lib/locale";
import { hasCurrentReview } from "../lib/casePolicy";

export interface ScanHistoryItem {
  id: string;
  createdAt?: number;
  customImpression?: string;
  modelName?: string;
  clinicalGrounding?: boolean;
  maskWarning?: string;
  auditPass?: boolean | null;
  noActivation?: boolean;
  reportRevision?: number;
  signedRevision?: number | null;
  filename: string;
  previewUrl: string;
  analyzedAt: string;
  summaryLabel: string;
  tone: "clear" | "alert" | "critical" | "rejected";
  file: File;
  prediction: PredictionResponse;
  heatmapUrl: string | null;
  heatmapHasAlpha: boolean;
  contourUrl: string | null;
  contourHasAlpha: boolean;
  inLungRatio: number | null;
  selectedHead: string;
  selectedClass: number;
  selectedDiseaseName: string;
  signedOffAt: string | null;
}

interface Props {
  isOpen: boolean;
  onClose: () => void;
  items: ScanHistoryItem[];
  activeId: string | null;
  onSelect: (item: ScanHistoryItem) => void;
  onDeleteItem?: (id: string) => void;
  onClear: () => void;
}

/** Preserve recorded model provenance; never relabel an unknown study as Standard. */
export const getHistoryModelLabel = (item: ScanHistoryItem): string => {
  const display = typeof item.prediction?.model_display_name === "string" ? item.prediction.model_display_name.trim() : "";
  if (display) return display;
  const active = typeof item.prediction?.active_model === "string" ? item.prediction.active_model.trim() : "";
  const stored = typeof item.modelName === "string" ? item.modelName.trim() : "";
  const id = active || stored;
  const labels: Record<string, string> = {
    standard: "Standard CADx",
    unified_convnext_v5_fpn64: "Unified ConvNeXt-Tiny FPN-64",
    convnext_tiny: "ConvNeXt-Tiny 512",
    ag_convnext_tiny: "AG-ConvNeXt-Tiny 512",
    convnext: "ConvNeXt-Tiny 512",
    ag_mtcnet: "AG-MTCNet",
    wsol: "WSOL Specialist",
    resnet50: "ResNet-50",
    hybrid: "Hybrid Ensemble",
    ensemble: "Consensus Ensemble",
  };
  return id ? labels[id] || id : "Unknown model";
};

export default function ScanHistoryDrawer({ isOpen, onClose, items, activeId, onSelect, onDeleteItem, onClear }: Props) {
  const { tr } = useLocale();
  const [query, setQuery] = useState("");
  const panel = useRef<HTMLDivElement>(null);
  const closeRef = useRef(onClose);
  closeRef.current = onClose;

  useEffect(() => {
    if (!isOpen) return;
    const previous = document.activeElement as HTMLElement | null;
    const focusable = () => Array.from(panel.current?.querySelectorAll<HTMLElement>('button:not([disabled]), input:not([disabled]), [tabindex="0"]') ?? []);
    (panel.current?.querySelector<HTMLElement>("input") || focusable()[0] || panel.current)?.focus();
    const keydown = (event: KeyboardEvent) => {
      if (event.key === "Escape") { event.preventDefault(); closeRef.current(); }
      if (event.key === "Tab") {
        const controls = focusable(), first = controls[0], last = controls[controls.length - 1];
        if (!first) { event.preventDefault(); panel.current?.focus(); return; }
        if (event.shiftKey && (document.activeElement === first || !panel.current?.contains(document.activeElement))) {
          event.preventDefault(); last.focus();
        } else if (!event.shiftKey && (document.activeElement === last || !panel.current?.contains(document.activeElement))) {
          event.preventDefault(); first.focus();
        }
      }
    };
    document.addEventListener("keydown", keydown);
    return () => { document.removeEventListener("keydown", keydown); if (previous?.isConnected) previous.focus(); };
  }, [isOpen]);

  const [metrics, setMetrics] = useState<MetricsSummary | null>(null);
  const [metricsError, setMetricsError] = useState<boolean>(false);

  useEffect(() => {
    if (!isOpen) return;
    const ctrl = new AbortController();
    getMetricsSummary(ctrl.signal).then(res => {
      if (ctrl.signal.aborted) return;
      if (res.ok && res.data) {
        setMetrics(res.data);
        setMetricsError(false);
      } else {
        setMetrics(null);
        setMetricsError(true);
      }
    });
    return () => ctrl.abort();
  }, [isOpen]);

  const filtered = useMemo(() => {
    const value = query.trim().toLocaleLowerCase();
    return value ? items.filter(item => [item.filename, item.summaryLabel, getHistoryModelLabel(item)].some(text => text.toLocaleLowerCase().includes(value))) : items;
  }, [items, query]);
  if (!isOpen) return null;

  const badgeClass = (tone: ScanHistoryItem["tone"]) => tone === "critical" ? "border-rose-500/35 bg-rose-500/10 text-rose-200"
    : tone === "alert" ? "border-amber-500/35 bg-amber-500/10 text-amber-200"
    : tone === "rejected" ? "border-purple-500/35 bg-purple-500/10 text-purple-200"
    : "border-emerald-500/30 bg-emerald-500/10 text-emerald-200";

  return (
    <div className="fixed inset-0 z-50 flex justify-end bg-black/70 backdrop-blur-sm" onClick={onClose}>
      <div ref={panel} role="dialog" aria-modal="true" aria-labelledby="scan-history-title" tabIndex={-1}
        className="flex h-[100dvh] w-full max-w-lg flex-col border-l border-[#26384B] bg-[#0D1520] shadow-2xl outline-none"
        onClick={event => event.stopPropagation()}>
        <div className="flex items-start justify-between gap-3 border-b border-[#26384B] px-5 py-5 sm:px-6">
          <div className="min-w-0">
            <p className="mb-2 text-[10px] font-semibold uppercase tracking-[0.2em] text-[#3FD0C4]">{tr("Không gian ca mẫu", "Study workspace")}</p>
            <h2 id="scan-history-title" className="flex items-center gap-2 text-lg font-semibold text-[#E6EDF4]">
              <History className="h-5 w-5 text-[#3FD0C4]" />{tr("Lịch sử phân tích", "Scan History")}
              <span className="rounded-full bg-[#162638] px-2 py-0.5 text-xs text-[#AABBCB]">{items.length}</span>
            </h2>
            <p className="mt-2 max-w-sm text-xs leading-relaxed text-[#AABBCB]">{tr("Lưu trên trình duyệt này. Chỉ dùng ảnh mẫu đã khử định danh; xóa ca khi dùng thiết bị chung.", "Stored in this browser. Use deidentified samples only; remove studies on shared devices.")}</p>
          </div>
          <button type="button" onClick={onClose} title={tr("Đóng", "Close")} aria-label={tr("Đóng lịch sử", "Close history")}
            className="rounded-xl border border-[#26384B] p-2.5 text-[#AABBCB] transition hover:bg-[#162638] hover:text-white focus-visible:outline focus-visible:outline-2 focus-visible:outline-[#3FD0C4]">
            <X className="h-4 w-4" />
          </button>
        </div>

        {metrics && metrics.total_studies > 0 && (
          <div data-testid="telemetry-strip" className="grid grid-cols-2 gap-2 border-b border-[#26384B] bg-[#0B131E] px-5 py-3 text-[11px] sm:grid-cols-4 sm:px-6">
            <div><p className="text-[#8C9DB0]">{tr("Ca đã lưu", "DB Studies")}</p><p className="font-mono font-semibold text-[#E6EDF4]">{metrics.total_studies}</p></div>
            <div><p className="text-[#8C9DB0]">{tr("Chặn OOD", "OOD Blocks")}</p><p className="font-mono font-semibold text-purple-300">{metrics.ood_rejected_studies}</p></div>
            <div><p className="text-[#8C9DB0]">p95</p><p className="font-mono font-semibold text-[#3FD0C4]">{metrics.p95_inference_ms.toFixed(0)} ms</p></div>
            <div><p className="text-[#8C9DB0]">{tr("Đồng thuận", "HITL Agree")}</p><p className="font-mono font-semibold text-emerald-300">{metrics.clinician_agreement_rate === null ? "—" : `${(metrics.clinician_agreement_rate * 100).toFixed(0)}%`}</p></div>
          </div>
        )}
        {metricsError && (
          <p role="status" className="border-b border-[#26384B] bg-[#0B131E] px-5 py-2 text-[11px] text-[#8C9DB0] sm:px-6">
            {tr("Không thể tải telemetry từ máy chủ — hiển thị lịch sử cục bộ.", "Telemetry unavailable — showing local history.")}
          </p>
        )}

        {items.length > 0 && <div className="space-y-3 border-b border-[#26384B] px-5 py-4 sm:px-6">
          <label className="relative block">
            <span className="sr-only">{tr("Tìm theo tên ảnh, phát hiện hoặc mô hình", "Filter by filename, finding or model")}</span>
            <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-[#8C9DB0]" />
            <input type="search" value={query} onChange={event => setQuery(event.target.value)}
              placeholder={tr("Tìm ảnh, phát hiện hoặc mô hình…", "Filter by filename, finding or model...")}
              className="w-full rounded-xl border border-[#26384B] bg-[#111C2B] py-3 pl-10 pr-3 text-sm text-[#E6EDF4] placeholder-[#8C9DB0] outline-none focus:border-[#3FD0C4]" />
          </label>
          <div className="flex items-center justify-between gap-2 text-xs text-[#AABBCB]">
            <span aria-live="polite">{filtered.length} {tr("ca hiển thị", "studies shown")}</span>
            <button type="button" onClick={onClear} title="Clear session history" className="inline-flex items-center gap-1.5 rounded-lg px-2 py-1.5 text-[#AABBCB] hover:bg-rose-950/40 hover:text-rose-200">
              <Trash2 className="h-3.5 w-3.5" />{tr("Xóa lịch sử", "Clear history")}
            </button>
          </div>
        </div>}

        <div className="min-h-0 flex-1 space-y-3 overflow-y-auto px-4 py-4 sm:px-5">
          {filtered.map(item => {
            const signedCurrent = hasCurrentReview(item.reportRevision, item.signedRevision, item.signedOffAt);
            return <article key={item.id} className={`group flex items-stretch rounded-2xl border transition ${activeId === item.id ? "border-[#3FD0C4] bg-[#112B35]" : "border-[#26384B] bg-[#111C2B] hover:border-[#3FD0C4]/50"}`}>
              <button type="button" onClick={() => { onSelect(item); onClose(); }} aria-current={activeId === item.id ? "true" : undefined}
                className="flex min-w-0 flex-1 items-center gap-3 rounded-2xl p-3 text-left focus-visible:outline focus-visible:outline-2 focus-visible:outline-[#3FD0C4]">
                <div className="h-16 w-14 shrink-0 overflow-hidden rounded-lg border border-[#26384B] bg-black">
                  {/* eslint-disable-next-line @next/next/no-img-element */}
                  <img src={item.previewUrl} alt={item.filename} className="h-full w-full object-cover" />
                </div>
                <div className="min-w-0 flex-1 space-y-2">
                  <p className="truncate text-sm font-medium text-[#E6EDF4]" title={item.filename}>{item.filename}</p>
                  <div className="flex flex-wrap items-center gap-1.5">
                    <span className={`rounded-md border px-2 py-1 text-[11px] font-medium ${badgeClass(item.tone)}`}>
                      {item.tone === "rejected" && <ShieldAlert className="mr-1 inline h-3 w-3" />}{item.summaryLabel}
                    </span>
                    <span data-testid="history-model-badge" className="max-w-full break-all rounded-md border border-[#31475C] bg-[#0B131E] px-2 py-1 text-[11px] font-medium text-[#BBCDDD]">{getHistoryModelLabel(item)}</span>
                  </div>
                  <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[11px] text-[#AABBCB]">
                    <span className="inline-flex items-center gap-1"><Clock className="h-3 w-3" />{item.analyzedAt}</span>
                    <span className={`rounded border px-1.5 py-0.5 text-[10px] font-mono ${item.prediction?.study_id ? "border-[#3FD0C4]/30 text-[#3FD0C4]" : "border-[#31475C] text-[#8C9DB0]"}`}>{item.prediction?.study_id ? "Persisted" : "Local Cache"}</span>
                    {signedCurrent && <span className="inline-flex items-center gap-1 text-emerald-300"><CheckCircle2 className="h-3 w-3" />{tr("Đã duyệt bản demo", "Demo reviewed")}</span>}
                  </div>
                </div>
                <ArrowRight className="hidden h-4 w-4 shrink-0 text-[#3FD0C4] sm:block" />
              </button>
              {onDeleteItem && <button type="button" onClick={() => onDeleteItem(item.id)}
                aria-label={`${tr("Xóa ca", "Remove study")} ${item.filename}`} title="Remove from local history"
                className="m-2 self-start rounded-lg p-2.5 text-[#8C9DB0] hover:bg-rose-950/40 hover:text-rose-200 focus-visible:outline focus-visible:outline-2 focus-visible:outline-[#3FD0C4]">
                <X className="h-4 w-4" />
              </button>}
            </article>;
          })}
          {items.length === 0 && <div className="space-y-3 px-6 py-16 text-center">
            <History className="mx-auto h-10 w-10 text-[#60798E]" />
            <p className="text-base font-medium text-[#E6EDF4]">{tr("Chưa có ca phân tích", "No scans analyzed yet")}</p>
            <p className="text-sm leading-relaxed text-[#AABBCB]">{tr("Chọn ảnh mẫu và chạy phân tích. Kết quả sẽ được lưu tại đây để mở lại.", "Choose a deidentified sample and run analysis. Its results will be available here to restore.")}</p>
          </div>}
          {items.length > 0 && filtered.length === 0 && <div className="px-6 py-12 text-center text-sm text-[#AABBCB]">{tr("Không có ca phù hợp.", "No matching scans found.")}</div>}
        </div>
      </div>
    </div>
  );
}
