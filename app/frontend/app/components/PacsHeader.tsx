"use client";

import React, { useEffect, useRef, useState } from "react";
import Link from "next/link";
import Image from "next/image";
import { installPopoverDismissal } from "../lib/pacsUtils";
import { useLocale } from "../lib/locale";
import { History, Menu, ShieldCheck, Sparkles, X } from "lucide-react";

interface Props {
  selectedModel: string;
  availableModels?: string[];
  modelLabels?: Record<string, string>;
  onSelectModel: (model: string) => void;
  failsafeEnabled: boolean;
  onToggleFailsafe: (enabled: boolean) => void;
  ttaEnabled: boolean;
  onToggleTta: (enabled: boolean) => void;
  connected: boolean | null;
  disabled: boolean;
  historyCount?: number;
  onOpenHistory?: () => void;
}

const MODELS: [string, string, string][] = [
  ["standard", "Standard CADx", "DenseNet-121 research backbone"],
  ["convnext_tiny", "AG-ConvNeXt-Tiny 512", "Anatomically gated Dense-UNet + ConvNeXt-Tiny 512px (Multi-Scale Grad-CAM++)"],
  ["unified_convnext_v5_fpn64", "Unified ConvNeXt-Tiny FPN-64", "Single-view classification and native 64×64 lesion localization"],
  ["ag_mtcnet", "AG-MTCNet", "Anatomically gated dual-pathway network"],
  ["wsol", "WSOL Specialist", "Attention-regularized weak localization model"],
  ["resnet50", "ResNet-50", "Residual 50-layer representation"],
  ["ensemble", "Consensus Ensemble", "Multi-backbone consensus voting"],
];

export default function PacsHeader({ selectedModel, availableModels = ["standard"], modelLabels = {}, onSelectModel,
  failsafeEnabled, onToggleFailsafe, ttaEnabled, onToggleTta, connected, disabled,
  historyCount = 0, onOpenHistory }: Props) {
  const { locale, setLocale, tr } = useLocale();
  const [settingsOpen, setSettingsOpen] = useState(false);
  const popoverRef = useRef<HTMLDivElement | null>(null);
  useEffect(() => {
    if (!settingsOpen || !popoverRef.current) return;
    return installPopoverDismissal(popoverRef.current, () => setSettingsOpen(false));
  }, [settingsOpen]);
  const singleView = selectedModel === "unified_convnext_v5_fpn64" || selectedModel === "convnext_tiny";
  const showTta = !singleView && ttaEnabled;
  const visibleModels = MODELS.filter(([id]) => availableModels.includes(id))
    .map(([id, label, description]) => [id, modelLabels[id] || label, description]);
  const status = connected === true ? tr("Trực tuyến", "Online") : connected === false ? tr("Ngoại tuyến", "Offline") : tr("Đang kết nối", "Connecting");
  const buttonClass = "relative inline-flex h-9 w-9 shrink-0 items-center justify-center rounded-xl border border-[var(--line)] bg-[var(--panel-card)] text-[var(--muted)] transition-colors hover:border-[var(--accent)]/50 hover:text-[var(--ink)]";

  return (
    <header className="sticky top-0 z-40 border-b border-[var(--line)] bg-[var(--panel)]/95 px-4 sm:px-6 backdrop-blur-xl">
      <div className="mx-auto flex w-full max-w-[1460px] min-h-[60px] flex-wrap items-center justify-between gap-2.5 py-2.5 md:grid md:grid-cols-[1fr_auto_1fr] md:items-center md:gap-4">
        <Link href="/" className="flex shrink-0 items-center gap-2.5 md:justify-self-start">
          <span className="inline-flex h-9 w-9 shrink-0 items-center justify-center rounded-[10px] bg-[#0D1520] p-1 ring-1 ring-white/10">
            <Image src="/brand-icon.png" alt="LungRay" width={28} height={28} className="h-7 w-7 object-contain" priority />
          </span>
          <div className="leading-none">
            <h1 className="flex items-baseline font-sans text-[20px] font-bold tracking-[-0.025em] leading-none">
              <span className="text-[var(--ink)]">Lung</span><span className="text-[var(--accent)]">Ray</span>
            </h1>
            <p className="mt-1 hidden font-mono text-[9.5px] font-medium uppercase leading-none tracking-[0.14em] text-[var(--muted)] sm:block">
              {tr("TRẠM ĐỌC PHIM", "IMAGING WORKSTATION")}
            </p>
          </div>
        </Link>
        <div className="order-3 flex w-full justify-center md:order-none md:w-auto md:justify-self-center">
          <nav aria-label={tr("Điều hướng chính", "Primary navigation")} className="inline-flex h-9 shrink-0 items-center gap-0.5 rounded-xl border border-[var(--line)] bg-[var(--bg)] p-1 text-xs font-medium">
            <Link href="/" aria-current="page" className="inline-flex h-7 items-center justify-center rounded-lg bg-[var(--accent)] px-3 font-semibold text-[var(--accent-ink)] whitespace-nowrap">
              {tr("Demo", "Demo")}
            </Link>
            <a href="/pipeline-atlas.html" className="inline-flex h-7 items-center justify-center rounded-lg px-3 text-[var(--muted)] transition-colors hover:text-[var(--ink)] whitespace-nowrap">
              Atlas
            </a>
            <Link href="/report" className="inline-flex h-7 items-center justify-center rounded-lg px-3 text-[var(--muted)] transition-colors hover:text-[var(--ink)] whitespace-nowrap">
              Report
            </Link>
          </nav>
        </div>
        <div className="flex shrink-0 items-center gap-2 md:justify-self-end">
          <div role="status" aria-live="polite" aria-label={status} className={`inline-flex h-9 shrink-0 items-center gap-2 rounded-xl border px-3 text-xs font-medium ${connected === true ? "border-emerald-500/25 bg-emerald-950/20 text-emerald-300" : connected === false ? "border-rose-500/25 bg-rose-950/20 text-rose-300" : "border-[var(--line)] text-[var(--muted)]"}`} title={connected === true ? tr("Đã kết nối máy chủ suy luận", "Connected to live inference server") : connected === false ? tr("Máy chủ suy luận chưa sẵn sàng", "Inference server unavailable") : tr("Đang kiểm tra máy chủ", "Checking server status")}>
            <span className={`h-1.5 w-1.5 rounded-full ${connected === true ? "bg-emerald-400" : connected === false ? "bg-rose-400" : "bg-slate-400"}`} />
            <span className="hidden sm:inline">{status}</span>
          </div>
          <div className="relative" ref={popoverRef}>
            <button
              type="button"
              onClick={() => setSettingsOpen(v => !v)}
              className={`${buttonClass} ${settingsOpen ? "border-[var(--accent)] text-[var(--accent)]" : ""}`}
              title={tr("Menu & Cài đặt phân tích", "Menu & Analysis Settings")}
              aria-label={tr("Menu & Cài đặt phân tích", "Menu & Analysis Settings")}
              aria-expanded={settingsOpen}
              aria-controls="analysis-settings"
            >
              {settingsOpen ? <X className="h-4 w-4" aria-hidden="true" /> : <Menu className="h-4 w-4" aria-hidden="true" />}
              {historyCount > 0 && !settingsOpen && (
                <span aria-hidden="true" className="absolute -right-1 -top-1 inline-flex h-4 min-w-4 items-center justify-center rounded-full bg-[var(--accent)] px-1 font-mono text-[9.5px] font-bold leading-none text-[var(--accent-ink)]">
                  {historyCount > 99 ? "99+" : historyCount}
                </span>
              )}
            </button>
            {settingsOpen && <div id="analysis-settings" className="absolute right-0 z-50 mt-2.5 w-[min(22rem,calc(100vw-1.5rem))] space-y-4 rounded-2xl border border-[var(--line)] bg-[var(--panel)] p-4 sm:p-5 shadow-2xl shadow-black/50">
              <div className="flex items-center justify-between gap-3">
                <span className="text-xs font-semibold text-[var(--ink)]">{tr("Ngôn ngữ", "Language")}</span>
                <div role="group" aria-label={tr("Ngôn ngữ giao diện", "Interface language")} className="inline-flex h-8 items-center gap-0.5 rounded-lg border border-[var(--line)] bg-[var(--bg)] p-0.5">
                  {(["vi", "en"] as const).map((language) => (
                    <button key={language} type="button" lang={language} aria-pressed={locale === language} aria-label={language === "vi" ? "Tiếng Việt" : "English"} onClick={() => setLocale(language)} className={`inline-flex h-6 min-w-9 items-center justify-center rounded-md px-2 font-mono text-[10.5px] font-semibold transition-colors ${locale === language ? "bg-[var(--accent)] text-[var(--accent-ink)]" : "text-[var(--muted)] hover:text-[var(--ink)]"}`}>
                      {language === "vi" ? "VN" : "EN"}
                    </button>
                  ))}
                </div>
              </div>
              {onOpenHistory && (
                <button
                  type="button"
                  onClick={() => { setSettingsOpen(false); onOpenHistory(); }}
                  className="flex w-full items-center justify-between gap-3 rounded-xl border border-[var(--line)] bg-[var(--panel-card)] px-3 py-2.5 text-xs font-medium text-[var(--ink)] transition-colors hover:border-[var(--accent)]/60"
                  aria-label={`${tr("Lịch sử", "History")} (${historyCount})`}
                  title={tr("Mở các ca đã phân tích trên thiết bị", "Switch between scans analyzed on this device")}
                >
                  <span className="inline-flex items-center gap-2">
                    <History className="h-4 w-4 text-[var(--accent)]" aria-hidden="true" />
                    <span>{tr("Lịch sử ca đã phân tích", "Scan History")}</span>
                  </span>
                  <span className="rounded-md bg-[var(--accent)]/15 px-2 py-0.5 font-mono text-[10.5px] font-semibold text-[var(--accent)]">{historyCount}</span>
                </button>
              )}
              <div className="space-y-4 border-t border-[var(--line)] pt-4">
                <div>
                  <h2 className="text-xs font-semibold uppercase tracking-wider text-[var(--muted)]">{tr("Cài đặt phân tích", "Analysis Settings")}</h2>
                  <p className="mt-1 text-xs leading-relaxed text-[var(--muted)]">{tr("Mô hình và chính sách cho lượt phân tích mới.", "Model and policy for the next analysis.")}</p>
                </div>
                <div className="flex items-start justify-between gap-4"><div className="space-y-1"><div className="flex items-center gap-2 text-xs font-semibold text-[var(--ink)]"><ShieldCheck className="h-4 w-4 text-[var(--accent)]" aria-hidden="true" />{tr("Bảo vệ đầu vào", "Safety Gate")}</div><p className="text-xs leading-relaxed text-[var(--muted)]">{tr("Từ chối ảnh không phù hợp hoặc bị hỏng", "Auto-reject non-X-ray or corrupted scans")}</p></div><button type="button" role="switch" aria-label={tr("Bảo vệ đầu vào", "Safety Gate")} aria-checked={failsafeEnabled} disabled={disabled} onClick={() => onToggleFailsafe(!failsafeEnabled)} className={`relative mt-1 inline-flex h-6 w-10 shrink-0 rounded-full border transition-colors ${failsafeEnabled ? "border-[var(--accent)] bg-[#0A7A74]" : "border-[var(--line)] bg-[var(--panel-card)]"} disabled:opacity-50`}><span className={`mt-[2px] h-[18px] w-[18px] rounded-full bg-white transition-transform ${failsafeEnabled ? "translate-x-[18px]" : "translate-x-[2px]"}`} /></button></div>
                <div className="flex items-start justify-between gap-4"><div className="space-y-1"><div className="flex items-center gap-2 text-xs font-semibold text-[var(--ink)]"><Sparkles className="h-4 w-4 text-[var(--accent)]" aria-hidden="true" />{tr("Đa góc nhìn", "Precision Mode")}</div><p className="text-xs leading-relaxed text-[var(--muted)]">{selectedModel === "unified_convnext_v5_fpn64" ? tr("Một góc nhìn với hiệu chuẩn Platt-L2.", "Single view with Platt-L2 calibration.") : selectedModel === "convnext_tiny" ? tr("AG-ConvNeXt giữ một góc nhìn, T = 1 theo hiệu chuẩn.", "AG-ConvNeXt retains one calibrated view at T = 1.") : selectedModel === "standard" ? tr("Ảnh gốc, tăng tương phản và cắt giữa", "Original, contrast-enhanced and center-cropped views") : tr("Ảnh gốc, lật ngang và điều chỉnh tương phản", "Original, horizontal-flip and contrast-adjusted views")}</p></div><button type="button" role="switch" aria-label={tr("Đa góc nhìn", "Precision Mode")} aria-checked={showTta} disabled={disabled || singleView} onClick={() => onToggleTta(!ttaEnabled)} className={`relative mt-1 inline-flex h-6 w-10 shrink-0 rounded-full border transition-colors ${showTta ? "border-[var(--accent)] bg-[#0A7A74]" : "border-[var(--line)] bg-[var(--panel-card)]"} disabled:opacity-50`}><span className={`mt-[2px] h-[18px] w-[18px] rounded-full bg-white transition-transform ${showTta ? "translate-x-[18px]" : "translate-x-[2px]"}`} /></button></div>
                {(visibleModels.length > 1 || !availableModels.includes(selectedModel)) && <div className="space-y-2.5 border-t border-[var(--line)] pt-4"><div className="text-[11px] font-semibold uppercase tracking-wider text-[var(--muted)]">{tr("Mô hình đang chọn", "Active Model")}</div><div className="flex flex-wrap gap-2">{visibleModels.map(([id,label,desc]) => <button key={id} type="button" disabled={disabled} onClick={() => onSelectModel(id)} title={desc} aria-pressed={selectedModel === id} className={`min-h-10 rounded-xl border px-3 py-2 text-xs font-medium transition-colors ${selectedModel === id ? "border-[var(--accent)] bg-[#0A7A74] text-white" : "border-[var(--line)] bg-[var(--panel-card)] text-[var(--muted)] hover:text-[var(--ink)]"} disabled:cursor-not-allowed disabled:opacity-50`}>{label}</button>)}</div></div>}
              </div>
            </div>}
          </div>
        </div>
      </div>
    </header>
  );
}
