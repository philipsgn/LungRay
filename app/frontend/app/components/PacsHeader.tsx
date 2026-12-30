"use client";

import React, { useEffect, useRef, useState } from "react";
import Link from "next/link";
import Image from "next/image";
import { installPopoverDismissal } from "../lib/pacsUtils";
import { useLocale } from "../lib/locale";
import { History, Settings, ShieldCheck, Sparkles } from "lucide-react";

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
  const visibleModels = MODELS.filter(([id]) => availableModels.includes(id))
    .map(([id, label, description]) => [id, modelLabels[id] || label, description]);
  const status = connected === true ? tr("Trực tuyến", "Online") : connected === false ? tr("Ngoại tuyến", "Offline") : tr("Đang kết nối", "Connecting");
  const buttonClass = "inline-flex min-h-10 items-center justify-center gap-2 rounded-xl border border-[var(--line)] bg-[var(--panel-card)] px-2.5 text-xs font-medium text-[var(--muted)] transition-colors hover:border-[var(--accent)]/50 hover:text-[var(--ink)]";

  return (
    <header className="sticky top-0 z-40 border-b border-[var(--line)] bg-[var(--panel)]/95 px-3 py-3 backdrop-blur-xl sm:px-6 lg:px-8">
      <div className="mx-auto flex w-full max-w-[1750px] items-center justify-between gap-2 sm:gap-4">
        <div className="flex min-w-0 shrink-0 items-center gap-2.5 sm:gap-3">
          <Image src="/brand-icon.png" alt="LungRay" width={40} height={40} className="h-8 w-8 shrink-0 object-contain sm:h-10 sm:w-10" priority />
          <div className="leading-none">
            <h1 className="flex items-baseline text-xl font-semibold tracking-tight sm:text-2xl"><span className="text-[var(--ink)]">Lung</span><span className="text-[var(--accent)]">Ray</span></h1>
            <p className="mt-1.5 hidden text-[10px] font-medium tracking-[.13em] text-[var(--muted)] sm:block">{tr("TRẠM ĐỌC PHIM", "IMAGING WORKSTATION")}</p>
          </div>
          <nav aria-label={tr("Điều hướng chính", "Primary navigation")} className="ml-1 sm:ml-3 inline-flex items-center rounded-xl border border-[var(--line)] bg-[var(--bg)] p-1 text-xs font-medium">
            <Link href="/" aria-current="page" className="rounded-lg bg-[var(--accent)] px-2.5 py-1.5 font-semibold text-[var(--accent-ink)] whitespace-nowrap">
              {tr("Demo", "Demo")}
            </Link>
            <a href="/pipeline-atlas.html" className="rounded-lg px-2.5 py-1.5 text-[var(--muted)] transition-colors hover:text-[var(--ink)] whitespace-nowrap">
              Atlas
            </a>
            <Link href="/report" className="rounded-lg px-2.5 py-1.5 text-[var(--muted)] transition-colors hover:text-[var(--ink)] whitespace-nowrap">
              Report
            </Link>
          </nav>
        </div>
        <div className="flex min-w-0 items-center gap-1.5 sm:gap-2">
          <div role="group" aria-label={tr("Ngôn ngữ giao diện", "Interface language")} className="flex min-h-10 items-center rounded-xl border border-[var(--line)] bg-[var(--bg)] p-1">
            {(["vi", "en"] as const).map((language) => <button key={language} type="button" lang={language} aria-pressed={locale === language} aria-label={language === "vi" ? "Tiếng Việt" : "English"} onClick={() => setLocale(language)} className={`min-h-8 min-w-7 rounded-lg px-1.5 text-[10px] font-semibold transition-colors ${locale === language ? "bg-[var(--accent)] text-[var(--accent-ink)]" : "text-[var(--muted)] hover:text-[var(--ink)]"}`}>{language === "vi" ? "VN" : "EN"}</button>)}
          </div>
          {onOpenHistory && <button type="button" onClick={onOpenHistory} className={buttonClass} aria-label={`${tr("Lịch sử", "History")} (${historyCount})`} title={tr("Mở các ca đã phân tích trên thiết bị", "Switch between scans analyzed on this device")}><History className="h-4 w-4 text-[var(--accent)]" aria-hidden="true" /><span className="hidden sm:inline">{tr("Lịch sử", "History")}</span>{historyCount > 0 && <span className="hidden font-mono text-[10px] text-[var(--accent)] sm:inline">({historyCount})</span>}</button>}
          <div className="relative" ref={popoverRef}>
            <button type="button" onClick={() => setSettingsOpen(v => !v)} className={`${buttonClass} ${settingsOpen ? "border-[var(--accent)] text-[var(--accent)]" : ""}`} title={tr("Cài đặt phân tích", "Analysis Settings")} aria-label={tr("Cài đặt phân tích", "Analysis Settings")} aria-expanded={settingsOpen} aria-controls="analysis-settings"><Settings className="h-4 w-4" aria-hidden="true" /></button>
            {settingsOpen && <div id="analysis-settings" className="absolute right-0 z-50 mt-3 w-[min(22rem,calc(100vw-1.5rem))] space-y-5 rounded-2xl border border-[var(--line)] bg-[var(--panel)] p-5 shadow-2xl shadow-black/50">
              <div><h2 className="text-sm font-semibold text-[var(--ink)]">{tr("Cài đặt phân tích", "Analysis Settings")}</h2><p className="mt-1 text-xs leading-relaxed text-[var(--muted)]">{tr("Mô hình và chính sách cho lượt phân tích mới.", "Model and policy for the next analysis.")}</p></div>
              <div className="flex items-start justify-between gap-4"><div className="space-y-1"><div className="flex items-center gap-2 text-xs font-semibold text-[var(--ink)]"><ShieldCheck className="h-4 w-4 text-[var(--accent)]" aria-hidden="true" />{tr("Bảo vệ đầu vào", "Safety Gate")}</div><p className="text-xs leading-relaxed text-[var(--muted)]">{tr("Từ chối ảnh không phù hợp hoặc bị hỏng", "Auto-reject non-X-ray or corrupted scans")}</p></div><button type="button" role="switch" aria-label={tr("Bảo vệ đầu vào", "Safety Gate")} aria-checked={failsafeEnabled} disabled={disabled} onClick={() => onToggleFailsafe(!failsafeEnabled)} className={`relative mt-1 inline-flex h-6 w-10 shrink-0 rounded-full border transition-colors ${failsafeEnabled ? "border-[var(--accent)] bg-[#0A7A74]" : "border-[var(--line)] bg-[var(--panel-card)]"} disabled:opacity-50`}><span className={`mt-[2px] h-[18px] w-[18px] rounded-full bg-white transition-transform ${failsafeEnabled ? "translate-x-[18px]" : "translate-x-[2px]"}`} /></button></div>
              <div className="flex items-start justify-between gap-4"><div className="space-y-1"><div className="flex items-center gap-2 text-xs font-semibold text-[var(--ink)]"><Sparkles className="h-4 w-4 text-[var(--accent)]" aria-hidden="true" />{tr("Đa góc nhìn", "Precision Mode")}</div><p className="text-xs leading-relaxed text-[var(--muted)]">{selectedModel === "convnext_tiny" ? tr("AG-ConvNeXt giữ một góc nhìn, T = 1 theo hiệu chuẩn.", "AG-ConvNeXt retains one calibrated view at T = 1.") : tr("Ảnh gốc, lật ngang và điều chỉnh tương phản", "Original, horizontal-flip and contrast-adjusted views")}</p></div><button type="button" role="switch" aria-label={tr("Đa góc nhìn", "Precision Mode")} aria-checked={ttaEnabled} disabled={disabled} onClick={() => onToggleTta(!ttaEnabled)} className={`relative mt-1 inline-flex h-6 w-10 shrink-0 rounded-full border transition-colors ${ttaEnabled ? "border-[var(--accent)] bg-[#0A7A74]" : "border-[var(--line)] bg-[var(--panel-card)]"} disabled:opacity-50`}><span className={`mt-[2px] h-[18px] w-[18px] rounded-full bg-white transition-transform ${ttaEnabled ? "translate-x-[18px]" : "translate-x-[2px]"}`} /></button></div>
              {(visibleModels.length > 1 || !availableModels.includes(selectedModel)) && <div className="space-y-2.5 border-t border-[var(--line)] pt-4"><div className="text-[11px] font-semibold uppercase tracking-wider text-[var(--muted)]">{tr("Mô hình đang chọn", "Active Model")}</div><div className="flex flex-wrap gap-2">{visibleModels.map(([id,label,desc]) => <button key={id} type="button" disabled={disabled} onClick={() => onSelectModel(id)} title={desc} aria-pressed={selectedModel === id} className={`min-h-10 rounded-xl border px-3 py-2 text-xs font-medium transition-colors ${selectedModel === id ? "border-[var(--accent)] bg-[#0A7A74] text-white" : "border-[var(--line)] bg-[var(--panel-card)] text-[var(--muted)] hover:text-[var(--ink)]"} disabled:cursor-not-allowed disabled:opacity-50`}>{label}</button>)}</div></div>}
            </div>}
          </div>
          <div role="status" aria-live="polite" aria-label={status} className={`inline-flex min-h-10 shrink-0 items-center gap-2 rounded-xl border px-2.5 text-xs font-medium ${connected === true ? "border-emerald-500/25 bg-emerald-950/20 text-emerald-300" : connected === false ? "border-rose-500/25 bg-rose-950/20 text-rose-300" : "border-[var(--line)] text-[var(--muted)]"}`} title={connected === true ? tr("Đã kết nối máy chủ suy luận", "Connected to live inference server") : connected === false ? tr("Máy chủ suy luận chưa sẵn sàng", "Inference server unavailable") : tr("Đang kiểm tra máy chủ", "Checking server status")}><span className={`h-1.5 w-1.5 rounded-full ${connected === true ? "bg-emerald-400" : connected === false ? "bg-rose-400" : "bg-slate-400"}`} /><span className="hidden sm:inline">{status}</span></div>
        </div>
      </div>
    </header>
  );
}
