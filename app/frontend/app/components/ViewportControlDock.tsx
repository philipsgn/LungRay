"use client";

import React, { useState } from "react";
import {
  ChevronDown,
  ChevronUp,
  Columns,
  RotateCcw,
  Ruler,
  ShieldAlert,
  ShieldCheck,
  SlidersHorizontal,
  Sparkles,
} from "lucide-react";
import { NIH_14_DISEASES, NIH_THRESHOLDS } from "./DiagnosisDashboard";
import { resolveDiseaseThreshold } from "../lib/pacsUtils";
import { PredictionResponse } from "../types";
import { useLocale } from "../lib/locale";

export type ViewMode = "both" | "heatmap" | "contour" | "raw";
export type WindowPreset = "default" | "lung" | "mediastinal" | "bone";

export const WL_PRESETS: Record<
  WindowPreset,
  { label: string; brightness: number; contrast: number }
> = {
  default: { label: "Default", brightness: 100, contrast: 100 },
  lung: { label: "Lung", brightness: 108, contrast: 138 },
  mediastinal: { label: "Mediastinal", brightness: 92, contrast: 165 },
  bone: { label: "Bone", brightness: 96, contrast: 122 },
};

interface ViewportControlDockProps {
  hasFile: boolean;
  prediction: PredictionResponse | null;
  loading: boolean;
  isExplaining: boolean;
  findingsCount: number;
  selectedHead: string;
  selectedClass: number;
  selectedDiseaseName: string;
  onSelectPathology: (head: string, classIdx: number, diseaseName: string) => void;
  alpha: number;
  onAlphaChange: (val: number) => void;
  clinicalGrounding: boolean;
  onToggleGrounding: (grounded: boolean) => void;
  viewMode: ViewMode;
  onViewModeChange: (mode: ViewMode) => void;
  splitView: boolean;
  onSplitViewChange: (split: boolean) => void;
  wlPreset: WindowPreset;
  onWlPresetChange: (preset: WindowPreset) => void;
  brightness: number;
  onBrightnessChange: (val: number) => void;
  contrast: number;
  onContrastChange: (val: number) => void;
  inverted: boolean;
  onInvertedChange: (inv: boolean) => void;
  zoom: number;
  onZoomChange: (zoom: number) => void;
  ctrActive: boolean;
  onCtrToggle: () => void;
  onResetViewport: () => void;
  maskWarning?: string;
  inLungRatio?: number | null;
  noActivation?: boolean;
}

export default function ViewportControlDock({
  hasFile,
  prediction,
  loading,
  isExplaining,
  findingsCount,
  selectedHead,
  selectedClass,
  selectedDiseaseName,
  onSelectPathology,
  alpha,
  onAlphaChange,
  clinicalGrounding,
  onToggleGrounding,
  viewMode,
  onViewModeChange,
  splitView,
  onSplitViewChange,
  wlPreset,
  onWlPresetChange,
  brightness,
  onBrightnessChange,
  contrast,
  onContrastChange,
  inverted,
  onInvertedChange,
  zoom,
  onZoomChange,
  ctrActive,
  onCtrToggle,
  onResetViewport,
  maskWarning,
  inLungRatio,
  noActivation,
}: ViewportControlDockProps) {
  const { tr } = useLocale();
  const busy = loading || isExplaining;
  const unsafe = Boolean(prediction && (prediction.safety?.is_safe !== true
    || prediction.safety?.decision !== "ACCEPT" || prediction.inference_source === "unavailable"));
  const classCount = NIH_14_DISEASES.length + 1;
  const visible = !unsafe && !loading ? prediction : null;
  const tb = visible?.head_b_tb_screening?.tb_probability;
  const tbThreshold = visible?.head_b_tb_screening?.threshold;
  const validScore = (score?: number | null): score is number => typeof score === "number" && score >= 0 && score <= 1;
  const tbFitted = visible?.head_b_tb_screening?.fitted !== false && validScore(tb) && validScore(tbThreshold);
  const activePreset = brightness === WL_PRESETS[wlPreset]?.brightness && contrast === WL_PRESETS[wlPreset]?.contrast ? wlPreset : null;
  const [mobileSection, setMobileSection] = useState<"controls" | "pathologies">("controls");
  const [showAllPathologies, setShowAllPathologies] = useState(false);

  const rankedHeadA = visible
    ? NIH_14_DISEASES.map((d, idx) => {
        const prob = visible.head_a_prediction?.[d.id];
        const valid = validScore(prob);
        const isPos = Boolean(
          valid && Number.isFinite(visible.head_a_thresholds?.[d.id]) && prob >= resolveDiseaseThreshold(visible, d.id, NIH_THRESHOLDS)
        );
        return { d, idx, prob: valid ? prob : -1, valid, isPos };
      })
        .filter((item) => item.valid)
        .sort((a, b) => b.prob - a.prob)
    : [];
  const topThreeIds = new Set(rankedHeadA.slice(0, 3).map((item) => item.d.id));
  const showTbButton = !visible || showAllPathologies || !tbFitted || (Boolean(visible.head_b_tb_screening?.is_positive) || selectedHead === "head_b");
  const visibleHeadA = NIH_14_DISEASES.map((d, idx) => {
    const isSelected = selectedHead === "head_a" && selectedClass === idx;
    const prob = visible?.head_a_prediction?.[d.id];
    const isPos = Boolean(
      validScore(prob) && Number.isFinite(visible?.head_a_thresholds?.[d.id]) && prob >= resolveDiseaseThreshold(visible, d.id, NIH_THRESHOLDS)
    );
    const keep = !visible || showAllPathologies || isPos || isSelected || topThreeIds.has(d.id);
    return { d, idx, prob, isSelected, isPos, keep };
  });
  const displayedCount = (showTbButton ? 1 : 0) + visibleHeadA.filter((item) => item.keep).length;
  const hiddenCount = visible ? classCount - displayedCount : 0;

  return (
    <aside
      className="flex flex-col gap-4 select-none font-sans"
      aria-label={tr("Công cụ đọc và kiểm tra ảnh", "Viewport Inspector and Controls")}
    >
      {/* Mobile-only 2-Tab Switcher keeping X-ray visible above */}
      <div className="lg:hidden grid grid-cols-2 rounded-xl border border-[var(--line)] bg-[#0B121C] p-1 gap-1 shadow-md">
        <button
          type="button"
          onClick={() => setMobileSection("controls")}
          className={`min-h-11 py-2 rounded-lg text-xs font-semibold transition-all ${
            mobileSection === "controls"
              ? "bg-[#0A7A74] text-white shadow-sm"
              : "text-[var(--muted)] hover:text-[var(--ink)]"
          }`}
        >
          {tr("Hiển thị & bộ lọc", "Display & filters")}
        </button>
        <button
          type="button"
          onClick={() => setMobileSection("pathologies")}
          className={`min-h-11 py-2 rounded-lg text-xs font-semibold transition-all inline-flex items-center justify-center gap-1.5 ${
            mobileSection === "pathologies"
              ? "bg-[#0A7A74] text-white shadow-sm"
              : "text-[var(--muted)] hover:text-[var(--ink)]"
          }`}
        >
          <span>{tr(`Bệnh lý (${classCount})`, `Pathologies (${classCount})`)}</span>
          {visible && (
            <span className="px-1.5 py-0.2 rounded bg-[var(--bg)]/80 text-[10px] font-mono text-[var(--accent)] border border-[var(--accent)]/40">
              {findingsCount}
            </span>
          )}
        </button>
      </div>

      {/* Card 1: Imaging & Overlay Controls */}
      <div
        className={`${
          mobileSection === "controls" ? "block" : "hidden"
        } lg:block rounded-2xl border border-[var(--line)] bg-[var(--panel)] p-4 space-y-3`}
      >
        <div className="flex flex-wrap items-center justify-between gap-2 pb-2 border-b border-[var(--line)]/80">
          <div className="flex items-center gap-2">
            <SlidersHorizontal className="w-3.5 h-3.5 text-[var(--accent)]" />
            <h3 className="text-xs font-semibold uppercase tracking-[.1em] text-[var(--ink)]">
              {tr("Hiển thị ảnh", "Display & Windowing")}
            </h3>
          </div>
          <div className="flex items-center gap-1">
            <button
              type="button"
              disabled={!visible || busy || ctrActive || noActivation}
              onClick={() => onSplitViewChange(!splitView)}
              aria-pressed={splitView}
              className={`inline-flex items-center gap-1 min-h-8 px-2 py-1 rounded-lg border text-[10px] font-semibold transition-all ${
                splitView
                  ? "bg-[#0A7A74] text-white border-[var(--accent)]/70"
                  : "bg-[var(--panel-card)] border-[var(--line)] text-[var(--muted)] hover:text-[var(--ink)]"
              } disabled:opacity-40`}
              title={tr("So sánh hai khung", "Side-by-Side Comparison")}
            >
              <Columns className="w-3 h-3" />
              {tr("So sánh", "Split")}
            </button>
            <button
              type="button"
              disabled={!hasFile || unsafe || splitView}
              onClick={onCtrToggle}
              aria-pressed={ctrActive}
              className={`inline-flex items-center gap-1 min-h-8 px-2 py-1 rounded-lg border text-[10px] font-semibold transition-all ${
                ctrActive
                  ? "bg-amber-600 text-white border-amber-400"
                  : "bg-[var(--panel-card)] border-[var(--line)] text-[var(--muted)] hover:text-[var(--ink)]"
              } disabled:opacity-40`}
              title={tr("Đo tỷ lệ tim / lồng ngực (CTR)", "Measure Cardiothoracic Ratio (CTR)")}
            >
              <Ruler className="w-3 h-3" />
              CTR
            </button>
            <button
              type="button"
              disabled={!hasFile}
              onClick={() => onInvertedChange(!inverted)}
              aria-pressed={inverted}
              className={`min-h-8 px-2 py-1 rounded-lg border text-[10px] font-semibold transition-all ${
                inverted
                  ? "bg-slate-600 text-white border-slate-400"
                  : "bg-[var(--panel-card)] border-[var(--line)] text-[var(--muted)] hover:text-[var(--ink)]"
              } disabled:opacity-40`}
              title={tr("Đảo mức xám", "Invert Grayscale")}
            >
              {tr("Đảo", "Inv")}
            </button>
            <button
              type="button"
              disabled={!hasFile}
              onClick={() => onZoomChange(zoom === 1 ? 1.5 : zoom === 1.5 ? 2.0 : 1)}
              className={`min-h-8 px-2 py-1 rounded-lg border text-[10px] font-mono font-semibold transition-all ${
                zoom > 1
                  ? "bg-[#0A7A74] text-white border-[var(--accent)]/70"
                  : "bg-[var(--panel-card)] border-[var(--line)] text-[var(--muted)] hover:text-[var(--ink)]"
              } disabled:opacity-40`}
              title={tr("Đổi mức thu phóng", "Cycle Zoom")}
            >
              {zoom.toFixed(1)}×
            </button>
            <button
              type="button"
              disabled={!hasFile}
              onClick={onResetViewport}
              aria-label={tr("Đặt lại ảnh và thước đo", "Reset Viewport & Calipers")}
              className="min-h-8 min-w-8 p-1 rounded-lg border border-[var(--line)] bg-[var(--panel-card)] text-[var(--muted)] hover:text-white transition-all disabled:opacity-40"
              title={tr("Đặt lại ảnh và thước đo", "Reset Viewport & Calipers")}
            >
              <RotateCcw className="w-3 h-3" />
            </button>
          </div>
        </div>

        {/* Layer Mode + Anatomical Grounding */}
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
          <div className="space-y-1">
            <span className="text-[10px] font-mono uppercase tracking-wider text-[var(--muted)]">
              {tr("Lớp giải thích", "Overlay Layer")}
            </span>
            <div className="grid grid-cols-4 rounded-lg border border-[var(--line)] bg-[var(--bg)] p-0.5">
              {(["both", "heatmap", "contour", "raw"] as const).map((m) => (
                <button
                  key={m}
                  type="button"
                  aria-pressed={!splitView && viewMode === m}
                  disabled={!hasFile || (m !== "raw" && (!visible || busy || noActivation))}
                  onClick={() => {
                    onViewModeChange(m);
                    onSplitViewChange(false);
                  }}
                  className={`min-h-9 py-1 rounded-lg text-[11px] font-semibold whitespace-nowrap transition-all ${
                    !splitView && viewMode === m
                      ? "bg-[#0A7A74] text-white shadow-sm"
                      : "text-[var(--muted)] hover:text-[var(--ink)]"
                  } disabled:opacity-40`}
                >
                  {m === "both" ? tr("Kết hợp", "Dual") : m === "heatmap" ? "CAM" : m === "contour" ? tr("Viền", "Edge") : tr("Gốc", "Raw")}
                </button>
              ))}
            </div>
          </div>

          <div className="space-y-1">
            <span className="text-[10px] font-mono uppercase tracking-wider text-[var(--muted)]">
              {tr("Phạm vi giải phẫu", "Anatomical Scope")}
            </span>
            <div className="grid grid-cols-2 rounded-lg border border-[var(--line)] bg-[var(--bg)] p-0.5">
              <button
                type="button"
                disabled={!hasFile || busy || unsafe}
                onClick={() => onToggleGrounding(true)}
                aria-pressed={clinicalGrounding}
                className={`inline-flex items-center justify-center gap-1 min-h-9 py-1 rounded-lg text-[11px] font-semibold transition-all ${
                  clinicalGrounding
                    ? "bg-[#0A7A74] text-white shadow-sm"
                    : "text-[var(--muted)] hover:text-[var(--ink)]"
                } disabled:opacity-40`}
                title={tr("Giới hạn CAM trong vùng phổi", "Restrict CAM to lung field (filters R/L markers & machine borders)")}
              >
                <ShieldCheck className="w-3 h-3" />
                <span>{tr("Trong phổi", "Masked")}</span>
              </button>
              <button
                type="button"
                disabled={!hasFile || busy || unsafe}
                onClick={() => onToggleGrounding(false)}
                aria-pressed={!clinicalGrounding}
                className={`inline-flex items-center justify-center gap-1 min-h-9 py-1 rounded-lg text-[11px] font-semibold transition-all ${
                  !clinicalGrounding
                    ? "bg-[#0A7A74] text-white shadow-sm"
                    : "text-[var(--muted)] hover:text-[var(--ink)]"
                } disabled:opacity-40`}
                title={tr("Xem bản đồ toàn ảnh", "Show unmasked heatmap")}
              >
                <ShieldAlert className="w-3 h-3" />
                <span>{tr("Toàn ảnh", "Full Frame")}</span>
              </button>
            </div>
          </div>
        </div>

        {/* Alpha Blend Slider */}
        <div className="space-y-1">
          <div className="flex items-center justify-between text-[11px]">
            <label htmlFor="alpha-dock" className="font-semibold text-[var(--muted)] uppercase tracking-wider text-[10px] font-mono">
              {tr("Độ đậm bản đồ nhiệt", "Heatmap Opacity")}
            </label>
            <span className="font-mono font-bold text-[var(--accent)] tabular-nums">{alpha}%</span>
          </div>
          <input
            id="alpha-dock"
            type="range"
            min={0}
            max={100}
            disabled={!visible || busy || noActivation || (!splitView && (viewMode === "raw" || viewMode === "contour"))}
            value={alpha}
            onChange={(e) => onAlphaChange(Number(e.target.value))}
            className="w-full h-2 lg:h-1.5 bg-[var(--panel-card)] rounded appearance-none cursor-pointer accent-[var(--accent)] disabled:opacity-40"
          />
        </div>

        {/* {tr("Bộ lọc hiển thị", "Display filters")} Presets + Brightness/Contrast */}
        <div className="pt-2 border-t border-[var(--line)]/70 space-y-2">
          <div className="flex items-center justify-between gap-2">
            <span className="text-[10px] font-mono uppercase tracking-wider text-[var(--muted)]">
              {tr("Bộ lọc hiển thị", "Display filters")}
            </span>
            <div className="flex items-center gap-1">
              {(Object.keys(WL_PRESETS) as WindowPreset[]).map((key) => (
                <button
                  key={key}
                  type="button"
                  disabled={!hasFile}
                  onClick={() => onWlPresetChange(key)}
                  aria-pressed={activePreset === key}
                  className={`min-h-8 px-2 py-1 rounded-lg text-[10px] font-semibold transition-colors ${
                    activePreset === key
                      ? "bg-[var(--accent)] text-[#05080E]"
                      : "bg-[var(--panel-card)] text-[var(--muted)] hover:text-[var(--ink)]"
                  } disabled:opacity-40`}
                >
                  {key === "default" ? tr("Mặc định", "Default") : key === "lung" ? tr("Phổi", "Lung") : key === "mediastinal" ? tr("Trung thất", "Mediastinal") : tr("Xương", "Bone")}
                </button>
              ))}
            </div>
          </div>

          <div className="grid grid-cols-2 gap-3">
            <label className="space-y-1 text-[10px] text-[var(--muted)]">
              <div className="flex justify-between font-mono">
                <span>{tr("Độ sáng", "Brightness")}</span>
                <span className="text-[var(--ink)]">{brightness}%</span>
              </div>
              <input
                type="range"
                aria-label={tr("Độ sáng", "Brightness")}
                min={50}
                max={170}
                disabled={!hasFile}
                value={brightness}
                onChange={(e) => onBrightnessChange(Number(e.target.value))}
                className="w-full h-2 lg:h-1 bg-[var(--panel-card)] rounded appearance-none cursor-pointer accent-[var(--accent)] disabled:opacity-40"
              />
            </label>
            <label className="space-y-1 text-[10px] text-[var(--muted)]">
              <div className="flex justify-between font-mono">
                <span>{tr("Tương phản", "Contrast")}</span>
                <span className="text-[var(--ink)]">{contrast}%</span>
              </div>
              <input
                type="range"
                aria-label={tr("Tương phản", "Contrast")}
                min={60}
                max={220}
                disabled={!hasFile}
                value={contrast}
                onChange={(e) => onContrastChange(Number(e.target.value))}
                className="w-full h-2 lg:h-1 bg-[var(--panel-card)] rounded appearance-none cursor-pointer accent-[var(--accent)] disabled:opacity-40"
              />
            </label>
          </div>
        </div>
      </div>

      {/* Card 2: Quick Pathology Selector (16 Conditions) */}
      <div
        className={`${
          mobileSection === "pathologies" ? "block" : "hidden"
        } lg:block rounded-2xl border border-[var(--line)] bg-[var(--panel)] p-4 space-y-2.5`}
      >
        <div className="flex items-center justify-between pb-2 border-b border-[var(--line)]/80">
          <div>
            <h3 className="text-xs font-semibold uppercase tracking-[.1em] text-[var(--ink)]">
              {tr("Bệnh lý cần giải thích", "Target Pathology")}
            </h3>
            {!visible && (
              <p className="text-[10px] text-[var(--muted)]">
                {tr("Chọn để xem định vị", "Select to inspect localization")}
              </p>
            )}
          </div>
          <span className="text-[10px] font-mono text-[var(--accent)]">{tr(`${classCount} nhãn bệnh`, `${classCount} Classes`)}</span>
        </div>

        <div className="flex flex-wrap gap-2">
          {showTbButton && (
            <button
              type="button"
              onClick={() => onSelectPathology("head_b", 0, "Tuberculosis")}
              aria-pressed={selectedHead === "head_b"}
              disabled={!tbFitted || busy}
              className={`min-h-9 px-2.5 py-1.5 rounded-xl border text-[11px] font-medium transition-all flex items-center gap-1 ${
                selectedHead === "head_b"
                  ? "bg-[#0A7A74] text-white border-[var(--accent)] shadow-sm shadow-[var(--accent)]/20"
                  : tbFitted && visible?.head_b_tb_screening?.is_positive
                  ? "bg-amber-950/60 text-amber-300 border-amber-700"
                  : "bg-[var(--panel-card)] text-[var(--muted)] border-[var(--line)] hover:text-[var(--ink)]"
              } disabled:opacity-40`}
            >
              <span>TB</span>
              {tbFitted && validScore(tb) && (
                <span className="font-mono text-[10px] opacity-80">
                  {(tb * 100).toFixed(0)}%
                </span>
              )}
            </button>
          )}

          {visibleHeadA.filter((item) => item.keep).map(({ d, idx, prob, isSelected, isPos }) => (
              <button
                key={d.id}
                type="button"
                onClick={() => onSelectPathology("head_a", idx, d.id)}
                aria-pressed={isSelected}
                disabled={!validScore(prob) || busy}
                className={`min-h-9 px-2.5 py-1.5 rounded-xl border text-[11px] font-medium transition-all flex items-center gap-1 ${
                  isSelected
                    ? "bg-[#0A7A74] text-white border-[var(--accent)] shadow-sm shadow-[var(--accent)]/20"
                    : isPos
                    ? "bg-[var(--panel-card)] text-[var(--accent)] border-[var(--accent)]/60"
                    : "bg-[var(--panel-card)] text-[var(--muted)] border-[var(--line)] hover:text-[var(--ink)]"
                } disabled:opacity-40`}
              >
                <span>{d.name}</span>
                {validScore(prob) && (
                  <span className="font-mono text-[10px] opacity-75">
                    {(prob * 100).toFixed(0)}%
                  </span>
                )}
              </button>
            ))}

          {visible && (hiddenCount > 0 || showAllPathologies) && (
            <button
              type="button"
              data-testid="toggle-low-score-pathologies"
              aria-expanded={showAllPathologies}
              onClick={() => setShowAllPathologies((prev) => !prev)}
              className="min-h-9 px-2.5 py-1.5 rounded-xl border border-dashed border-[var(--line)] bg-[var(--bg)]/60 text-[11px] font-medium text-[var(--muted)] hover:text-[var(--ink)] hover:border-[var(--accent)]/50 transition-all inline-flex items-center gap-1 whitespace-nowrap"
            >
              {showAllPathologies ? (
                <>
                  <ChevronUp className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>{tr("Thu gọn", "Show fewer")}</span>
                </>
              ) : (
                <>
                  <ChevronDown className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>{tr(`+${hiddenCount} nhãn thấp hơn`, `+${hiddenCount} lower`)}</span>
                </>
              )}
            </button>
          )}
        </div>

        {/* Compact Telemetry & Guidance Footer */}
        {((!loading && prediction) || maskWarning || noActivation || isExplaining) && (
          <div className="pt-2 border-t border-[var(--line)]/70 space-y-2">
            {visible && (
              <div className="grid grid-cols-2 gap-2 text-[11px] font-mono">
                <div className="px-2.5 py-1.5 rounded-lg bg-[var(--bg)] border border-[var(--line)] flex items-center justify-between">
                  <span className="text-[var(--muted)] text-[10px]">{tr("THỜI GIAN", "LATENCY")}</span>
                  <span className="text-[var(--ink)] font-bold">
                    {Number.isFinite(visible.inference_time_ms) ? `${visible.inference_time_ms.toFixed(0)} ms` : "—"}
                  </span>
                </div>
                <div className="px-2.5 py-1.5 rounded-lg bg-[var(--bg)] border border-[var(--line)] flex items-center justify-between">
                  <span className="text-[var(--muted)] text-[10px]">
                    {isExplaining ? "CAM" : tr("PHÁT HIỆN", "DETECTED")}
                  </span>
                  <span className="text-[var(--accent)] font-bold flex items-center gap-1">
                    {isExplaining ? (
                      <>
                        <Sparkles className="w-3 h-3 animate-spin" />
                        <span>{tr("Đang định vị...", "Localizing...")}</span>
                      </>
                    ) : (
                      <span>{findingsCount} {tr("phát hiện", "Findings")}</span>
                    )}
                  </span>
                </div>
              </div>
            )}
            {visible && noActivation && (
              <div role="status" className="rounded-lg border border-amber-800/70 bg-amber-950/35 px-2.5 py-1.5 text-[11px] text-amber-200 leading-snug">
                {tr(`Không có kích hoạt khu trú cho ${selectedDiseaseName}.`, `No focal activation for ${selectedDiseaseName}.`)}
              </div>
            )}
            {visible && maskWarning && (
              <div role="status" className="rounded-lg border border-amber-800/70 bg-amber-950/35 px-2.5 py-1.5 text-[11px] text-amber-200 leading-snug">
                {maskWarning
                  .replace("No fitted spatial threshold. Contour withheld.", tr("Chưa có ngưỡng không gian hiệu chuẩn; tạm ẩn đường viền.", "No fitted spatial threshold. Contour withheld."))
                  .replace("Historical mask provenance unavailable; audit is unverified.", tr("Không rõ nguồn gốc mặt nạ cũ; kiểm định chưa được xác minh.", "Historical mask provenance unavailable; audit is unverified."))}
                {inLungRatio !== null && inLungRatio !== undefined
                  ? ` ${tr("Tỷ lệ ước tính", "Estimated ratio")}: ${(inLungRatio * 100).toFixed(1)}%.`
                  : ""}
              </div>
            )}
          </div>
        )}
      </div>
    </aside>
  );
}
