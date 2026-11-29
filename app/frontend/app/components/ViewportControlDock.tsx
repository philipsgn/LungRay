"use client";

import React, { useState } from "react";
import {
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
  const busy = loading || isExplaining;
  const [mobileSection, setMobileSection] = useState<"controls" | "pathologies">("controls");

  return (
    <aside
      className="flex flex-col gap-3 select-none font-sans"
      aria-label="Viewport Inspector and Controls"
    >
      {/* Mobile-only 2-Tab Switcher keeping X-ray visible above */}
      <div className="lg:hidden grid grid-cols-2 rounded-xl border border-[#1C2937] bg-[#0B121C] p-1 gap-1 shadow-md">
        <button
          type="button"
          onClick={() => setMobileSection("controls")}
          className={`py-2 rounded-lg text-xs font-semibold transition-all ${
            mobileSection === "controls"
              ? "bg-[#0A7A74] text-white shadow-sm"
              : "text-[#8C9DB0] hover:text-[#E6EDF4]"
          }`}
        >
          Display &amp; W/L
        </button>
        <button
          type="button"
          onClick={() => setMobileSection("pathologies")}
          className={`py-2 rounded-lg text-xs font-semibold transition-all inline-flex items-center justify-center gap-1.5 ${
            mobileSection === "pathologies"
              ? "bg-[#0A7A74] text-white shadow-sm"
              : "text-[#8C9DB0] hover:text-[#E6EDF4]"
          }`}
        >
          <span>Pathologies (16)</span>
          {!loading && prediction && (
            <span className="px-1.5 py-0.2 rounded bg-[#070B12]/80 text-[10px] font-mono text-[#3FD0C4] border border-[#3FD0C4]/40">
              {findingsCount}
            </span>
          )}
        </button>
      </div>

      {/* Card 1: Imaging & Overlay Controls */}
      <div
        className={`${
          mobileSection === "controls" ? "block" : "hidden"
        } lg:block rounded-2xl border border-[#1C2937] bg-[#0B121C]/95 p-3.5 shadow-lg space-y-3`}
      >
        <div className="flex flex-wrap items-center justify-between gap-2 pb-2 border-b border-[#1C2937]/80">
          <div className="flex items-center gap-2">
            <SlidersHorizontal className="w-3.5 h-3.5 text-[#3FD0C4]" />
            <h3 className="text-[11px] font-bold uppercase tracking-wider text-[#E6EDF4]">
              Display &amp; Windowing
            </h3>
          </div>
          <div className="flex items-center gap-1">
            <button
              type="button"
              disabled={!hasFile}
              onClick={() => onSplitViewChange(!splitView)}
              className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-md border text-[10px] font-semibold transition-all ${
                splitView
                  ? "bg-[#0A7A74] text-white border-[#3FD0C4]/70"
                  : "bg-[#111C2B] border-[#1C2937] text-[#8C9DB0] hover:text-[#E6EDF4]"
              } disabled:opacity-40`}
              title="Side-by-Side Comparison"
            >
              <Columns className="w-3 h-3" />
              Split
            </button>
            <button
              type="button"
              disabled={!hasFile}
              onClick={onCtrToggle}
              className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-md border text-[10px] font-semibold transition-all ${
                ctrActive
                  ? "bg-amber-600 text-white border-amber-400"
                  : "bg-[#111C2B] border-[#1C2937] text-[#8C9DB0] hover:text-[#E6EDF4]"
              } disabled:opacity-40`}
              title="Measure Cardiothoracic Ratio (CTR)"
            >
              <Ruler className="w-3 h-3" />
              CTR
            </button>
            <button
              type="button"
              disabled={!hasFile}
              onClick={() => onInvertedChange(!inverted)}
              className={`px-2 py-0.5 rounded-md border text-[10px] font-semibold transition-all ${
                inverted
                  ? "bg-slate-600 text-white border-slate-400"
                  : "bg-[#111C2B] border-[#1C2937] text-[#8C9DB0] hover:text-[#E6EDF4]"
              } disabled:opacity-40`}
              title="Invert Grayscale"
            >
              Inv
            </button>
            <button
              type="button"
              disabled={!hasFile}
              onClick={() => onZoomChange(zoom === 1 ? 1.5 : zoom === 1.5 ? 2.0 : 1)}
              className={`px-2 py-0.5 rounded-md border text-[10px] font-mono font-semibold transition-all ${
                zoom > 1
                  ? "bg-[#0A7A74] text-white border-[#3FD0C4]/70"
                  : "bg-[#111C2B] border-[#1C2937] text-[#8C9DB0] hover:text-[#E6EDF4]"
              } disabled:opacity-40`}
              title="Cycle Zoom"
            >
              {zoom.toFixed(1)}×
            </button>
            <button
              type="button"
              disabled={!hasFile}
              onClick={onResetViewport}
              className="p-1 rounded-md border border-[#1C2937] bg-[#111C2B] text-[#8C9DB0] hover:text-white transition-all disabled:opacity-40"
              title="Reset Viewport & Calipers"
            >
              <RotateCcw className="w-3 h-3" />
            </button>
          </div>
        </div>

        {/* Layer Mode + Anatomical Grounding */}
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
          <div className="space-y-1">
            <span className="text-[10px] font-mono uppercase tracking-wider text-[#8C9DB0]">
              Overlay Layer
            </span>
            <div className="grid grid-cols-4 rounded-lg border border-[#1C2937] bg-[#070B12] p-0.5">
              {(["both", "heatmap", "contour", "raw"] as const).map((m) => (
                <button
                  key={m}
                  type="button"
                  disabled={!hasFile}
                  onClick={() => {
                    onViewModeChange(m);
                    onSplitViewChange(false);
                  }}
                  className={`py-1 rounded-md text-[10px] font-semibold transition-all ${
                    !splitView && viewMode === m
                      ? "bg-[#0A7A74] text-white shadow-sm"
                      : "text-[#8C9DB0] hover:text-[#E6EDF4]"
                  } disabled:opacity-40`}
                >
                  {m === "both" ? "Dual" : m === "heatmap" ? "CAM" : m === "contour" ? "Edge" : "Raw"}
                </button>
              ))}
            </div>
          </div>

          <div className="space-y-1">
            <span className="text-[10px] font-mono uppercase tracking-wider text-[#8C9DB0]">
              Anatomical Scope
            </span>
            <div className="grid grid-cols-2 rounded-lg border border-[#1C2937] bg-[#070B12] p-0.5">
              <button
                type="button"
                disabled={!hasFile || busy}
                onClick={() => onToggleGrounding(true)}
                className={`inline-flex items-center justify-center gap-1 py-1 rounded-md text-[10px] font-semibold transition-all ${
                  clinicalGrounding
                    ? "bg-[#0A7A74] text-white shadow-sm"
                    : "text-[#8C9DB0] hover:text-[#E6EDF4]"
                } disabled:opacity-40`}
                title="Restrict CAM to lung field (filters R/L markers & machine borders)"
              >
                <ShieldCheck className="w-3 h-3" />
                <span>Masked</span>
              </button>
              <button
                type="button"
                disabled={!hasFile || busy}
                onClick={() => onToggleGrounding(false)}
                className={`inline-flex items-center justify-center gap-1 py-1 rounded-md text-[10px] font-semibold transition-all ${
                  !clinicalGrounding
                    ? "bg-[#0A7A74] text-white shadow-sm"
                    : "text-[#8C9DB0] hover:text-[#E6EDF4]"
                } disabled:opacity-40`}
                title="Show raw unmasked Grad-CAM"
              >
                <ShieldAlert className="w-3 h-3" />
                <span>Full Frame</span>
              </button>
            </div>
          </div>
        </div>

        {/* Alpha Blend Slider */}
        <div className="space-y-1">
          <div className="flex items-center justify-between text-[11px]">
            <label htmlFor="alpha-dock" className="font-semibold text-[#8C9DB0] uppercase tracking-wider text-[10px] font-mono">
              Heatmap Opacity
            </label>
            <span className="font-mono font-bold text-[#3FD0C4] tabular-nums">{alpha}%</span>
          </div>
          <input
            id="alpha-dock"
            type="range"
            min={0}
            max={100}
            disabled={!hasFile}
            value={alpha}
            onChange={(e) => onAlphaChange(Number(e.target.value))}
            className="w-full h-2 lg:h-1.5 bg-[#111C2B] rounded appearance-none cursor-pointer accent-[#3FD0C4] disabled:opacity-40"
          />
        </div>

        {/* Window / Level Presets + Brightness/Contrast */}
        <div className="pt-2 border-t border-[#1C2937]/70 space-y-2">
          <div className="flex items-center justify-between gap-2">
            <span className="text-[10px] font-mono uppercase tracking-wider text-[#8C9DB0]">
              Window / Level
            </span>
            <div className="flex items-center gap-1">
              {(Object.keys(WL_PRESETS) as WindowPreset[]).map((key) => (
                <button
                  key={key}
                  type="button"
                  disabled={!hasFile}
                  onClick={() => onWlPresetChange(key)}
                  className={`px-2 py-0.5 rounded text-[10px] font-semibold transition-colors ${
                    wlPreset === key
                      ? "bg-[#3FD0C4] text-[#05080E]"
                      : "bg-[#111C2B] text-[#8C9DB0] hover:text-[#E6EDF4]"
                  } disabled:opacity-40`}
                >
                  {WL_PRESETS[key].label}
                </button>
              ))}
            </div>
          </div>

          <div className="grid grid-cols-2 gap-3">
            <label className="space-y-1 text-[10px] text-[#8C9DB0]">
              <div className="flex justify-between font-mono">
                <span>Brightness</span>
                <span className="text-[#E6EDF4]">{brightness}%</span>
              </div>
              <input
                type="range"
                min={50}
                max={170}
                disabled={!hasFile}
                value={brightness}
                onChange={(e) => onBrightnessChange(Number(e.target.value))}
                className="w-full h-2 lg:h-1 bg-[#111C2B] rounded appearance-none cursor-pointer accent-[#3FD0C4] disabled:opacity-40"
              />
            </label>
            <label className="space-y-1 text-[10px] text-[#8C9DB0]">
              <div className="flex justify-between font-mono">
                <span>Contrast</span>
                <span className="text-[#E6EDF4]">{contrast}%</span>
              </div>
              <input
                type="range"
                min={60}
                max={220}
                disabled={!hasFile}
                value={contrast}
                onChange={(e) => onContrastChange(Number(e.target.value))}
                className="w-full h-2 lg:h-1 bg-[#111C2B] rounded appearance-none cursor-pointer accent-[#3FD0C4] disabled:opacity-40"
              />
            </label>
          </div>
        </div>
      </div>

      {/* Card 2: Quick Pathology Selector (16 Conditions) */}
      <div
        className={`${
          mobileSection === "pathologies" ? "block" : "hidden"
        } lg:block rounded-2xl border border-[#1C2937] bg-[#0B121C]/95 p-3.5 shadow-lg space-y-2.5`}
      >
        <div className="flex items-center justify-between pb-2 border-b border-[#1C2937]/80">
          <div>
            <h3 className="text-[11px] font-bold uppercase tracking-wider text-[#E6EDF4]">
              Target Pathology
            </h3>
            <p className="text-[10px] text-[#8C9DB0]">
              Select to inspect Grad-CAM++ localization
            </p>
          </div>
          <span className="text-[10px] font-mono text-[#3FD0C4]">16 Classes</span>
        </div>

        <div className="flex flex-wrap gap-1.5">
          <button
            type="button"
            onClick={() => onSelectPathology("head_b", 0, "Tuberculosis")}
            disabled={!prediction || isExplaining}
            className={`px-2 py-1 rounded-lg border text-[11px] font-medium transition-all flex items-center gap-1 ${
              selectedHead === "head_b"
                ? "bg-[#0A7A74] text-white border-[#3FD0C4] shadow-sm shadow-[#3FD0C4]/20"
                : prediction?.head_b_tb_screening?.is_positive
                ? "bg-amber-950/60 text-amber-300 border-amber-700"
                : "bg-[#111C2B] text-[#8C9DB0] border-[#1C2937] hover:text-[#E6EDF4]"
            } disabled:opacity-40`}
          >
            <span>TB</span>
            {prediction && (
              <span className="font-mono text-[10px] opacity-80">
                {((prediction.head_b_tb_screening?.tb_probability ?? 0) * 100).toFixed(0)}%
              </span>
            )}
          </button>

          <button
            type="button"
            onClick={() => onSelectPathology("head_c", 0, "COVID-19")}
            disabled={!prediction || isExplaining}
            className={`px-2 py-1 rounded-lg border text-[11px] font-medium transition-all flex items-center gap-1 ${
              selectedHead === "head_c"
                ? "bg-[#0A7A74] text-white border-[#3FD0C4] shadow-sm shadow-[#3FD0C4]/20"
                : prediction?.head_c_covidx?.is_positive
                ? "bg-rose-950/60 text-rose-300 border-rose-700"
                : "bg-[#111C2B] text-[#8C9DB0] border-[#1C2937] hover:text-[#E6EDF4]"
            } disabled:opacity-40`}
          >
            <span>COVID-19</span>
            {prediction && (
              <span className="font-mono text-[10px] opacity-80">
                {((prediction.head_c_covidx?.covid_probability ?? 0) * 100).toFixed(0)}%
              </span>
            )}
          </button>

          {NIH_14_DISEASES.map((d, idx) => {
            const isSelected = selectedHead === "head_a" && selectedClass === idx;
            const prob = prediction?.head_a_prediction?.[d.id] ?? 0;
            const isPos = Boolean(
              prediction && prob >= resolveDiseaseThreshold(prediction, d.id, NIH_THRESHOLDS)
            );

            return (
              <button
                key={d.id}
                type="button"
                onClick={() => onSelectPathology("head_a", idx, d.id)}
                disabled={!prediction || isExplaining}
                className={`px-2 py-1 rounded-lg border text-[11px] font-medium transition-all flex items-center gap-1 ${
                  isSelected
                    ? "bg-[#0A7A74] text-white border-[#3FD0C4] shadow-sm shadow-[#3FD0C4]/20"
                    : isPos
                    ? "bg-[#111C2B] text-[#3FD0C4] border-[#3FD0C4]/60"
                    : "bg-[#111C2B] text-[#8C9DB0] border-[#1C2937] hover:text-[#E6EDF4]"
                } disabled:opacity-40`}
              >
                <span>{d.name}</span>
                {prediction && (
                  <span className="font-mono text-[10px] opacity-75">
                    {(prob * 100).toFixed(0)}%
                  </span>
                )}
              </button>
            );
          })}
        </div>

        {/* Compact Telemetry & Guidance Footer */}
        {((!loading && prediction) || maskWarning || noActivation || isExplaining) && (
          <div className="pt-2 border-t border-[#1C2937]/70 space-y-2">
            {!loading && prediction && (
              <div className="grid grid-cols-2 gap-2 text-[11px] font-mono">
                <div className="px-2.5 py-1.5 rounded-lg bg-[#070B12] border border-[#1C2937] flex items-center justify-between">
                  <span className="text-[#8C9DB0] text-[10px]">LATENCY</span>
                  <span className="text-[#E6EDF4] font-bold">
                    {prediction.inference_time_ms.toFixed(0)} ms
                  </span>
                </div>
                <div className="px-2.5 py-1.5 rounded-lg bg-[#070B12] border border-[#1C2937] flex items-center justify-between">
                  <span className="text-[#8C9DB0] text-[10px]">
                    {isExplaining ? "CAM++" : "DETECTED"}
                  </span>
                  <span className="text-[#3FD0C4] font-bold flex items-center gap-1">
                    {isExplaining ? (
                      <>
                        <Sparkles className="w-3 h-3 animate-spin" />
                        <span>Localizing...</span>
                      </>
                    ) : (
                      <span>{findingsCount} Findings</span>
                    )}
                  </span>
                </div>
              </div>
            )}
            {noActivation && (
              <div role="status" className="rounded-lg border border-amber-800/70 bg-amber-950/35 px-2.5 py-1.5 text-[11px] text-amber-200 leading-snug">
                No focal activation for {selectedDiseaseName}. Try switching Anatomical Scope to Full Frame.
              </div>
            )}
            {maskWarning && (
              <div role="status" className="rounded-lg border border-amber-800/70 bg-amber-950/35 px-2.5 py-1.5 text-[11px] text-amber-200 leading-snug">
                {maskWarning}
                {inLungRatio !== null && inLungRatio !== undefined
                  ? ` Estimated ratio: ${(inLungRatio * 100).toFixed(1)}%.`
                  : ""}
              </div>
            )}
          </div>
        )}
      </div>
    </aside>
  );
}
