"use client";

import React, { useEffect, useRef, useState } from "react";
import Image from "next/image";
import { cardiothoracicRatio } from "../lib/pacsUtils";
import { useLocale } from "../lib/locale";
import { AlertTriangle, Columns, RotateCcw, Ruler, ShieldAlert, ShieldCheck } from "lucide-react";
import { ViewMode, WL_PRESETS } from "./ViewportControlDock";

interface HeatmapViewerProps {
  original: string | null;
  heatmap: string | null;
  heatmapHasAlpha?: boolean;
  contour?: string | null;
  contourHasAlpha?: boolean;
  alpha: number;
  diseaseName?: string;
  isGrounded?: boolean;
  inLungRatio?: number | null;
  isExplaining?: boolean;
  isRejected?: boolean;
  isUnavailable?: boolean;
  onCtrMeasured?: (ctr: number) => void;
  // Optional controlled props synchronized with ViewportControlDock
  viewMode?: ViewMode;
  onViewModeChange?: (mode: ViewMode) => void;
  splitView?: boolean;
  onSplitViewChange?: (split: boolean) => void;
  inverted?: boolean;
  zoom?: number;
  brightness?: number;
  contrast?: number;
  ctrActive?: boolean;
  onCtrToggle?: () => void;
  resetSignal?: number;
  onResetViewport?: () => void;
}

interface LineSegment {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

export default function HeatmapViewer({
  original,
  heatmap,
  heatmapHasAlpha = false,
  contour,
  contourHasAlpha = false,
  alpha,
  diseaseName,
  isGrounded = false,
  inLungRatio,
  isExplaining = false,
  isRejected = false,
  isUnavailable = false,
  onCtrMeasured,
  viewMode: controlledViewMode,
  onViewModeChange,
  splitView: controlledSplitView,
  onSplitViewChange,
  inverted: controlledInverted,
  zoom: controlledZoom,
  brightness: controlledBrightness,
  contrast: controlledContrast,
  ctrActive: controlledCtrActive,
  onCtrToggle,
  resetSignal = 0,
  onResetViewport,
}: HeatmapViewerProps) {
  const { tr } = useLocale();
  const [localViewMode, setLocalViewMode] = useState<ViewMode>("both");
  const [localSplitView, setLocalSplitView] = useState(false);
  const [localInverted, setLocalInverted] = useState(false);
  const [localZoom, setLocalZoom] = useState(1);
  const [localBrightness, setLocalBrightness] = useState(WL_PRESETS.default.brightness);
  const [localContrast, setLocalContrast] = useState(WL_PRESETS.default.contrast);
  const [localCtrActive, setLocalCtrActive] = useState(false);

  const viewMode = controlledViewMode ?? localViewMode;
  const setViewMode = onViewModeChange ?? setLocalViewMode;
  const splitView = controlledSplitView ?? localSplitView;
  const setSplitView = onSplitViewChange ?? setLocalSplitView;
  const inverted = controlledInverted ?? localInverted;
  const zoom = controlledZoom ?? localZoom;
  const brightness = controlledBrightness ?? localBrightness;
  const contrast = controlledContrast ?? localContrast;
  const ctrActive = controlledCtrActive ?? localCtrActive;
  const toggleCtr = onCtrToggle ?? (() => setLocalCtrActive((v) => !v));

  const [cardiacLine, setCardiacLine] = useState<LineSegment | null>(null);
  const [thoracicLine, setThoracicLine] = useState<LineSegment | null>(null);
  const [drawingLine, setDrawingLine] = useState<LineSegment | null>(null);
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const drag = useRef<{ id: number; x: number; y: number } | null>(null);
  const measuring = ctrActive && !splitView && !isRejected;
  const canPan = zoom > 1 && !measuring && !isRejected;
  const transform = `translate(${pan.x}%, ${pan.y}%) scale(${zoom})`;

  useEffect(() => {
    setCardiacLine(null);
    setThoracicLine(null);
    setDrawingLine(null);
    setPan({ x: 0, y: 0 });
    drag.current = null;
  }, [resetSignal, original, zoom, splitView, isRejected]);

  useEffect(() => {
    setDrawingLine(null);
    drag.current = null;
  }, [ctrActive]);

  const resetViewport = () => {
    setPan({ x: 0, y: 0 });
    setCardiacLine(null);
    setThoracicLine(null);
    setDrawingLine(null);
    if (onResetViewport) {
      onResetViewport();
    } else {
      setLocalInverted(false);
      setLocalZoom(1);
      setLocalBrightness(100);
      setLocalContrast(100);
      setLocalSplitView(false);
      setLocalCtrActive(false);
      setLocalViewMode("both");
    }
  };

  const getRelCoords = (e: React.PointerEvent) => {
    if (!containerRef.current) return { x: 0, y: 0 };
    const rect = containerRef.current.getBoundingClientRect();
    return {
      x: Math.max(0, Math.min(100, ((e.clientX - rect.left) / Math.max(1, rect.width)) * 100)),
      y: Math.max(0, Math.min(100, ((e.clientY - rect.top) / Math.max(1, rect.height)) * 100)),
    };
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if ((!measuring && !canPan) || !original || e.button !== 0 || drag.current) return;
    e.currentTarget.setPointerCapture?.(e.pointerId);
    const pt = getRelCoords(e);
    drag.current = { id: e.pointerId, ...pt };
    if (canPan) {
      setCardiacLine(null);
      setThoracicLine(null);
      return;
    }
    setDrawingLine({ x1: pt.x, y1: pt.y, x2: pt.x, y2: pt.y });
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (drag.current?.id !== e.pointerId) return;
    const pt = getRelCoords(e);
    if (canPan) {
      const limit = (zoom - 1) * 50;
      const clamp = (value: number) => Math.max(-limit, Math.min(limit, value));
      const dx = (pt.x - drag.current.x) * (splitView ? 2 : 1);
      const dy = pt.y - drag.current.y;
      drag.current = { id: e.pointerId, ...pt };
      setPan(prev => ({ x: clamp(prev.x + dx), y: clamp(prev.y + dy) }));
      return;
    }
    if (!measuring || !drawingLine) return;
    setDrawingLine({ ...drawingLine, x2: pt.x, y2: drawingLine.y1 });
  };

  const handlePointerUp = (e: React.PointerEvent<HTMLDivElement>) => {
    if (drag.current?.id !== e.pointerId) return;
    drag.current = null;
    if (e.currentTarget.hasPointerCapture?.(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId);
    }
    if (!measuring || !drawingLine) return;
    const line = { ...drawingLine, x2: getRelCoords(e).x };
    const len = Math.abs(line.x2 - line.x1);
    if (len < 2) {
      setDrawingLine(null);
      return;
    }
    if (!cardiacLine) {
      setCardiacLine(line);
    } else if (!thoracicLine) {
      setThoracicLine(line);
      const cLen = Math.abs(cardiacLine.x2 - cardiacLine.x1);
      if (len > 0 && onCtrMeasured) {
        onCtrMeasured(Number(cardiothoracicRatio(cLen, len).toFixed(3)));
      }
    } else {
      setCardiacLine(line);
      setThoracicLine(null);
    }
    setDrawingLine(null);
  };

  const ctrValue =
    cardiacLine && thoracicLine
      ? cardiothoracicRatio(cardiacLine.x2 - cardiacLine.x1, thoracicLine.x2 - thoracicLine.x1)
      : null;

  const imgFilter = `${inverted ? "invert(1) " : ""}brightness(${brightness}%) contrast(${contrast}%)`;

  return (
    <div className="flex flex-col gap-2.5 w-full min-w-0">
    <div
      ref={containerRef}
      role="region"
      aria-label={tr("Khung đọc ảnh X-quang", "Radiograph viewport")}
      data-testid="cxr-viewport"
      onPointerDown={handlePointerDown}
      onPointerMove={handlePointerMove}
      onPointerUp={handlePointerUp}
      onPointerCancel={e => {
        if (drag.current?.id === e.pointerId) {
          drag.current = null;
          setDrawingLine(null);
        }
      }}
      onDragStart={e => e.preventDefault()}
      className={`relative w-full h-[46vh] min-h-[290px] max-h-[420px] lg:h-[calc(100dvh-19.5rem)] lg:min-h-[460px] lg:max-h-[760px] bg-[#04070D] rounded-2xl overflow-hidden border shadow-2xl shadow-black/40 transition-colors duration-200 select-none ${
        measuring ? "cursor-crosshair touch-none" : canPan ? "cursor-grab active:cursor-grabbing touch-none" : "cursor-default"
      } ${isRejected ? "border-rose-600 ring-2 ring-rose-600/40" : "border-[var(--line)]"}`}
    >
      {original ? (
        splitView ? (
          <div className="absolute inset-0 grid grid-cols-2 divide-x divide-[var(--accent)]/50">
            <div className="relative w-full h-full overflow-hidden">
              <Image
                src={original}
                alt={tr("Ảnh X-quang gốc", "Original Radiograph")}
                fill
                className="object-contain"
                style={{ filter: imgFilter, transform }}
                priority
              />
              <span className="absolute top-3 left-3 px-2 py-0.5 rounded bg-[var(--bg)]/80 border border-[var(--line)] text-[10px] font-mono text-[#CBD5E1] z-20">
                {tr("ẢNH GỐC", "ORIGINAL")}
              </span>
            </div>
            <div className="relative w-full h-full overflow-hidden">
              <Image
                src={original}
                alt={tr("Ảnh X-quang có định vị", "Localized Radiograph")}
                fill
                className="object-contain"
                style={{ filter: imgFilter, transform }}
                priority
              />
              {heatmap && !isRejected && (
                <Image
                  src={heatmap}
                  alt={tr("Lớp giải thích", "Explanation overlay")}
                  fill
                  className="object-contain transition-opacity duration-150"
                  style={{ opacity: alpha / 100, mixBlendMode: heatmapHasAlpha ? "normal" : "screen", transform }}
                  priority
                />
              )}
              {contour && !isRejected && (
                <Image
                  src={contour}
                  alt={tr("Đường viền vùng kích hoạt", "Lesion Iso-Contour")}
                  fill
                  className="object-contain pointer-events-none"
                  style={{ mixBlendMode: contourHasAlpha ? "normal" : "screen", transform }}
                  priority
                />
              )}
              <span className="absolute top-3 right-3 px-2 py-0.5 rounded bg-[#0A7A74]/80 border border-[var(--accent)]/40 text-[10px] font-mono text-white z-20">
                {heatmap || contour ? tr("Định vị", "Localization") : tr("Chưa có định vị", "No overlay")}
              </span>
            </div>
          </div>
        ) : (
          <>
            <Image
              src={original}
              alt={tr("Ảnh X-quang", "Chest Radiograph")}
              fill
              className="object-contain"
              style={{ filter: imgFilter, transform }}
              priority
            />
            {heatmap && !isRejected && (viewMode === "both" || viewMode === "heatmap") && (
              <Image
                src={heatmap}
                alt={tr("Lớp kích hoạt", "Activation overlay")}
                fill
                className="object-contain transition-opacity duration-150"
                style={{ opacity: alpha / 100, mixBlendMode: heatmapHasAlpha ? "normal" : "screen", transform }}
                priority
              />
            )}
            {contour && !isRejected && (viewMode === "both" || viewMode === "contour") && (
              <Image
                src={contour}
                alt={tr("Đường viền vùng kích hoạt", "Lesion boundary contours")}
                fill
                className="object-contain transition-opacity duration-150 pointer-events-none"
                style={{ mixBlendMode: contourHasAlpha ? "normal" : "screen", transform }}
                priority
              />
            )}
          </>
        )
      ) : (
        <div className="absolute inset-0 flex flex-col items-center justify-center text-[var(--muted)] gap-2 font-sans">
          <svg className="w-12 h-12 stroke-current opacity-25" viewBox="0 0 24 24" fill="none" strokeWidth="1.5">
            <path strokeLinecap="round" strokeLinejoin="round" d="M3.75 3.75v4.5m0-4.5h4.5m-4.5 0L9 9M3.75 20.25v-4.5m0 4.5h4.5m-4.5 0L9 15M20.25 3.75h-4.5m4.5 0v4.5m0-4.5L15 9m5.25 11.25h-4.5m4.5 0v-4.5m0 4.5L15 15" />
          </svg>
          <span className="text-xs tracking-wider uppercase font-semibold text-[var(--muted)]">
            {tr("Chưa mở ảnh X-quang", "No Radiograph Loaded")}
          </span>
          <span className="text-[11px] text-[#566475]">
            {tr("Nạp ảnh hoặc chọn ca mẫu để bắt đầu", "Drop a CXR scan or choose a Sample Case above")}
          </span>
        </div>
      )}

      {/* CTR Interactive Measurement SVG Overlay */}
      {(cardiacLine || thoracicLine || drawingLine) && (
        <svg className="absolute inset-0 w-full h-full pointer-events-none z-25" viewBox="0 0 100 100" preserveAspectRatio="none">
          {cardiacLine && (
            <g>
              <line x1={cardiacLine.x1} y1={cardiacLine.y1} x2={cardiacLine.x2} y2={cardiacLine.y2} stroke="#F59E0B" strokeWidth="0.6" />
              <circle cx={cardiacLine.x1} cy={cardiacLine.y1} r="0.9" fill="#F59E0B" />
              <circle cx={cardiacLine.x2} cy={cardiacLine.y2} r="0.9" fill="#F59E0B" />
            </g>
          )}
          {thoracicLine && (
            <g>
              <line x1={thoracicLine.x1} y1={thoracicLine.y1} x2={thoracicLine.x2} y2={thoracicLine.y2} stroke="#3FD0C4" strokeWidth="0.6" />
              <circle cx={thoracicLine.x1} cy={thoracicLine.y1} r="0.9" fill="#3FD0C4" />
              <circle cx={thoracicLine.x2} cy={thoracicLine.y2} r="0.9" fill="#3FD0C4" />
            </g>
          )}
          {drawingLine && (
            <line x1={drawingLine.x1} y1={drawingLine.y1} x2={drawingLine.x2} y2={drawingLine.y2} stroke="#FFFFFF" strokeWidth="0.5" strokeDasharray="1,1" />
          )}
        </svg>
      )}

      {/* Top-Left Target Label & CTR Telemetry Badge */}
      {original && (
        <div className="absolute top-3 left-3 flex flex-col gap-1.5 z-20 pointer-events-none">
          {diseaseName && !isRejected && !splitView && (heatmap || contour || isExplaining) && viewMode !== "raw" && (
            <div className="inline-flex items-center gap-2 rounded-lg border border-[var(--line)] bg-[var(--bg)]/80 px-2.5 py-1 text-xs font-medium text-[var(--ink)] backdrop-blur-md">
              <span className={`h-2 w-2 rounded-full ${isExplaining ? "bg-amber-400 animate-pulse" : "bg-[var(--accent)]"}`} />
              <span>{tr("Đích", "Target")}: {diseaseName}</span>
            </div>
          )}
          {measuring && !ctrValue && (
            <div className="inline-flex items-center gap-1.5 rounded-lg border border-amber-500/40 bg-amber-950/80 px-2.5 py-1 text-[11px] font-medium text-amber-200 backdrop-blur-md">
              <Ruler className="w-3.5 h-3.5" />
              <span>{!cardiacLine ? tr("Bước 1: Kéo đo chiều ngang bóng tim", "Step 1: Drag widest cardiac width") : tr("Bước 2: Kéo đo chiều ngang lồng ngực", "Step 2: Drag inner thoracic width")}</span>
            </div>
          )}
          {ctrValue !== null && (
            <div role="status" className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--accent)]/40 bg-[var(--bg)]/90 px-2.5 py-1 text-[11px] font-mono font-medium text-[var(--accent)] backdrop-blur-md">
              <Ruler className="w-3.5 h-3.5" />
              <span>CTR: {ctrValue.toFixed(2)} · {tr("đo thủ công, tham khảo", "manual measurement, reference only")}</span>
            </div>
          )}
        </div>
      )}

      {/* Top-Right In-Lung Grounding Badge */}
      {original && !isRejected && !splitView && typeof inLungRatio === "number" && inLungRatio >= 0 && inLungRatio <= 1 && (
        <div className="absolute top-3 right-3 z-20 pointer-events-none">
          <div
            className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 text-[11px] font-mono font-semibold backdrop-blur-md ${
              isGrounded && inLungRatio >= 0.8
                ? "border-emerald-500/40 bg-emerald-950/75 text-emerald-300"
                : "border-amber-500/40 bg-amber-950/75 text-amber-300"
            }`}
          >
            {isGrounded && inLungRatio >= 0.8 ? (
              <ShieldCheck className="w-3.5 h-3.5 text-emerald-400" />
            ) : (
              <ShieldAlert className="w-3.5 h-3.5 text-amber-400" />
            )}
            <span>{tr("Năng lượng trong phổi", "In-Lung Energy")}: {(inLungRatio * 100).toFixed(1)}%</span>
          </div>
        </div>
      )}

      {/* Subtle 2030 outer-edge calibration ticks (never alter source pixels) */}
      {original && !isRejected && (
        <div aria-hidden="true" className="pointer-events-none absolute inset-y-10 left-1.5 z-10 flex flex-col justify-between opacity-30">
          {Array.from({ length: 13 }).map((_, i) => (
            <span key={i} className={`block h-px bg-[var(--accent)] ${i % 4 === 0 ? "w-2.5" : "w-1"}`} />
          ))}
        </div>
      )}

      {/* OOD Fail-Safe Lockout Overlay */}
      {isRejected && (
        <div className="absolute inset-0 bg-[var(--bg)]/92 backdrop-blur-md z-40 flex flex-col items-center justify-center p-6 text-center text-rose-300">
          <div className="w-12 h-12 rounded-full bg-rose-950/80 border border-rose-600/80 flex items-center justify-center mb-3 text-rose-400">
            <AlertTriangle className="w-6 h-6" />
          </div>
          <h3 className="text-base font-bold uppercase tracking-wider text-rose-200">
            {isUnavailable ? tr("Chưa thể phân tích", "Analysis unavailable") : tr("Ảnh bị từ chối bởi bảo vệ OOD", "Fail-Safe OOD Lockout Triggered")}
          </h3>
          <p className="text-xs text-rose-300/80 max-w-md mt-1.5 leading-relaxed">
            {isUnavailable
              ? tr("Không kết nối được máy chủ. Chưa có phân tích chẩn đoán nào được thực hiện. Vui lòng kết nối lại và thử lại.", "The inference server could not be reached. No diagnostic analysis was performed. Reconnect and retry.")
              : tr("Đầu vào không đáp ứng chính sách an toàn. Diễn giải tự động bị khóa; hãy kiểm tra ảnh gốc và lý do từ chối.", "Input rejected by the safety policy. Automated interpretation is blocked; verify the original image and review the reported rejection reasons.")}
          </p>
        </div>
      )}
    </div>

      {/* Dedicated Docked Bottom HUD Toolbar — ZERO overlap over radiograph pixels */}
      {original && !isRejected && (
        <div
          role="toolbar"
          aria-label={tr("Công cụ hiển thị phim", "Radiograph display controls")}
          className="flex flex-wrap items-center justify-center gap-1 rounded-2xl border border-[var(--line)] bg-[#0A101B]/90 px-2.5 py-1.5 backdrop-blur-md"
        >
          {(["both", "heatmap", "contour", "raw"] as const).map((m) => (
            <button
              key={m}
              type="button"
              disabled={(m === "heatmap" && !heatmap) || (m === "contour" && !contour) || (m === "both" && (!heatmap || !contour))}
              aria-pressed={!splitView && viewMode === m}
              onClick={() => {
                setViewMode(m);
                setSplitView(false);
              }}
              className={`min-h-8 px-3 py-1 rounded-xl text-[11px] font-semibold whitespace-nowrap transition-all ${
                !splitView && viewMode === m
                  ? "bg-[#0A7A74] text-white shadow-sm shadow-[#3FD0C4]/25"
                  : "text-[var(--muted)] hover:text-[var(--ink)] hover:bg-white/[0.04]"
              }`}
            >
              {m === "both" ? tr("Kết hợp", "Dual") : m === "heatmap" ? "CAM" : m === "contour" ? tr("Viền", "Edge") : tr("Gốc", "Raw")}
            </button>
          ))}
          <span className="h-3.5 w-px bg-[var(--line)] mx-0.5" />
          <button
            type="button"
            disabled={ctrActive || (!heatmap && !contour)}
            onClick={() => setSplitView(!splitView)}
            aria-pressed={splitView}
            className={`inline-flex items-center gap-1 min-h-8 px-3 py-1 rounded-xl text-[11px] font-semibold transition-all ${
              splitView ? "bg-[#0A7A74] text-white" : "text-[var(--muted)] hover:text-[var(--ink)] hover:bg-white/[0.04]"
            }`}
          >
            <Columns className="w-3 h-3" />
            {tr("So sánh", "Split")}
          </button>
          <button
            type="button"
            disabled={splitView}
            onClick={toggleCtr}
            aria-pressed={ctrActive}
            className={`inline-flex items-center gap-1 min-h-8 px-3 py-1 rounded-xl text-[11px] font-semibold transition-all ${
              ctrActive ? "bg-amber-600 text-white" : "text-[var(--muted)] hover:text-[var(--ink)] hover:bg-white/[0.04]"
            }`}
          >
            <Ruler className="w-3 h-3" />
            CTR
          </button>
          <button
            type="button"
            onClick={resetViewport}
            className="min-h-8 min-w-8 p-1.5 rounded-xl text-[var(--muted)] hover:text-white hover:bg-white/[0.04] transition-all"
            title={tr("Đặt lại khung ảnh", "Reset Viewport")}
            aria-label={tr("Đặt lại khung ảnh", "Reset Viewport")}
          >
            <RotateCcw className="w-3.5 h-3.5" />
          </button>
        </div>
      )}
    </div>
  );
}
