"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import {
  UploadCloud,
  AlertTriangle,
  FolderOpen,
  ChevronDown,
  Layers,
  Sparkles,
  FileCheck,
} from "lucide-react";
import { useLocale } from "../lib/locale";

interface DimensionWarning {
  width: number;
  height: number;
  ratio: number;
  isSmall: boolean;
  isRatioDeviant: boolean;
}

interface UploadDropzoneProps {
  onFileSelect: (file: File) => void;
  disabled?: boolean;
  hasFile?: boolean;
  activeFileName?: string;
  actionSlot?: React.ReactNode;
  compactInline?: boolean;
  caseVersion?: number;
}

export default function UploadDropzone({
  onFileSelect,
  disabled = false,
  hasFile = false,
  activeFileName,
  actionSlot,
  compactInline = false,
  caseVersion,
}: UploadDropzoneProps) {
  const { tr } = useLocale();
  const PRESETS = [
    {
      id: "01_normal_cxr.png",
      name: tr("Đối chứng bình thường", "Normal Control"),
      shortName: tr("Bình thường", "Normal Control"),
      desc: tr("Nhu mô phổi sáng, góc sườn hoành nhọn, bóng tim bình thường.", "Clear parenchyma, sharp costophrenic angles, normal cardiac silhouette."),
      badge: tr("Bình thường", "Normal"),
      dotColor: "bg-emerald-400",
      badgeColor: "text-emerald-400 bg-emerald-950/60 border-emerald-800",
    },
    {
      id: "02_effusion_cardiomegaly.png",
      name: tr("Tràn dịch và tim to", "Effusion & Cardiomegaly"),
      shortName: tr("Tràn dịch · Tim to", "Effusion & Heart"),
      desc: tr("Tràn dịch hai bên kèm bóng tim to.", "Bilateral fluid layering with enlarged cardiac silhouette."),
      badge: tr("Tràn dịch", "Effusion"),
      dotColor: "bg-sky-400",
      badgeColor: "text-sky-300 bg-sky-950/60 border-sky-800",
    },
    {
      id: "03_active_tuberculosis.png",
      name: tr("Lao phổi hoạt động", "Active Tuberculosis"),
      shortName: tr("Lao hoạt động", "Active TB"),
      desc: tr("Thâm nhiễm vùng trên hai phổi và hang ở đỉnh phổi.", "Bilateral upper-zone infiltrates and apical cavitation."),
      badge: tr("Lao hoạt động", "Active TB"),
      dotColor: "bg-amber-400",
      badgeColor: "text-amber-300 bg-amber-950/60 border-amber-800",
    },
    {
      id: "04_ood_anomaly_synthetic.png",
      name: tr("Nhiễu ngoài phân phối", "Out-of-Distribution Noise"),
      shortName: tr("Nhiễu OOD", "OOD Noise"),
      desc: tr("Ảnh nhiễu tổng hợp dùng để kiểm tra tính năng an toàn.", "Extreme Gaussian noise / corrupt projection for safety testing."),
      badge: tr("Nhiễu OOD", "OOD Noise"),
      dotColor: "bg-rose-400",
      badgeColor: "text-rose-300 bg-rose-950/60 border-rose-800",
    },
  ];
  const [sampleError, setSampleError] = useState<string | null>(null);
  const inspectionVersion = useRef(0);
  const sampleRequest = useRef<AbortController | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [showPresetsMenu, setShowPresetsMenu] = useState(false);
  const [loadingPreset, setLoadingPreset] = useState<string | null>(null);
  const [dimWarning, setDimWarning] = useState<DimensionWarning | null>(null);

  const presetsMenuRef = useRef<HTMLDivElement>(null);

  useEffect(() => () => { inspectionVersion.current += 1; sampleRequest.current?.abort(); }, []);

  // Abort any in-flight sample fetch when the active case changes (e.g. history restore)
  // without unmounting the toolbar or canceling the replacement file's dimension check.
  useEffect(() => {
    sampleRequest.current?.abort();
    sampleRequest.current = null;
    setLoadingPreset(null);
  }, [caseVersion]);

  // Close presets menu when clicking outside
  useEffect(() => {
    function handleClickOutside(event: MouseEvent) {
      if (
        presetsMenuRef.current &&
        !presetsMenuRef.current.contains(event.target as Node)
      ) {
        setShowPresetsMenu(false);
      }
    }
    const onEscape = (event: KeyboardEvent) => { if (event.key === "Escape") setShowPresetsMenu(false); };
    document.addEventListener("mousedown", handleClickOutside);
    document.addEventListener("keydown", onEscape);
    return () => { document.removeEventListener("mousedown", handleClickOutside); document.removeEventListener("keydown", onEscape); };
  }, []);

  const inspectAndSelectFile = useCallback(
    (file: File) => {
      sampleRequest.current?.abort();
      sampleRequest.current = null;
      setLoadingPreset(null);
      const version = ++inspectionVersion.current;
      setDimWarning(null);
      setSampleError(null);

      if (!/\.dcm$/i.test(file.name) && file.type !== "application/dicom" && (file.type.startsWith("image/") || file.name.match(/\.(png|jpe?g|webp)$/i))) {
        const objectUrl = URL.createObjectURL(file);
        const img = new Image();
        img.onload = () => {
          const w = img.naturalWidth;
          const h = img.naturalHeight;
          URL.revokeObjectURL(objectUrl);

          const isSmall = w < 256 || h < 256;
          const ratio = h > 0 ? Number((w / h).toFixed(2)) : 1.0;
          const isRatioDeviant = ratio > 2.0 || ratio < 0.5;

          if (version !== inspectionVersion.current) return;
          if (isSmall || isRatioDeviant) {
            setDimWarning({
              width: w,
              height: h,
              ratio,
              isSmall,
              isRatioDeviant,
            });
          }
        };
        img.onerror = () => {
          URL.revokeObjectURL(objectUrl);
        };
        img.src = objectUrl;
      }

      onFileSelect(file);
    },
    [onFileSelect]
  );

  const handleDragOver = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(true);
  }, []);

  const handleDragLeave = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(false);
  }, []);

  const handleDrop = useCallback(
    (e: React.DragEvent) => {
      e.preventDefault();
      setIsDragging(false);
      if (disabled || loadingPreset) return;
      const droppedFile = e.dataTransfer.files?.[0];
      if (droppedFile) {
        inspectAndSelectFile(droppedFile);
      }
    },
    [inspectAndSelectFile, disabled, loadingPreset]
  );

  const handleChange = useCallback(
    (e: React.ChangeEvent<HTMLInputElement>) => {
      const selectedFile = e.target.files?.[0];
      if (selectedFile) {
        inspectAndSelectFile(selectedFile);
      }
      e.target.value = "";
    },
    [inspectAndSelectFile]
  );

  const handleLoadPreset = async (fileName: string) => {
    if (disabled || loadingPreset) return;
    const request = new AbortController();
    sampleRequest.current = request;
    const version = ++inspectionVersion.current;
    try {
      setLoadingPreset(fileName);
      setDimWarning(null);
      setSampleError(null);
      const res = await fetch(`/demo_samples/${fileName}`, { signal: request.signal });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const blob = await res.blob();
      if (request.signal.aborted || inspectionVersion.current !== version) return;
      const file = new File([blob], fileName, { type: "image/png" });
      onFileSelect(file);
      setShowPresetsMenu(false);
    } catch {
      if (!request.signal.aborted && inspectionVersion.current === version) setSampleError(tr("Không tải được ca mẫu. Vui lòng thử lại.", "Unable to load the sample case. Please retry."));
    } finally {
      if (sampleRequest.current === request) { sampleRequest.current = null; setLoadingPreset(null); }
    }
  };

  return (
    <div className={compactInline ? "font-sans select-none min-w-0" : "mx-auto my-4 max-w-2xl space-y-2.5 font-sans select-none"}>
      {!compactInline && hasFile && (
        <div className="flex flex-wrap items-center justify-between gap-2 px-1 text-[11px] leading-relaxed text-[var(--muted)]">
          <span>{tr("Chỉ dùng ảnh mẫu hoặc dữ liệu đã khử định danh.", "Use sample or de-identified images only.")}</span>
          <span className="font-mono text-[10px] tracking-wider text-[var(--accent)]">DICOM · PNG · JPEG</span>
        </div>
      )}
      {sampleError && <p role="alert" className="rounded-xl border border-rose-500/30 bg-rose-950/25 px-4 py-3 text-xs text-rose-200">{sampleError}</p>}
      {/* Pre-Validation Dimension Warning */}
      {dimWarning && (
        <div className="bg-amber-950/40 border border-amber-800/80 rounded-xl p-2.5 px-3.5 text-xs text-amber-200 flex items-center gap-2">
          <AlertTriangle className="w-4 h-4 text-amber-400 shrink-0" />
          <span>
            {tr("Kích thước ảnh khác chuẩn", "Non-standard image dimensions")} ({dimWarning.width}×{dimWarning.height} px, {tr("tỷ lệ", "aspect")} {dimWarning.ratio}). {tr("Kích thước được điều chỉnh theo mô hình.", "The image is resized for the selected model.")}
          </span>
        </div>
      )}

      {/* STATE A: A SCAN IS LOADED -> Ultra-Compact Icon Toolbar */}
      {hasFile ? (
        <div className={compactInline ? "flex items-center gap-1.5 min-w-0" : "bg-[var(--panel)] border border-[var(--line)] rounded-xl px-2.5 py-2 flex flex-wrap items-center justify-between gap-2 shadow-sm"}>
          <div className={`flex items-center gap-1.5 text-[11px] min-w-0 ${compactInline ? "max-w-[140px] xl:max-w-[190px]" : "flex-1"}`} title={activeFileName ?? tr("Ảnh đang mở", "Radiograph active")}>
            <FileCheck className="w-3.5 h-3.5 text-[#3FD0C4] shrink-0" aria-hidden="true" />
            <span className="text-[#E6EDF4] font-mono truncate">
              {activeFileName ?? tr("Ảnh đang mở", "Radiograph active")}
            </span>
          </div>

          <div className="flex items-center gap-1.5 shrink-0">
            {loadingPreset && (
              <Sparkles className="w-3.5 h-3.5 text-[#3FD0C4] animate-spin" aria-label={tr("Đang tải...", "Loading...")} />
            )}

            <label
              title={tr("Đổi ảnh X-quang (chỉ dữ liệu đã khử định danh)", "Change scan (de-identified images only)")}
              className={`inline-flex items-center justify-center gap-1 cursor-pointer focus-within:ring-2 focus-within:ring-[var(--accent)] focus-within:ring-offset-2 focus-within:ring-offset-[var(--bg)] rounded-lg bg-[var(--panel-card)] border border-[var(--line)] h-8 px-2 text-[11px] font-medium text-[#9DB0C4] hover:text-[#E6EDF4] hover:border-slate-500 transition ${
                disabled ? "opacity-50 pointer-events-none" : ""
              }`}
            >
              <FolderOpen className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
              <span className="sr-only sm:not-sr-only sm:inline lg:sr-only">{tr("Đổi ảnh", "Change")}</span>
              <input
                type="file"
                accept=".png,.jpg,.jpeg,.webp,.dcm,application/dicom,image/png,image/jpeg,image/webp"
                className="sr-only"
                aria-label={tr("Chọn ảnh X-quang đã khử định danh", "Select a de-identified chest radiograph")}
                onChange={handleChange}
                disabled={disabled}
              />
            </label>

            <div className="relative" ref={presetsMenuRef}>
              <button
                type="button"
                title={tr("Chọn ca mẫu", "Clinical sample cases")}
                aria-label={tr("Chọn ca mẫu", "Clinical sample cases")}
                onClick={() => setShowPresetsMenu((prev) => !prev)}
                aria-expanded={showPresetsMenu}
                aria-controls="sample-case-menu"
                disabled={disabled || Boolean(loadingPreset)}
                className="inline-flex items-center justify-center gap-1 rounded-lg bg-[var(--panel-card)] border border-[var(--line)] h-8 px-2 text-[11px] font-medium text-[#9DB0C4] hover:text-[#E6EDF4] hover:border-slate-500 transition disabled:opacity-50"
              >
                <Layers className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                <ChevronDown
                  className={`w-3 h-3 transition-transform ${
                    showPresetsMenu ? "rotate-180" : ""
                  }`}
                  aria-hidden="true"
                />
              </button>

              {showPresetsMenu && (
                <div id="sample-case-menu" className="fixed left-4 right-4 mt-2 sm:absolute sm:left-auto sm:right-0 sm:top-full sm:w-80 bg-[#0D1520] border border-[#1C2937] rounded-xl p-2.5 shadow-2xl z-50 animate-in fade-in slide-in-from-top-1">
                  <div className="text-[10px] text-[#8C9DB0] font-semibold uppercase tracking-wider pb-2 mb-2 border-b border-[#1C2937]">
                    {tr("Chọn ca mẫu", "Select Clinical Sample Case")}
                  </div>
                  <div className="space-y-1.5">
                    {PRESETS.map((p) => (
                      <button
                        key={p.id}
                        type="button"
                        onClick={() => handleLoadPreset(p.id)}
                        disabled={disabled || Boolean(loadingPreset)}
                        className="w-full text-left p-2 rounded-lg bg-[#111C2B] hover:bg-[#162233] border border-[#1C2937] hover:border-[#3FD0C4]/60 transition flex items-center justify-between group"
                      >
                        <div>
                          <div className="text-xs font-semibold text-[#E6EDF4] group-hover:text-[#3FD0C4]">
                            {p.name}
                          </div>
                          <div className="text-[10px] text-[#8C9DB0] line-clamp-1 mt-0.5">
                            {p.desc}
                          </div>
                        </div>
                        <span
                          className={`text-[9px] font-mono px-1.5 py-0.5 rounded border shrink-0 ml-2 ${p.badgeColor}`}
                        >
                          {p.badge}
                        </span>
                      </button>
                    ))}
                  </div>
                </div>
              )}
            </div>

            {actionSlot}
          </div>
        </div>
      ) : (
        /* STATE B: NO SCAN LOADED -> Frameless Single-Icon Drop Stage + External Sample Strip */
        <div
          onDragOver={handleDragOver}
          onDragLeave={handleDragLeave}
          onDrop={handleDrop}
          className={`mx-auto flex min-h-[54vh] max-w-xl flex-col items-center justify-center rounded-3xl px-4 py-8 text-center transition-colors duration-200 ${
            isDragging ? "bg-[#0A7A74]/10 ring-1 ring-[var(--accent)]/40" : ""
          }`}
        >
          <label
            title={tr("Chọn hoặc kéo thả ảnh X-quang (chỉ dữ liệu đã khử định danh)", "Click or drop chest radiograph (de-identified images only)")}
            className={`group flex flex-col items-center cursor-pointer focus-within:outline-none ${
              disabled ? "opacity-50 pointer-events-none" : ""
            }`}
          >
            <span
              className={`flex h-16 w-16 items-center justify-center rounded-2xl bg-[var(--panel-card)]/90 text-[var(--accent)] ring-1 transition-all duration-200 group-hover:scale-[1.04] group-hover:bg-[#0D9488]/15 group-hover:ring-[var(--accent)]/60 group-active:scale-[0.96] group-focus-within:ring-2 group-focus-within:ring-[var(--accent)] group-focus-within:ring-offset-4 group-focus-within:ring-offset-[var(--bg)] ${
                isDragging ? "scale-[1.08] bg-[#0D9488]/20 ring-[var(--accent)]" : "ring-white/[0.08]"
              }`}
            >
              <UploadCloud className="h-7 w-7" aria-hidden="true" />
            </span>
            <span className="mt-3 text-sm font-medium tracking-tight text-[var(--ink)]">
              {tr("Tải ảnh X-quang", "Open CXR")}
            </span>
            <span className="mt-0.5 font-mono text-[10.5px] tracking-wider text-[var(--muted)]/75">
              DICOM · PNG · JPEG
            </span>
            <span id="cxr-upload-scope" className="sr-only">
              {tr("Chỉ dùng ảnh mẫu hoặc dữ liệu đã khử định danh.", "Use sample or de-identified images only.")}
            </span>
            <input
              type="file"
              accept=".png,.jpg,.jpeg,.webp,.dcm,application/dicom,image/png,image/jpeg,image/webp"
              className="sr-only"
              aria-label={tr("Tải ảnh X-quang (chỉ dữ liệu đã khử định danh)", "Open CXR (de-identified images only)")}
              aria-describedby="cxr-upload-scope"
              onChange={handleChange}
              disabled={disabled}
            />
          </label>

          {/* External Minimal Sample Strip (No boxes inside boxes, zero duplicate badges) */}
          <div className="mt-10 flex w-full flex-col items-center">
            <div aria-hidden="true" className="mb-4 h-px w-24 bg-white/[0.08]" />
            <div className="flex flex-wrap items-center justify-center gap-x-2 gap-y-2">
              {PRESETS.map((p) => (
                <button
                  key={p.id}
                  type="button"
                  title={p.desc}
                  onClick={() => handleLoadPreset(p.id)}
                  disabled={disabled || Boolean(loadingPreset)}
                  className="inline-flex min-h-8 items-center gap-1.5 rounded-full bg-white/[0.03] px-3 py-1.5 text-[11.5px] text-[var(--muted)] ring-1 ring-white/[0.06] transition hover:bg-white/[0.07] hover:text-[var(--ink)] hover:ring-[var(--accent)]/40 active:scale-[0.96] disabled:opacity-50"
                >
                  <span aria-hidden="true" className={`h-1.5 w-1.5 shrink-0 rounded-full ${p.dotColor}`} />
                  <span className="whitespace-nowrap">{p.shortName}</span>
                </button>
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}