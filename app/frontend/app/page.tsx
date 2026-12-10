"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import Image from "next/image";
import DiagnosisDashboard, { NIH_14_DISEASES, NIH_THRESHOLDS } from "./components/DiagnosisDashboard";
import HeatmapViewer from "./components/HeatmapViewer";
import ViewportControlDock, { ViewMode, WL_PRESETS, WindowPreset } from "./components/ViewportControlDock";
import PacsHeader from "./components/PacsHeader";
import UploadDropzone from "./components/UploadDropzone";
import ClinicalRagAssistant from "./components/ClinicalRagAssistant";
import ScanHistoryDrawer, { ScanHistoryItem } from "./components/ScanHistoryDrawer";
import { checkBackendHealth, explainImage, predictImage, getModels } from "./lib/api";
import { availableModelIds, countDetectedFindings, resolveDiseaseThreshold } from "./lib/pacsUtils";
import {
  clearHistoryDb,
  deleteHistoryItemFromDb,
  loadHistoryFromDb,
  saveHistoryItemToDb,
  releaseHistoryPreviews,
  createScanPreview,
  patchScanHistory,
} from "./lib/scanHistoryDb";
import { AuditResponse, PredictionResponse } from "./types";
import {
  Monitor,
  BarChart3,
  FileText,
  BookOpen,
  ArrowRight,
  Printer,
  Sparkles,
  CheckCircle2,
  ClipboardCheck,
} from "lucide-react";

type TabScreen = "viewport" | "findings" | "report" | "rag";

export default function Home() {
  // 4-Tab Core Clinical Navigation State
  const [activeTab, setActiveTab] = useState<TabScreen>("viewport");
  const [availableModels, setAvailableModels] = useState<string[]>(["standard"]);
  const [selectedModel, setSelectedModel] = useState<string>("standard");
  const [ttaEnabled, setTtaEnabled] = useState(true);
  const [failsafeEnabled, setFailsafeEnabled] = useState<boolean>(true);

  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);

  const [heatmapUrl, setHeatmapUrl] = useState<string | null>(null);
  const [heatmapHasAlpha, setHeatmapHasAlpha] = useState(false);
  const [alpha, setAlpha] = useState<number>(45);
  const [prediction, setPrediction] = useState<PredictionResponse | null>(null);
  const [audit, setAudit] = useState<AuditResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [isExplaining, setIsExplaining] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const lastExplanation = useRef<{ file: File; head: string; classIdx: number; diseaseName: string; grounding: boolean; modelName: string } | null>(null);
  const caseVersion = useRef(0);
  const explanationVersion = useRef(0);
  const [connected, setConnected] = useState<boolean | null>(null);

  // Interactive Pathology & Grounding State
  const [selectedHead, setSelectedHead] = useState<string>("head_a");
  const [selectedClass, setSelectedClass] = useState<number>(0);
  const [selectedDiseaseName, setSelectedDiseaseName] = useState<string>("Atelectasis");
  const [clinicalGrounding, setClinicalGrounding] = useState<boolean>(true);
  const [inLungRatio, setInLungRatio] = useState<number | null>(null);
  const [explanationAuditPass, setExplanationAuditPass] = useState<boolean | null>(null);
  const [contourUrl, setContourUrl] = useState<string | null>(null);
  const [contourHasAlpha, setContourHasAlpha] = useState(false);
  const [noActivation, setNoActivation] = useState(false);
  const [maskWarning, setMaskWarning] = useState("");

  // Synchronized 2027 PACS Viewport Controls
  const [viewMode, setViewMode] = useState<ViewMode>("both");
  const [splitView, setSplitView] = useState(false);
  const [inverted, setInverted] = useState(false);
  const [zoom, setZoom] = useState(1);
  const [wlPreset, setWlPreset] = useState<WindowPreset>("default");
  const [brightness, setBrightness] = useState<number>(WL_PRESETS.default.brightness);
  const [contrast, setContrast] = useState<number>(WL_PRESETS.default.contrast);
  const [ctrActive, setCtrActive] = useState(false);
  const [resetSignal, setResetSignal] = useState(0);

  const handleWlPresetChange = (preset: WindowPreset) => {
    setWlPreset(preset);
    setBrightness(WL_PRESETS[preset].brightness);
    setContrast(WL_PRESETS[preset].contrast);
  };

  const handleResetViewport = () => {
    setInverted(false);
    setZoom(1);
    handleWlPresetChange("default");
    setSplitView(false);
    setCtrActive(false);
    setResetSignal((n) => n + 1);
  };

  // Session Scan History & Physician Sign-Off
  const [scanHistory, setScanHistory] = useState<ScanHistoryItem[]>([]);
  const [activeHistoryId, setActiveHistoryId] = useState<string | null>(null);
  const [historyStorageIssue, setHistoryStorageIssue] = useState(false);
  const [historyOpen, setHistoryOpen] = useState(false);
  const [customImpression, setCustomImpression] = useState<string>("");
  const [signedOffAt, setSignedOffAt] = useState<string | null>(null);

  const historyRef = useRef<ScanHistoryItem[]>([]);
  const historyRevision = useRef(0);
  const activeHistoryRef = useRef<string | null>(null);
  const selectHistory = (id: string | null) => { activeHistoryRef.current = id; setActiveHistoryId(id); };
  const replaceHistory = useCallback((items: ScanHistoryItem[]) => {
    const keep = new Set(items.map(item => item.previewUrl));
    releaseHistoryPreviews(historyRef.current.filter(item => !keep.has(item.previewUrl)));
    historyRef.current = items;
    historyRevision.current += 1;
    setScanHistory(items);
  }, []);
  const persistHistory = (item: ScanHistoryItem) => {
    void saveHistoryItemToDb(item).then(saved => { if (!saved) setHistoryStorageIssue(true); });
  };
  const updateHistory = (id: string, patch: Partial<ScanHistoryItem>) => {
    const existing = historyRef.current.find(item => item.id === id);
    if (!existing) return; // A deleted/evicted case must never be resurrected by a late CAM.
    const updated = { ...existing, ...patch };
    replaceHistory(patchScanHistory(historyRef.current, id, patch));
    persistHistory(updated);
  };

  useEffect(() => {
    let active = true;
    const revision = historyRevision.current;
    void loadHistoryFromDb().then(items => {
      if (!active || historyRevision.current !== revision) releaseHistoryPreviews(items);
      else replaceHistory(items);
    });
    return () => { active = false; };
  }, [replaceHistory]);
  useEffect(() => () => {
    caseVersion.current += 1;
    explanationVersion.current += 1;
    releaseHistoryPreviews(historyRef.current);
  }, []);
  // Active image owns its own URL, independent of history thumbnails.
  useEffect(() => {
    if (!file) { setPreviewUrl(null); return; }
    const url = createScanPreview(file);
    setPreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  // Initial Backend Health Probe (with cold-wake retry for serverless HF Space)
  useEffect(() => {
    let active = true;
    let retryTimer: ReturnType<typeof setTimeout> | null = null;
    const probe = (allowRetry: boolean) => {
      checkBackendHealth()
        .then(async () => {
          if (!active) return;
          setConnected(true);
          try {
            const models = await getModels();
            if (active) setAvailableModels(availableModelIds(models));
          } catch {
            // Keep connected status even if optional model list lags on cold start
          }
        })
        .catch(() => {
          if (!active) return;
          setConnected(false);
          if (allowRetry) {
            retryTimer = setTimeout(() => probe(false), 4000);
          }
        });
    };
    probe(true);
    return () => {
      active = false;
      if (retryTimer) clearTimeout(retryTimer);
    };
  }, []);

  // Positive findings count across all panels (Single Source of Truth with Backend thresholds)
  const findingsCount = useMemo(
    () => countDetectedFindings(prediction, NIH_THRESHOLDS),
    [prediction]
  );

  const fetchExplanation = async (
    currentFile: File,
    head: string,
    classIdx: number,
    diseaseName: string,
    grounding: boolean,
    modelName: string = selectedModel
  ) => {
    if (!availableModels.includes(modelName)) {
      setError("This model is unavailable on the connected server. Choose an available model in Analysis Settings before requesting a new explanation.");
      return;
    }
    const currentCase = caseVersion.current;
    const historyId = activeHistoryRef.current;
    const currentExplanation = ++explanationVersion.current;
    lastExplanation.current = { file: currentFile, head, classIdx, diseaseName, grounding, modelName };
    setIsExplaining(true);
    setHeatmapUrl(null);
    setNoActivation(false);
    setMaskWarning("");
    setContourUrl(null);
    setInLungRatio(null);
    setExplanationAuditPass(null);
    setError(null);
    try {
      const explainResult = await explainImage(
        currentFile,
        head,
        classIdx,
        grounding,
        diseaseName,
        modelName
      );
      if (currentCase !== caseVersion.current || currentExplanation !== explanationVersion.current) return;
      setHeatmapHasAlpha(Boolean(explainResult.heatmap_rgba_base64));
      setHeatmapUrl(`data:image/png;base64,${explainResult.heatmap_rgba_base64 || explainResult.heatmap_base64}`);
      setNoActivation(explainResult.heatmap_has_activation === false);
      setMaskWarning(explainResult.mask_warning ?? "");
      if (explainResult.contour_base64) {
        setContourHasAlpha(Boolean(explainResult.contour_rgba_base64));
        setContourUrl(`data:image/png;base64,${explainResult.contour_rgba_base64 || explainResult.contour_base64}`);
      } else {
        setContourUrl(null);
      }
      setInLungRatio(explainResult.in_lung_energy_ratio ?? null);
      setExplanationAuditPass(explainResult.audit_pass ?? null);

      setSelectedHead(head);
      setSelectedClass(classIdx);
      setSelectedDiseaseName(diseaseName);
      setClinicalGrounding(grounding);
      if (historyId) updateHistory(historyId, {
        heatmapUrl: `data:image/png;base64,${explainResult.heatmap_rgba_base64 || explainResult.heatmap_base64}`,
        heatmapHasAlpha: Boolean(explainResult.heatmap_rgba_base64),
        contourUrl: explainResult.contour_base64 ? `data:image/png;base64,${explainResult.contour_rgba_base64 || explainResult.contour_base64}` : null,
        contourHasAlpha: Boolean(explainResult.contour_rgba_base64),
        inLungRatio: explainResult.in_lung_energy_ratio ?? null,
        selectedHead: head, selectedClass: classIdx, selectedDiseaseName: diseaseName,
        clinicalGrounding: grounding, maskWarning: explainResult.mask_warning ?? "",
        auditPass: explainResult.audit_pass ?? null, noActivation: explainResult.heatmap_has_activation === false,
      });
    } catch (err) {
      if (currentCase !== caseVersion.current || currentExplanation !== explanationVersion.current) return;
      if (err instanceof Error && err.name === "AbortError") {
        setError("Explanation computation timed out. Please retry.");
      } else if (err instanceof TypeError) {
        setConnected(false);
        setError("Could not reach LungRay API backend (Port 8000). Please ensure server is running.");
      } else {
        setError(err instanceof Error ? err.message : "Failed to generate heatmap.");
      }
    } finally {
      if (currentCase === caseVersion.current && currentExplanation === explanationVersion.current) setIsExplaining(false);
    }
  };

  const handleFileSelect = (selectedFile: File) => {
    caseVersion.current += 1;
    setLoading(false);
    setIsExplaining(false);
    setFile(selectedFile);
    selectHistory(null);
    setError(null);
    setSignedOffAt(null);
    setCustomImpression("");
    lastExplanation.current = null;
    setHeatmapUrl(null);
    setNoActivation(false);
    setMaskWarning("");
    setContourUrl(null);
    setPrediction(null);
    setAudit(null);
    setInLungRatio(null);
    setExplanationAuditPass(null);
  };

  const handleRestoreHistory = (item: ScanHistoryItem) => {
    caseVersion.current += 1;
    setLoading(false);
    setIsExplaining(false);
    selectHistory(item.id);
    setFile(item.file);
    lastExplanation.current = null;
    setAudit(null);
    setSelectedModel(item.modelName ?? item.prediction.active_model ?? "standard");
    setClinicalGrounding(item.clinicalGrounding ?? true);
    setExplanationAuditPass(item.auditPass ?? null);
    setPrediction(item.prediction);
    setHeatmapUrl(item.heatmapUrl);
    setHeatmapHasAlpha(item.heatmapHasAlpha);
    setContourUrl(item.contourUrl);
    setContourHasAlpha(item.contourHasAlpha);
    setInLungRatio(item.inLungRatio);
    setSelectedHead(item.selectedHead);
    setSelectedClass(item.selectedClass);
    setSelectedDiseaseName(item.selectedDiseaseName);
    setSignedOffAt(item.signedOffAt);
    setCustomImpression((item.customImpression ?? item.prediction.report?.impression ?? "").replace(/<[^>]*>/g, ""));
    setError(null);
    setNoActivation(item.noActivation ?? false);
    setMaskWarning(item.maskWarning ?? "Historical mask provenance unavailable; audit is unverified.");
    setActiveTab("viewport");
  };

  const handleDeleteHistoryItem = (id: string) => {
    replaceHistory(historyRef.current.filter(item => item.id !== id));
    if (activeHistoryRef.current === id) selectHistory(null);
    void deleteHistoryItemFromDb(id).then(deleted => { if (!deleted) setHistoryStorageIssue(true); });
  };

  const handleClearHistory = () => {
    replaceHistory([]);
    selectHistory(null);
    void clearHistoryDb().then(cleared => { if (!cleared) setHistoryStorageIssue(true); });
  };

  const handleSignOffReport = () => {
    if (!prediction || loading || isExplaining || prediction.safety?.is_safe !== true || prediction.report?.is_blocked || prediction.inference_source === "unavailable" || signedOffAt) return;
    const timestamp = new Date().toLocaleString("en-GB", { hour12: false });
    setSignedOffAt(timestamp);
    if (activeHistoryRef.current) updateHistory(activeHistoryRef.current, { signedOffAt: timestamp, customImpression });
  };

  const handleAnalyze = async () => {
    if (!file || !previewUrl) return;
    if (!availableModels.includes(selectedModel)) {
      setError("This model is unavailable on the connected server. Choose an available model in Analysis Settings before running a new analysis.");
      return;
    }
    const selectedFile = file;
    const currentCase = ++caseVersion.current;
    selectHistory(null);
    setError(null);
    setPrediction(null);
    setHeatmapUrl(null);
    setNoActivation(false);
    setMaskWarning("");
    setContourUrl(null);
    setInLungRatio(null);
    setExplanationAuditPass(null);
    setSignedOffAt(null);
    setLoading(true);

    try {
      await checkBackendHealth();
      setConnected(true);
    } catch {
      setConnected(false);
      // Continue to the request; transport failure produces a blocked unavailable response.
    }

    try {
      const predResult = await predictImage(selectedFile, selectedModel, failsafeEnabled, ttaEnabled);
      if (currentCase !== caseVersion.current) return;
      const sanitizedImpression = (predResult.report?.impression ?? "").replace(/<[^>]*>/g, "");
      setPrediction(predResult);
      setCustomImpression(sanitizedImpression);
      setAudit(null);
      setLoading(false);

      if (predResult.inference_source === "unavailable") {
        setConnected(false);
        setError(predResult.report?.impression ?? "Backend unavailable");
        return;
      }
      setConnected(true);

      // Prioritize highest-confidence pathology relative to active backend thresholds
      const nihList = [
        "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass",
        "Nodule", "Pneumonia", "Pneumothorax", "Consolidation", "Edema",
        "Emphysema", "Fibrosis", "Pleural_Thickening", "Hernia"
      ];
      let bestHead = "head_a";
      let bestClass = 0;
      let bestName = "Atelectasis";
      let maxScore = 0;

      if (predResult.head_a_prediction) {
        nihList.forEach((d, idx) => {
          const prob = predResult.head_a_prediction[d] ?? 0;
          if (prob > maxScore) {
            maxScore = prob;
            bestHead = "head_a";
            bestClass = idx;
            bestName = d;
          }
        });
      }

      const tbProb = predResult.head_b_tb_screening?.tb_probability ?? 0;
      if (predResult.head_b_tb_screening?.is_positive && tbProb > maxScore) {
        maxScore = tbProb;
        bestHead = "head_b";
        bestClass = 0;
        bestName = "Tuberculosis";
      }

      const covProb = predResult.head_c_covidx?.covid_probability ?? 0;
      if (predResult.head_c_covidx?.is_positive && covProb > maxScore) {
        maxScore = covProb;
        bestHead = "head_c";
        bestClass = 0;
        bestName = "COVID-19";
      }

      // Compute concise real summary for History
      let summaryLabel = "Clear";
      let tone: ScanHistoryItem["tone"] = "clear";
      if (predResult.safety?.decision === "REJECT") {
        summaryLabel = "Rejected (Safety Gate)";
        tone = "rejected";
      } else if (predResult.head_b_tb_screening?.is_positive) {
        summaryLabel = `TB Alert ${(tbProb * 100).toFixed(0)}%`;
        tone = "critical";
      } else if (predResult.head_c_covidx?.is_positive) {
        summaryLabel = `COVID-19 ${(covProb * 100).toFixed(0)}%`;
        tone = "critical";
      } else if (maxScore >= resolveDiseaseThreshold(predResult, bestName, NIH_THRESHOLDS)) {
        summaryLabel = `${bestName.replace(/_/g, " ")} ${(maxScore * 100).toFixed(0)}%`;
        tone = "alert";
      }

      const createdAt = Date.now();
      const historyId = `SCAN-${createdAt}-${globalThis.crypto?.randomUUID?.() ?? Math.random().toString(36).slice(2)}`;
      const newEntry: ScanHistoryItem = {
        id: historyId,
        createdAt, modelName: selectedModel, clinicalGrounding,
        customImpression: sanitizedImpression,
        maskWarning: "", auditPass: null, noActivation: false,
        filename: selectedFile.name,
        previewUrl: createScanPreview(selectedFile),
        analyzedAt: new Date().toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit" }),
        summaryLabel,
        tone,
        file: selectedFile,
        prediction: predResult,
        heatmapUrl: null,
        heatmapHasAlpha: false,
        contourUrl: null,
        contourHasAlpha: false,
        inLungRatio: predResult.in_lung_energy_ratio ?? null,
        selectedHead: bestHead,
        selectedClass: bestClass,
        selectedDiseaseName: bestName,
        signedOffAt: null,
      };
      selectHistory(historyId);
      replaceHistory([newEntry, ...historyRef.current].slice(0, 20));
      persistHistory(newEntry);

      if (predResult.safety?.decision !== "REJECT") {
        await fetchExplanation(selectedFile, bestHead, bestClass, bestName, clinicalGrounding);
      }
    } catch (err) {
      if (currentCase !== caseVersion.current) return;
      if (err instanceof Error && err.name === "AbortError") {
        setError("Inference request timed out. Please retry.");
      } else {
        setError(err instanceof Error ? err.message : "Failed to analyze radiograph.");
      }
    } finally {
      if (currentCase === caseVersion.current) setLoading(false);
    }
  };

  const handleSelectPathology = async (
    head: string,
    classIdx: number,
    diseaseName: string
  ) => {
    if (!file || !prediction) return;
    await fetchExplanation(file, head, classIdx, diseaseName, clinicalGrounding);
  };

  const handleToggleGrounding = async (newGrounding: boolean) => {
    if (!file || !prediction) {
      setClinicalGrounding(newGrounding);
      return;
    }
    await fetchExplanation(
      file,
      selectedHead,
      selectedClass,
      selectedDiseaseName,
      newGrounding,
      selectedModel
    );
  };

  const handleModelChange = (newModel: string) => {
    if (loading || isExplaining || !availableModels.includes(newModel)) return;
    caseVersion.current += 1;
    selectHistory(null);
    setLoading(false); setIsExplaining(false); setSignedOffAt(null);
    setSelectedModel(newModel);
    setError(null);
    lastExplanation.current = null;
    setPrediction(null);
    setHeatmapUrl(null);
    setNoActivation(false);
    setMaskWarning("");
    setContourUrl(null);
    setInLungRatio(null);
    setExplanationAuditPass(null);
    setAudit(null);
  };

  const handleToggleFailsafe = (enabled: boolean) => {
    caseVersion.current += 1;
    selectHistory(null); setSignedOffAt(null);
    setError(null);
    lastExplanation.current = null;
    setFailsafeEnabled(enabled);
    setPrediction(null);
    setHeatmapUrl(null);
    setNoActivation(false);
    setMaskWarning("");
    setContourUrl(null);
    setInLungRatio(null);
    setExplanationAuditPass(null);
  };

  return (
    <div className="min-h-screen bg-[#070B12] text-[#E6EDF4] font-sans">
      {/* Primary PACS Header */}
      <PacsHeader
        selectedModel={selectedModel}
        onSelectModel={handleModelChange}
        availableModels={availableModels}
        failsafeEnabled={failsafeEnabled}
        onToggleFailsafe={handleToggleFailsafe}
        ttaEnabled={ttaEnabled}
        onToggleTta={(value) => {
          caseVersion.current += 1;
          selectHistory(null); setSignedOffAt(null);
          setTtaEnabled(value);
          setError(null);
          lastExplanation.current = null;
          setPrediction(null);
          setHeatmapUrl(null);
          setNoActivation(false);
          setMaskWarning("");
          setContourUrl(null);
          setInLungRatio(null);
          setExplanationAuditPass(null);
        }}
        connected={connected}
        disabled={loading || isExplaining}
        historyCount={scanHistory.length}
        onOpenHistory={() => setHistoryOpen(true)}
      />

      {!availableModels.includes(selectedModel) && <p role="status" className="px-4 py-2 text-xs text-amber-300">This study used a model unavailable on this server. Its saved results retain their original model; choose an available model in Analysis Settings to analyze again.</p>}
      {historyStorageIssue && <p role="status" className="px-4 py-2 text-xs text-amber-300">Local history could not be updated. This session remains usable; reload to verify changes or clear site storage in browser settings.</p>}
      <ScanHistoryDrawer
        isOpen={historyOpen}
        onClose={() => setHistoryOpen(false)}
        items={scanHistory}
        activeId={activeHistoryId}
        onSelect={handleRestoreHistory}
        onDeleteItem={handleDeleteHistoryItem}
        onClear={handleClearHistory}
      />

      <main className="w-full max-w-[1750px] mx-auto p-3 sm:p-5 pb-24 md:pb-6 space-y-3 sm:space-y-4">
        {/* ========================================================================= */}
        {/* DESKTOP / TABLET 4-TAB SCREEN SWITCHER                                    */}
        {/* ========================================================================= */}
        <div className="hidden md:flex bg-[#0D1520] border border-[#1C2937] rounded-xl p-1.5 items-center justify-between gap-2 shadow-lg">
          <nav className="flex items-center gap-1.5 w-full sm:w-auto overflow-x-auto" aria-label="Workstation Tabs">
            {/* Tab 1: Viewport & Inspection */}
            <button
              type="button"
              onClick={() => setActiveTab("viewport")}
              className={`inline-flex items-center gap-2 px-3.5 py-2 rounded-lg text-xs font-semibold uppercase tracking-wider transition-all whitespace-nowrap ${
                activeTab === "viewport"
                  ? "bg-[#0A7A74] text-white border border-[#3FD0C4]/60 shadow-sm shadow-[#3FD0C4]/20"
                  : "text-[#8C9DB0] hover:text-[#E6EDF4] hover:bg-[#111C2B]"
              }`}
            >
              <Monitor className="w-3.5 h-3.5 text-[#3FD0C4]" />
              <span>1 · Viewport &amp; Inspection</span>
            </button>

            {/* Tab 2: Diagnostic Findings */}
            <button
              type="button"
              onClick={() => setActiveTab("findings")}
              className={`inline-flex items-center gap-2 px-3.5 py-2 rounded-lg text-xs font-semibold uppercase tracking-wider transition-all whitespace-nowrap ${
                activeTab === "findings"
                  ? "bg-[#0A7A74] text-white border border-[#3FD0C4]/60 shadow-sm shadow-[#3FD0C4]/20"
                  : "text-[#8C9DB0] hover:text-[#E6EDF4] hover:bg-[#111C2B]"
              }`}
            >
              <BarChart3 className="w-3.5 h-3.5 text-[#3FD0C4]" />
              <span>2 · Findings Panel</span>
              {!loading && prediction && (
                <span className="ml-1 px-1.5 py-0.2 rounded text-[9px] font-mono font-bold uppercase bg-[#070B12] text-[#3FD0C4] border border-[#3FD0C4]/40">
                  {findingsCount > 0 ? `${findingsCount}` : "Clear"}
                </span>
              )}
            </button>

            {/* Tab 3: Clinical Report */}
            <button
              type="button"
              onClick={() => setActiveTab("report")}
              className={`inline-flex items-center gap-2 px-3.5 py-2 rounded-lg text-xs font-semibold uppercase tracking-wider transition-all whitespace-nowrap ${
                activeTab === "report"
                  ? "bg-[#0A7A74] text-white border border-[#3FD0C4]/60 shadow-sm shadow-[#3FD0C4]/20"
                  : "text-[#8C9DB0] hover:text-[#E6EDF4] hover:bg-[#111C2B]"
              }`}
            >
              <FileText className="w-3.5 h-3.5 text-[#3FD0C4]" />
              <span>3 · Clinical Report</span>
            </button>

            {/* Tab 4: Knowledge Assistant (RAG) */}
            <button
              type="button"
              onClick={() => setActiveTab("rag")}
              className={`inline-flex items-center gap-2 px-3.5 py-2 rounded-lg text-xs font-semibold uppercase tracking-wider transition-all whitespace-nowrap ${
                activeTab === "rag"
                  ? "bg-[#0A7A74] text-white border border-[#3FD0C4]/60 shadow-sm shadow-[#3FD0C4]/20"
                  : "text-[#8C9DB0] hover:text-[#E6EDF4] hover:bg-[#111C2B]"
              }`}
            >
              <BookOpen className="w-3.5 h-3.5 text-[#3FD0C4]" />
              <span>4 · Knowledge Assistant (RAG)</span>
            </button>
          </nav>

          {/* Quick Context Summary */}
          <div className="hidden lg:flex items-center gap-2 text-xs text-[#8C9DB0]">
            {file ? (
              <span className="truncate max-w-[200px] text-[#E6EDF4] font-mono">
                {file.name}
              </span>
            ) : (
              <span className="text-[#566475] italic">No scan loaded</span>
            )}
          </div>
        </div>

        {/* Global Error Notice */}
        {error && (
          <div className="bg-rose-950/40 border border-rose-800 text-rose-200 p-3 rounded-xl text-xs flex items-center justify-between gap-3 shadow-md">
            <span>{error}</span>
            <button
              type="button"
              onClick={() => setError(null)}
              className="text-rose-400 hover:text-white font-mono uppercase text-[10px]"
            >
              Dismiss
            </button>
          </div>
        )}

        {/* ========================================================================= */}
        {/* TAB 1: VIEWPORT & INSPECTION (2027 ZERO-SCROLL SIDE-BY-SIDE DOCK)         */}
        {/* ========================================================================= */}
        {activeTab === "viewport" && (
          <div className="space-y-3 animate-in fade-in duration-200">
            {/* Unified Study Bar + Primary Analyze Action */}
            <UploadDropzone
              onFileSelect={handleFileSelect}
              disabled={loading || isExplaining}
              hasFile={Boolean(file)}
              activeFileName={file?.name}
              actionSlot={
                <div className="flex items-center gap-2 flex-1 sm:flex-initial">
                  <button
                    type="button"
                    onClick={handleAnalyze}
                    disabled={!file || loading || isExplaining}
                    className="flex-1 sm:flex-initial justify-center rounded-lg bg-[#0A7A74] hover:bg-[#0A7A74]/85 border border-[#3FD0C4]/60 px-4 py-1.5 text-white font-semibold text-xs tracking-wider uppercase transition-all shadow-md shadow-[#3FD0C4]/20 disabled:opacity-40 disabled:pointer-events-none flex items-center gap-1.5"
                  >
                    {loading ? (
                      <>
                        <Sparkles className="w-3.5 h-3.5 animate-spin text-[#3FD0C4]" />
                        <span>Analyzing...</span>
                      </>
                    ) : (
                      <>
                        <Monitor className="w-3.5 h-3.5 text-[#3FD0C4]" />
                        <span>Run AI Analysis</span>
                      </>
                    )}
                  </button>

                  {!loading && prediction && (
                    <button
                      type="button"
                      onClick={() => setActiveTab("findings")}
                      className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-[#111C2B] border border-[#1C2937] hover:border-[#3FD0C4] text-xs font-medium text-[#3FD0C4] transition"
                    >
                      <span>Findings ({findingsCount})</span>
                      <ArrowRight className="w-3 h-3" />
                    </button>
                  )}
                </div>
              }
            />

            {/* Side-by-Side Zero-Scroll Grid: Fit-to-Screen X-Ray Canvas + Right Control Dock */}
            <div className="grid gap-4 lg:grid-cols-[minmax(0,1.45fr)_minmax(350px,1fr)] items-start">
              <HeatmapViewer
                key={previewUrl}
                isUnavailable={prediction?.inference_source === "unavailable"}
                original={previewUrl}
                heatmap={heatmapUrl}
                heatmapHasAlpha={heatmapHasAlpha}
                contour={contourUrl}
                contourHasAlpha={contourHasAlpha}
                alpha={alpha}
                diseaseName={selectedDiseaseName}
                isGrounded={clinicalGrounding}
                inLungRatio={maskWarning ? null : (inLungRatio ?? audit?.in_lung_energy_ratio ?? null)}
                isExplaining={isExplaining || loading}
                isRejected={prediction?.safety?.decision === "REJECT"}
                viewMode={viewMode}
                onViewModeChange={setViewMode}
                splitView={splitView}
                onSplitViewChange={setSplitView}
                inverted={inverted}
                zoom={zoom}
                brightness={brightness}
                contrast={contrast}
                ctrActive={ctrActive}
                onCtrToggle={() => setCtrActive((v) => !v)}
                resetSignal={resetSignal}
                onResetViewport={handleResetViewport}
              />

              <ViewportControlDock
                hasFile={Boolean(file)}
                prediction={prediction}
                loading={loading}
                isExplaining={isExplaining}
                findingsCount={findingsCount}
                selectedHead={selectedHead}
                selectedClass={selectedClass}
                selectedDiseaseName={selectedDiseaseName}
                onSelectPathology={handleSelectPathology}
                alpha={alpha}
                onAlphaChange={setAlpha}
                clinicalGrounding={clinicalGrounding}
                onToggleGrounding={handleToggleGrounding}
                viewMode={viewMode}
                onViewModeChange={setViewMode}
                splitView={splitView}
                onSplitViewChange={setSplitView}
                wlPreset={wlPreset}
                onWlPresetChange={handleWlPresetChange}
                brightness={brightness}
                onBrightnessChange={setBrightness}
                contrast={contrast}
                onContrastChange={setContrast}
                inverted={inverted}
                onInvertedChange={setInverted}
                zoom={zoom}
                onZoomChange={setZoom}
                ctrActive={ctrActive}
                onCtrToggle={() => setCtrActive((v) => !v)}
                onResetViewport={handleResetViewport}
                maskWarning={maskWarning}
                inLungRatio={inLungRatio ?? audit?.in_lung_energy_ratio ?? null}
                noActivation={noActivation}
              />
            </div>
          </div>
        )}

        {/* ========================================================================= */}
        {/* TAB 2: DIAGNOSTIC FINDINGS PANEL                                         */}
        {/* ========================================================================= */}
        {activeTab === "findings" && (
          <div className="space-y-4 animate-in fade-in duration-200">
            <DiagnosisDashboard
              prediction={prediction}
              auditRatio={inLungRatio ?? audit?.in_lung_energy_ratio ?? null}
              auditPass={audit?.pass_80_percent ?? null}
              selectedHead={selectedHead}
              selectedClass={selectedClass}
              onSelectPathology={handleSelectPathology}
              onNavigateToScan={() => setActiveTab("viewport")}
              onBypassFailsafe={() => handleToggleFailsafe(false)}
              isExplaining={isExplaining || loading}
            />

            {/* Workflow Navigation Bar between Tabs */}
            <div className="flex flex-wrap items-center justify-between gap-3 bg-[#0D1520] border border-[#1C2937] rounded-xl p-3 px-4 shadow-md">
              <button
                type="button"
                onClick={() => setActiveTab("viewport")}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#111C2B] border border-[#1C2937] hover:border-slate-600 text-xs text-[#8C9DB0] hover:text-[#E6EDF4] transition"
              >
                <span>← Return to Viewport</span>
              </button>

              <button
                type="button"
                onClick={() => setActiveTab("report")}
                className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg bg-[#0A7A74] hover:bg-[#0A7A74]/80 text-white text-xs font-semibold shadow-sm transition"
              >
                <span>Proceed to Clinical Report</span>
                <ArrowRight className="w-3.5 h-3.5" />
              </button>
            </div>
          </div>
        )}

        {/* ========================================================================= */}
        {/* TAB 3: CLINICAL CDS REPORT                                               */}
        {/* ========================================================================= */}
        {activeTab === "report" && (
          <div className="space-y-4 animate-in fade-in duration-200">
            {/* Formal Report Card */}
            <div className="rounded-xl border border-[#1C2937] bg-[#0D1520] p-6 space-y-5 shadow-xl text-[#E6EDF4]">
              {/* Report Header */}
              <div className="flex flex-wrap items-center justify-between gap-3 pb-4 border-b border-[#1C2937]">
                <div>
                  <h2 className="text-lg font-bold tracking-tight text-[#E6EDF4]">
                    LungRay Clinical Decision Support (CDS) Report
                  </h2>
                  <p className="text-xs text-[#8C9DB0] mt-0.5">
                    Automated Second-Reader Radiologic Evaluation
                  </p>
                </div>
                <div className="text-right text-xs font-mono text-[#8C9DB0]">
                  <p>Scan ID: <span className="text-[#E6EDF4]">{file?.name ?? "N/A"}</span></p>
                  <p>AI Engine: <span className="text-[#3FD0C4]">{prediction?.model_display_name ?? selectedModel}</span></p>
                  <p>Processing: <span className="text-[#E6EDF4]">{prediction ? `${prediction.inference_time_ms.toFixed(0)} ms` : "—"}</span></p>
                </div>
              </div>

              {/* Clinical Impression Box */}
              <div className="p-4 rounded-xl bg-[#111C2B] border border-[#1C2937] space-y-2">
                <h3 className="text-xs font-bold uppercase tracking-wider text-[#3FD0C4]">
                  Clinical Impression
                </h3>
                <p className="text-sm text-[#E6EDF4] leading-relaxed">
                  {isExplaining
                    ? "Generating anatomical activation heatmap..."
                    : (inLungRatio !== null && inLungRatio < 0.8) || explanationAuditPass === false
                    ? "Heatmap activation within lung parenchyma is below 80%. Automated impression withheld; radiologist review advised."
                    : prediction?.report?.impression?.replace(/<[^>]*>/g, "") ?? "No radiograph analyzed yet."}
                </p>
                {maskWarning && (
                  <p className="text-xs text-amber-400 pt-1 border-t border-[#1C2937]">
                    Anatomical note: {maskWarning}
                  </p>
                )}
              </div>

              {/* Side-by-Side Visual Documentation (Radiograph + Heatmap) */}
              {previewUrl && (
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 p-4 rounded-xl bg-[#111C2B] border border-[#1C2937]">
                  <figure className="space-y-1.5">
                    <figcaption className="text-xs font-semibold text-[#8C9DB0] uppercase tracking-wider">
                      Original Radiograph (512×512 Standardized)
                    </figcaption>
                    <div className="relative aspect-square rounded-lg overflow-hidden bg-black border border-[#1C2937]">
                      <Image src={previewUrl} alt="Original CXR" fill className="object-contain" />
                    </div>
                  </figure>

                  <figure className="space-y-1.5">
                    <figcaption className="text-xs font-semibold text-[#8C9DB0] uppercase tracking-wider">
                      Grad-CAM Localization ({selectedDiseaseName})
                    </figcaption>
                    <div className="relative aspect-square rounded-lg overflow-hidden bg-black border border-[#1C2937]">
                      {heatmapUrl ? (
                        <>
                          <Image src={previewUrl} alt="Original CXR" fill className="object-contain" />
                          <Image
                            src={heatmapUrl}
                            alt="Grad-CAM overlay"
                            fill
                            className="object-contain"
                            style={{ opacity: alpha / 100, mixBlendMode: heatmapHasAlpha ? "normal" : "screen" }}
                          />
                        </>
                      ) : (
                        <div className="flex h-full items-center justify-center text-xs text-[#566475]">
                          Heatmap not generated
                        </div>
                      )}
                    </div>
                  </figure>
                </div>
              )}

              {/* Diagnostic Findings Table with ICD-10 */}
              {prediction && prediction.safety?.decision !== "REJECT" && (
                <div className="space-y-2">
                  <h3 className="text-xs font-bold uppercase tracking-wider text-[#8C9DB0]">
                    Pathology Evaluation Summary Table
                  </h3>
                  <div className="overflow-x-auto rounded-xl border border-[#1C2937]">
                    <table className="w-full text-left text-xs text-[#E6EDF4]">
                      <thead className="bg-[#111C2B] text-[#8C9DB0] uppercase font-mono text-[10px] border-b border-[#1C2937]">
                        <tr>
                          <th className="p-3">Pathology</th>
                          <th className="p-3">ICD-10</th>
                          <th className="p-3">Score / Cutoff</th>
                          <th className="p-3">Detection Status</th>
                          <th className="p-3">Clinical Action</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-[#1C2937]">
                        {NIH_14_DISEASES.map((disease) => {
                          const score = prediction.head_a_prediction?.[disease.id];
                          const threshold = resolveDiseaseThreshold(prediction, disease.id, NIH_THRESHOLDS);
                          const isDetected = score !== undefined && score >= threshold;

                          return (
                            <tr key={disease.id} className="hover:bg-[#111C2B]/50 transition-colors">
                              <td className="p-3 font-medium text-[#E6EDF4]">{disease.name}</td>
                              <td className="p-3 font-mono text-[#8C9DB0]">{disease.icd10}</td>
                              <td className="p-3 font-mono">
                                {score === undefined ? "—" : `${(score * 100).toFixed(1)}%`} / {(threshold * 100).toFixed(1)}%
                              </td>
                              <td className="p-3">
                                <span
                                  className={`px-2 py-0.5 rounded text-[10px] font-mono font-bold uppercase border ${
                                    isDetected
                                      ? "bg-[#0A7A74]/30 text-[#3FD0C4] border-[#3FD0C4]/50"
                                      : "bg-[#070B12] text-[#8C9DB0] border-[#1C2937]"
                                  }`}
                                >
                                  {isDetected ? "Detected" : "Clear"}
                                </span>
                              </td>
                              <td className="p-3 text-[#8C9DB0]">
                                {isDetected ? "Radiologist verification recommended" : "Routine clinical monitoring"}
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              {/* Follow-up Recommendations */}
              {prediction?.report?.recommendations && prediction.report.recommendations.length > 0 && (
                <div className="p-4 rounded-xl bg-[#111C2B] border border-[#1C2937] space-y-2">
                  <h3 className="text-xs font-bold uppercase tracking-wider text-[#3FD0C4]">
                    Follow-Up Clinical Recommendations
                  </h3>
                  <ul className="list-disc pl-5 space-y-1 text-xs text-[#E6EDF4] leading-relaxed">
                    {prediction.report.recommendations.map((rec, index) => (
                      <li key={index}>{rec.replace(/<[^>]*>/g, "")}</li>
                    ))}
                  </ul>
                </div>
              )}

              {/* Physician Clinical Impression & Electronic Sign-Off */}
              {prediction && (
                <div className="p-4 rounded-xl bg-[#090F17] border border-[#1C2937] space-y-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <h3 className="text-xs font-bold uppercase tracking-wider text-[#E6EDF4] flex items-center gap-2">
                      <ClipboardCheck className="w-4 h-4 text-[#3FD0C4]" />
                      Attending Radiologist Impression &amp; Electronic Sign-Off
                    </h3>
                    {signedOffAt && (
                      <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-emerald-950/70 border border-emerald-500/40 text-emerald-300 text-[11px] font-semibold">
                        <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400" />
                        Signed Off • {signedOffAt}
                      </span>
                    )}
                  </div>
                  <textarea
                    rows={3}
                    value={customImpression}
                    onChange={(e) => setCustomImpression(e.target.value)}
                    disabled={Boolean(signedOffAt)}
                    placeholder="Edit or append clinical findings prior to physician sign-off..."
                    className="w-full rounded-lg border border-[#1C2937] bg-[#111C2B] p-3 text-xs text-[#E6EDF4] placeholder-[#566475] focus:border-[#3FD0C4] focus:outline-none disabled:opacity-75"
                  />
                  {!signedOffAt && (
                    <div className="flex items-center justify-end">
                      <button
                        type="button"
                        onClick={handleSignOffReport}
                        disabled={loading || isExplaining || prediction.safety?.is_safe !== true || prediction.report?.is_blocked || prediction.inference_source === "unavailable"}
                        className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-bold transition shadow-md"
                      >
                        <CheckCircle2 className="w-3.5 h-3.5" />
                        <span>Approve &amp; Sign-Off Report</span>
                      </button>
                    </div>
                  )}
                </div>
              )}

              {/* Action Buttons: Print, PDF Export & Knowledge Assistant Link */}
              <div className="flex flex-wrap items-center justify-between gap-3 pt-4 border-t border-[#1C2937]">
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={() => window.print()}
                    disabled={!prediction || prediction.safety?.is_safe !== true || prediction.report?.is_blocked}
                    className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-[#0A7A74] hover:bg-[#0A7A74]/80 text-white text-xs font-semibold transition"
                  >
                    <Printer className="w-3.5 h-3.5" />
                    <span>Print Report</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => window.print()}
                    disabled={!prediction || prediction.safety?.is_safe !== true || prediction.report?.is_blocked}
                    className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-[#111C2B] hover:bg-[#162233] border border-[#1C2937] text-[#E6EDF4] text-xs font-semibold transition"
                  >
                    <span>Save as PDF</span>
                  </button>
                </div>

                <button
                  type="button"
                  onClick={() => setActiveTab("rag")}
                  className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-[#111C2B] border border-[#1C2937] hover:border-[#3FD0C4] text-[#3FD0C4] text-xs font-semibold transition"
                >
                  <span>Consult Knowledge Assistant (RAG)</span>
                  <ArrowRight className="w-3.5 h-3.5" />
                </button>
              </div>
            </div>
          </div>
        )}

        {/* ========================================================================= */}
        {/* TAB 4: CLINICAL KNOWLEDGE ASSISTANT (RAG)                                */}
        {/* ========================================================================= */}
        {activeTab === "rag" && (
          <div className="space-y-4 animate-in fade-in duration-200">
            {prediction ? (
              <>
                <div className="flex items-center justify-between bg-[#0D1520] border border-[#1C2937] rounded-xl p-2.5 px-4 shadow-md">
                  <span className="text-xs text-[#8C9DB0]">
                    Evidence-grounded clinical knowledge contextualized to active findings.
                  </span>
                  <button
                    type="button"
                    onClick={() => setActiveTab("findings")}
                    className="inline-flex items-center gap-1.5 text-xs text-[#3FD0C4] hover:underline"
                  >
                    <span>← Return to Findings</span>
                  </button>
                </div>
                <ClinicalRagAssistant
                  prediction={prediction}
                  ratio={inLungRatio ?? audit?.in_lung_energy_ratio ?? null}
                />
              </>
            ) : (
              <div className="bg-[#0D1520] border border-[#1C2937] rounded-xl p-8 text-center text-[#8C9DB0] space-y-2">
                <BookOpen className="w-8 h-8 mx-auto text-[#566475]" />
                <h3 className="text-sm font-semibold text-[#E6EDF4]">
                  No Active Radiograph Case Loaded
                </h3>
                <p className="text-xs text-[#8C9DB0] max-w-md mx-auto">
                  Please ingest a chest radiograph and run AI analysis in Tab 1 to enable case-grounded clinical knowledge lookup.
                </p>
                <button
                  type="button"
                  onClick={() => setActiveTab("viewport")}
                  className="mt-3 inline-flex items-center gap-1.5 px-4 py-2 rounded-lg bg-[#0A7A74] text-white text-xs font-semibold"
                >
                  <span>Go to Viewport</span>
                  <ArrowRight className="w-3.5 h-3.5" />
                </button>
              </div>
            )}
          </div>
        )}
      </main>

      {/* ========================================================================= */}
      {/* MOBILE APP BOTTOM TAB BAR                                                 */}
      {/* ========================================================================= */}
      <nav
        aria-label="Mobile Navigation"
        className="md:hidden fixed bottom-0 inset-x-0 z-40 border-t border-[#1C2937] bg-[#0B121C]/95 backdrop-blur-xl pb-[env(safe-area-inset-bottom)] shadow-[0_-8px_24px_rgba(0,0,0,0.45)]"
      >
        <div className="grid grid-cols-4 h-14">
          <button
            type="button"
            onClick={() => setActiveTab("viewport")}
            className={`flex flex-col items-center justify-center gap-0.5 text-[10px] font-semibold transition-colors ${
              activeTab === "viewport" ? "text-[#3FD0C4]" : "text-[#8C9DB0]"
            }`}
          >
            <Monitor className="w-4 h-4" />
            <span>Scan</span>
          </button>

          <button
            type="button"
            onClick={() => setActiveTab("findings")}
            className={`relative flex flex-col items-center justify-center gap-0.5 text-[10px] font-semibold transition-colors ${
              activeTab === "findings" ? "text-[#3FD0C4]" : "text-[#8C9DB0]"
            }`}
          >
            <div className="relative">
              <BarChart3 className="w-4 h-4" />
              {!loading && prediction && (
                <span className="absolute -top-1.5 -right-3 px-1 rounded-full bg-[#0A7A74] text-white text-[9px] font-mono leading-tight border border-[#3FD0C4]/60">
                  {findingsCount}
                </span>
              )}
            </div>
            <span>Findings</span>
          </button>

          <button
            type="button"
            onClick={() => setActiveTab("report")}
            className={`flex flex-col items-center justify-center gap-0.5 text-[10px] font-semibold transition-colors ${
              activeTab === "report" ? "text-[#3FD0C4]" : "text-[#8C9DB0]"
            }`}
          >
            <FileText className="w-4 h-4" />
            <span>Report</span>
          </button>

          <button
            type="button"
            onClick={() => setActiveTab("rag")}
            className={`flex flex-col items-center justify-center gap-0.5 text-[10px] font-semibold transition-colors ${
              activeTab === "rag" ? "text-[#3FD0C4]" : "text-[#8C9DB0]"
            }`}
          >
            <BookOpen className="w-4 h-4" />
            <span>RAG</span>
          </button>
        </div>
      </nav>
    </div>
  );
}
