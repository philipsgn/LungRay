"use client";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { NIH_14_DISEASES, NIH_THRESHOLDS } from "../components/DiagnosisDashboard";
import { ViewMode, WL_PRESETS, WindowPreset } from "../components/ViewportControlDock";
import { ScanHistoryItem } from "../components/ScanHistoryDrawer";
import { ApiError, checkBackendHealth, explainImage, getModels, isDicomUpload, predictImage } from "../lib/api";
import { pacsPrediction, pacsHistoryItem, availableModelIds, countDetectedFindings, selectExplanationTarget } from "../lib/pacsUtils";
import { clearHistoryDb, deleteHistoryItemFromDb, loadHistoryFromDb, saveHistoryItemToDb, releaseHistoryPreviews, createScanPreview, patchScanHistory } from "../lib/scanHistoryDb";
import { AuditResponse, PredictionResponse, PrivacySummary } from "../types";
import { useLocale } from "../lib/locale";
import { deriveCaseCapabilities, hasCurrentReview } from "../lib/casePolicy";
export type TabScreen = "viewport" | "findings" | "report" | "rag";
export type PrivacyUiState = "idle" | "selected" | "checking" | "clean" | "quarantined" | "unavailable";

function base64PngToFile(base64: string, filename: string): File {
  const binary = atob(base64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) bytes[i] = binary.charCodeAt(i);
  return new File([bytes], filename, { type: "image/png" });
}
export function usePacsController() {
  const { tr } = useLocale();
  const analysisRequest = useRef<AbortController | null>(null);
  const explanationRequest = useRef<AbortController | null>(null);
  const [reportRevision, setReportRevision] = useState(0);
  const revisionRef = useRef(0);
  const [signedRevision, setSignedRevision] = useState<number | null>(null);
  const [visitedTabs, setVisitedTabs] = useState<TabScreen[]>(["viewport"]);
  const cancelRequests = useCallback(() => { analysisRequest.current?.abort(); explanationRequest.current?.abort(); }, []);
  const resetPanels = () => { setVisitedTabs(["viewport"]); setActiveTab("viewport"); };
  const reviseReport = (persist = true) => {
    const next = ++revisionRef.current;
    setReportRevision(next); setSignedRevision(null); setSignedOffAt(null);
    const id = activeHistoryRef.current;
    if (id && persist) updateHistory(id, { reportRevision: next, signedRevision: null, signedOffAt: null });
    return next;
  };
  // 4-Tab Core Clinical Navigation State
  const [activeTab, setActiveTab] = useState<TabScreen>("viewport");
  const [modelLabels, setModelLabels] = useState<Record<string, string>>({});
  const [availableModels, setAvailableModels] = useState<string[]>(["standard"]);
  const [selectedModel, setSelectedModel] = useState<string>("standard");
  const userSelectedModelRef = useRef(false);
  const [ttaEnabled, setTtaEnabled] = useState(true);
  const [failsafeEnabled, setFailsafeEnabled] = useState<boolean>(true);

  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [privacyState, setPrivacyState] = useState<PrivacyUiState>("idle");
  const [privacySummary, setPrivacySummary] = useState<PrivacySummary | null>(null);
  const privacyReceiptRef = useRef<string | null>(null);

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
    setViewMode("both");
    setAlpha(45);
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
      else replaceHistory(items.map(pacsHistoryItem));
    });
    return () => { active = false; };
  }, [replaceHistory]);
  useEffect(() => () => {
    cancelRequests();
    caseVersion.current += 1;
    explanationVersion.current += 1;
    releaseHistoryPreviews(historyRef.current);
  }, [cancelRequests]);
  // Active image owns its own URL, independent of history thumbnails. Never preview raw DICOM.
  useEffect(() => {
    if (!file || isDicomUpload(file)) { setPreviewUrl(null); return; }
    const url = createScanPreview(file);
    setPreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  // Initial Backend Health Probe (with cold-wake retry for serverless HF Space)
  useEffect(() => {
    let active = true;
    const request = new AbortController();
    let retryTimer: ReturnType<typeof setTimeout> | null = null;
    const probe = (allowRetry: boolean) => {
      checkBackendHealth(request.signal)
        .then(async () => {
          if (!active) return;
          setConnected(true);
          try {
            const models = await getModels(request.signal);
            if (active) {
              const ids = availableModelIds(models);
              setAvailableModels(ids);
              if (!userSelectedModelRef.current && !activeHistoryRef.current && !analysisRequest.current && ids.includes("unified_convnext_v5_fpn64")) {
                setSelectedModel("unified_convnext_v5_fpn64");
              }
              setModelLabels(Object.fromEntries(models.filter(model => model && typeof model === "object" && model.id !== "standard" && typeof model.name === "string").map(model => [model.id, model.name])));
            }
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
      request.abort();
      if (retryTimer) clearTimeout(retryTimer);
    };
  }, []);

  // Positive findings count across all panels (Single Source of Truth with Backend thresholds)
  const findingsCount = useMemo(
    () => countDetectedFindings(prediction, NIH_THRESHOLDS),
    [prediction]
  );

  const capabilities = deriveCaseCapabilities({ prediction, busy: loading || isExplaining,
    inLungRatio, auditPass: explanationAuditPass, maskWarning, noActivation });
  const reasonText = capabilities.reason === null ? null : ({
    no_case: tr("Chưa có ca phân tích.", "No analyzed study."),
    busy: tr("Đang phân tích hoặc tạo bản đồ kích hoạt.", "Analysis or explanation is still running."),
    unsafe: tr("Dữ liệu bị từ chối hoặc chưa được xác nhận an toàn.", "Input is rejected or its safety is unknown."),
    backend_withheld: tr("Hàng rào an toàn đang tạm giữ kết luận AI.", "The backend safety policy withheld the AI conclusion."),
    unverified_xai: tr("Giải thích giải phẫu chưa được xác thực; khóa duyệt và xuất kết luận AI.", "Anatomical explanation is unverified; AI review and export are locked."),
    low_energy: tr("Năng lượng kích hoạt trong phổi dưới 80%; tạm giữ kết luận AI.", "In-lung activation is below 80%; the AI conclusion is withheld."),
  })[capabilities.reason];
  const handleImpressionChange = (value: string) => {
    reviseReport(); setCustomImpression(value);
    if (activeHistoryRef.current) updateHistory(activeHistoryRef.current, { customImpression: value });
  };
  const chooseTab = (tab: TabScreen) => { setActiveTab(tab); setVisitedTabs(tabs => tabs.includes(tab) ? tabs : [...tabs, tab]); };

  const fetchExplanation = async (
    currentFile: File,
    head: string,
    classIdx: number,
    diseaseName: string,
    grounding: boolean,
    modelName: string = selectedModel,
    studyIdOverride?: string | null
  ) => {
    if (!availableModels.includes(modelName)) {
      setError("Mô hình không khả dụng. Hãy đổi mô hình trong cài đặt phân tích. / Model unavailable. Select another model in Analysis Settings.");
      return;
    }
    explanationRequest.current?.abort();
    const request = new AbortController();
    explanationRequest.current = request;
    reviseReport(false);
    const currentCase = caseVersion.current;
    const historyId = activeHistoryRef.current;
    const currentExplanation = ++explanationVersion.current;
    lastExplanation.current = { file: currentFile, head, classIdx, diseaseName, grounding, modelName };
    // Invalidate the previous map and its audit before a retry can fail or be canceled.
    setSelectedHead(head);
    setSelectedClass(classIdx);
    setSelectedDiseaseName(diseaseName);
    setClinicalGrounding(grounding);
    if (historyId) updateHistory(historyId, {
      selectedHead: head, selectedClass: classIdx, selectedDiseaseName: diseaseName, clinicalGrounding: grounding,
      reportRevision: revisionRef.current, signedRevision: null, signedOffAt: null,
      heatmapUrl: null, contourUrl: null, inLungRatio: null, auditPass: null, noActivation: false, maskWarning: "",
    });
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
        modelName,
        request.signal,
        studyIdOverride === undefined ? prediction?.study_id : studyIdOverride,
        privacyReceiptRef.current
      );
      if (request.signal.aborted || currentCase !== caseVersion.current || currentExplanation !== explanationVersion.current) return;
      const proxy = modelName === "ensemble" && explainResult.active_model === "wsol";
      if (explainResult.inference_source === "unavailable" || explainResult.target_head !== head
          || (explainResult.active_model && explainResult.active_model !== modelName && !proxy)
          || (explainResult.target_disease_name && explainResult.target_disease_name !== diseaseName)
          || explainResult.target_class !== classIdx || !(explainResult.heatmap_rgba_base64 || explainResult.heatmap_base64)) {
        setError(tr("Không có bản đồ hợp lệ cho lựa chọn này.", "No valid explanation was returned for this selection."));
        return;
      }
      setHeatmapHasAlpha(Boolean(explainResult.heatmap_rgba_base64));
      setHeatmapUrl(`data:image/png;base64,${explainResult.heatmap_rgba_base64 || explainResult.heatmap_base64}`);
      setNoActivation(explainResult.heatmap_has_activation === false);
      setMaskWarning(explainResult.mask_warning ?? "");
      if (explainResult.contour_rgba_base64 || explainResult.contour_base64) {
        setContourHasAlpha(Boolean(explainResult.contour_rgba_base64));
        setContourUrl(`data:image/png;base64,${explainResult.contour_rgba_base64 || explainResult.contour_base64}`);
      } else {
        setContourUrl(null);
      }
      setInLungRatio(explainResult.in_lung_energy_ratio ?? null);
      setExplanationAuditPass(proxy ? null : explainResult.audit_pass ?? null);

      if (historyId) updateHistory(historyId, {
        heatmapUrl: `data:image/png;base64,${explainResult.heatmap_rgba_base64 || explainResult.heatmap_base64}`,
        heatmapHasAlpha: Boolean(explainResult.heatmap_rgba_base64),
        contourUrl: explainResult.contour_rgba_base64 || explainResult.contour_base64 ? `data:image/png;base64,${explainResult.contour_rgba_base64 || explainResult.contour_base64}` : null,
        contourHasAlpha: Boolean(explainResult.contour_rgba_base64),
        inLungRatio: explainResult.in_lung_energy_ratio ?? null,
        selectedHead: head, selectedClass: classIdx, selectedDiseaseName: diseaseName,
        clinicalGrounding: grounding, maskWarning: explainResult.mask_warning ?? "",
        auditPass: proxy ? null : explainResult.audit_pass ?? null, noActivation: explainResult.heatmap_has_activation === false,
        reportRevision: revisionRef.current, signedRevision: null, signedOffAt: null,
      });
    } catch (err) {
      if (request.signal.aborted || currentCase !== caseVersion.current || currentExplanation !== explanationVersion.current) return;
      if (err instanceof Error && err.name === "AbortError") {
        setError(tr("Đã hết thời gian tạo bản đồ. Vui lòng thử lại.", "Explanation timed out. Please retry."));
      } else if (err instanceof TypeError) {
        setConnected(false);
        setError(tr("Không thể kết nối dịch vụ phân tích.", "Unable to reach the analysis service."));
      } else {
        setError(tr("Không thể tạo bản đồ kích hoạt.", "Unable to generate the heatmap."));
      }
    } finally {
      if (currentCase === caseVersion.current && currentExplanation === explanationVersion.current) setIsExplaining(false);
    }
  };

  const handleFileSelect = (selectedFile: File) => {
    cancelRequests(); resetPanels(); reviseReport(false);
    caseVersion.current += 1;
    setLoading(false);
    setIsExplaining(false);
    handleResetViewport();
    setFile(selectedFile);
    setPrivacyState("selected");
    setPrivacySummary(null);
    privacyReceiptRef.current = null;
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
    cancelRequests(); resetPanels();
    revisionRef.current = item.reportRevision ?? 0;
    setReportRevision(revisionRef.current);
    const validReview = hasCurrentReview(item.reportRevision, item.signedRevision, item.signedOffAt);
    setSignedRevision(validReview ? item.signedRevision ?? null : null);
    caseVersion.current += 1;
    setLoading(false);
    setIsExplaining(false);
    selectHistory(item.id);
    handleResetViewport();
    setFile(item.file);
    setPrivacyState(item.prediction.privacy?.status === "CLEAN" ? "clean" : "idle");
    setPrivacySummary(item.prediction.privacy ?? null);
    privacyReceiptRef.current = null;
    setTtaEnabled(item.prediction.tta_enabled ?? true);
    lastExplanation.current = null;
    setAudit(null);
    userSelectedModelRef.current = true;
    setSelectedModel(item.prediction.active_model ?? item.modelName ?? "standard");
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
    setSignedOffAt(validReview ? item.signedOffAt : null);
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
    if (!capabilities.canSignOff || signedOffAt) return;
    const timestamp = new Date().toLocaleString("en-GB", { hour12: false });
    setSignedOffAt(timestamp);
    setSignedRevision(revisionRef.current);
    if (activeHistoryRef.current) updateHistory(activeHistoryRef.current, { signedOffAt: timestamp, customImpression, reportRevision: revisionRef.current, signedRevision: revisionRef.current });
  };

  const handleReopenReview = () => { reviseReport(); };

  const handleCancelAnalysis = () => {
    cancelRequests(); caseVersion.current += 1; explanationVersion.current += 1;
    setLoading(false); setIsExplaining(false);
    setPrivacyState(prev => (prev === "checking" ? (file ? "selected" : "idle") : prev));
  };

  const displayStudyName = useMemo(() => {
    if (!file) return undefined;
    if (isDicomUpload(file)) return tr("Tệp DICOM · Chờ kiểm tra ẩn danh", "DICOM file · Pending privacy check");
    return privacySummary?.pseudonym_id ? `${privacySummary.pseudonym_id}.png` : file.name;
  }, [file, privacySummary, tr]);

  const handleAnalyze = async () => {
    if (!file) return;
    if (!availableModels.includes(selectedModel)) {
      setError("Mô hình không khả dụng. Hãy đổi mô hình trong cài đặt phân tích. / Model unavailable. Select another model in Analysis Settings.");
      return;
    }
    cancelRequests(); resetPanels(); reviseReport(false);
    const request = new AbortController(); analysisRequest.current = request;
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
    setPrivacySummary(null);
    privacyReceiptRef.current = null;
    setPrivacyState("checking");
    setLoading(true);

    try {
      await checkBackendHealth(request.signal);
      if (request.signal.aborted || currentCase !== caseVersion.current) return;
      setConnected(true);
    } catch {
      if (request.signal.aborted || currentCase !== caseVersion.current) return;
      setConnected(false);
      // Continue to the request; transport failure produces a blocked unavailable response.
    }

    if (request.signal.aborted || currentCase !== caseVersion.current) return;
    try {
      const rawResult = await predictImage(selectedFile, selectedModel, failsafeEnabled, ttaEnabled, request.signal);
      if (request.signal.aborted || currentCase !== caseVersion.current) return;
      const predResult = pacsPrediction(rawResult);
      if (predResult.inference_source !== "unavailable" && predResult.active_model && predResult.active_model !== selectedModel) {
        setError(tr("Mô hình trả kết quả khác với lựa chọn.", "The returned model does not match your selection."));
        return;
      }
      const sanitizedImpression = (predResult.report?.impression ?? "").replace(/<[^>]*>/g, "");
      if (rawResult.privacy?.status === "CLEAN" && rawResult.sanitized_image_base64) {
        const safeName = `${rawResult.privacy.pseudonym_id}.png`;
        const sanitizedFile = base64PngToFile(rawResult.sanitized_image_base64, safeName);
        privacyReceiptRef.current = rawResult.privacy_receipt ?? null;
        setPrivacySummary(rawResult.privacy);
        setPrivacyState("clean");
        // Strip heavy transient fields before saving prediction metadata to IndexedDB.
        const storedPrediction: PredictionResponse = {
          ...predResult,
          sanitized_image_base64: undefined,
          privacy_receipt: undefined,
        };
        setFile(sanitizedFile);
        setPrediction(storedPrediction);
        setCustomImpression(sanitizedImpression);
        setAudit(null);
        setLoading(false);
        setConnected(true);

        const target = selectExplanationTarget(storedPrediction, NIH_14_DISEASES, NIH_THRESHOLDS);
        const bestHead = target?.head ?? "head_a";
        const bestClass = target?.index ?? 0;
        const bestName = target?.name ?? "";
        const tbProb = storedPrediction.head_b_tb_screening?.tb_probability;
        let summaryLabel = target ? tr("Dưới ngưỡng", "Below thresholds") : tr("Thiếu điểm số", "Scores unavailable");
        let tone: ScanHistoryItem["tone"] = "clear";
        if (storedPrediction.safety?.decision !== "ACCEPT" || storedPrediction.safety.is_safe !== true) {
          summaryLabel = storedPrediction.safety?.decision === "REJECT" ? tr("Ảnh bị từ chối", "Input rejected") : tr("Chưa xác nhận an toàn", "Safety unverified");
          tone = "rejected";
        } else if (storedPrediction.head_b_tb_screening?.is_positive && Number.isFinite(tbProb) && tbProb >= 0 && tbProb <= 1) {
          summaryLabel = `${tr("Cảnh báo lao", "TB Alert")} ${(tbProb * 100).toFixed(0)}%`;
          tone = "critical";
        } else if (target?.positive) {
          summaryLabel = `${bestName.replace(/_/g, " ")} ${(target.score * 100).toFixed(0)}%`;
          tone = "alert";
        }
        const createdAt = Date.now();
        const historyId = `SCAN-${createdAt}-${globalThis.crypto?.randomUUID?.() ?? Math.random().toString(36).slice(2)}`;
        const newEntry: ScanHistoryItem = {
          id: historyId,
          createdAt, modelName: selectedModel, clinicalGrounding,
          customImpression: sanitizedImpression,
          maskWarning: "", auditPass: null, noActivation: false,
          filename: safeName,
          previewUrl: createScanPreview(sanitizedFile),
          analyzedAt: new Date().toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit" }),
          summaryLabel,
          tone,
          file: sanitizedFile,
          prediction: storedPrediction,
          heatmapUrl: null,
          heatmapHasAlpha: false,
          contourUrl: null,
          contourHasAlpha: false,
          inLungRatio: null,
          selectedHead: bestHead,
          selectedClass: bestClass,
          selectedDiseaseName: bestName,
          signedOffAt: null, reportRevision: revisionRef.current, signedRevision: null,
        };
        selectHistory(historyId);
        replaceHistory([newEntry, ...historyRef.current].slice(0, 20));
        persistHistory(newEntry);

        if (target && storedPrediction.safety?.decision === "ACCEPT" && storedPrediction.safety.is_safe === true) {
          await fetchExplanation(
            sanitizedFile,
            bestHead,
            bestClass,
            bestName,
            clinicalGrounding,
            selectedModel,
            storedPrediction.study_id ?? null
          );
        }
        return;
      }

      setPrediction(predResult);
      setCustomImpression(sanitizedImpression);
      setAudit(null);
      setLoading(false);

      if (predResult.inference_source === "unavailable") {
        setPrivacyState("unavailable");
        setConnected(false);
        setError(tr("Dịch vụ phân tích chưa sẵn sàng. Vui lòng thử lại.", "Analysis unavailable. Please retry."));
        return;
      }
      setConnected(true);
      setPrivacyState("idle");

      const target = selectExplanationTarget(predResult, NIH_14_DISEASES, NIH_THRESHOLDS);
      const bestHead = target?.head ?? "head_a";
      const bestClass = target?.index ?? 0;
      const bestName = target?.name ?? "";
      const tbProb = predResult.head_b_tb_screening?.tb_probability;

      // Compute concise real summary for History
      let summaryLabel = target ? tr("Dưới ngưỡng", "Below thresholds") : tr("Thiếu điểm số", "Scores unavailable");
      let tone: ScanHistoryItem["tone"] = "clear";
      if (predResult.safety?.decision !== "ACCEPT" || predResult.safety.is_safe !== true) {
        summaryLabel = predResult.safety?.decision === "REJECT" ? tr("Ảnh bị từ chối", "Input rejected") : tr("Chưa xác nhận an toàn", "Safety unverified");
        tone = "rejected";
      } else if (predResult.head_b_tb_screening?.is_positive && Number.isFinite(tbProb) && tbProb >= 0 && tbProb <= 1) {
        summaryLabel = `${tr("Cảnh báo lao", "TB Alert")} ${(tbProb * 100).toFixed(0)}%`;
        tone = "critical";
      } else if (target?.positive) {
        summaryLabel = `${bestName.replace(/_/g, " ")} ${(target.score * 100).toFixed(0)}%`;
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
        inLungRatio: null,
        selectedHead: bestHead,
        selectedClass: bestClass,
        selectedDiseaseName: bestName,
        signedOffAt: null, reportRevision: revisionRef.current, signedRevision: null,
      };
      selectHistory(historyId);
      replaceHistory([newEntry, ...historyRef.current].slice(0, 20));
      persistHistory(newEntry);

      if (target && predResult.safety?.decision === "ACCEPT" && predResult.safety.is_safe === true) {
        await fetchExplanation(
          selectedFile,
          bestHead,
          bestClass,
          bestName,
          clinicalGrounding,
          selectedModel,
          predResult.study_id ?? null
        );
      }
    } catch (err) {
      if (request.signal.aborted || currentCase !== caseVersion.current) return;
      if (err instanceof ApiError) {
        if (err.status === 422 || err.code === "PRIVACY_BLOCKED") {
          setPrivacyState("quarantined");
          setError(tr(
            "Không thể xác nhận ảnh đã được loại bỏ thông tin nhận dạng. Quá trình phân tích đã dừng để duyệt thủ công.",
            "Privacy verification could not be completed. Analysis has stopped for manual review."
          ));
        } else if (err.status === 413 || err.code === "UPLOAD_TOO_LARGE") {
          setPrivacyState("quarantined");
          setError(tr(
            "Tệp tải lên vượt quá dung lượng cho phép.",
            "The uploaded file exceeds the maximum allowed size."
          ));
        } else if (err.status === 415 || err.code === "UNSUPPORTED_FORMAT") {
          setPrivacyState("quarantined");
          setError(tr(
            "Định dạng ảnh chưa được hỗ trợ. Vui lòng chọn ảnh X-quang ngực 2D (.dcm, .png, .jpg hoặc .webp).",
            "Unsupported file format. Please select a 2D chest radiograph (.dcm, .png, .jpg, or .webp)."
          ));
        } else if (err.status === 503 || err.code === "PRIVACY_UNAVAILABLE") {
          setPrivacyState("unavailable");
          setError(tr(
            "Bước kiểm tra ẩn danh hiện tạm gián đoạn. Quá trình phân tích đã dừng.",
            "Privacy verification is temporarily unavailable. Analysis has stopped."
          ));
        } else {
          setPrivacyState("unavailable");
          setError(tr("Không thể phân tích ảnh. Hãy kiểm tra tệp và thử lại.", "Unable to analyze the radiograph. Check the file and retry."));
        }
      } else if (err instanceof Error && err.name === "AbortError") {
        setPrivacyState("selected");
        setError(tr("Đã hết thời gian phân tích. Vui lòng thử lại.", "Analysis timed out. Please retry."));
      } else {
        setPrivacyState("unavailable");
        setError(tr("Không thể phân tích ảnh. Hãy kiểm tra tệp và thử lại.", "Unable to analyze the radiograph. Check the file and retry."));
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
    if (!file || !prediction || !capabilities.caseSafe) return;
    await fetchExplanation(file, head, classIdx, diseaseName, clinicalGrounding);
  };

  const handleToggleGrounding = async (newGrounding: boolean) => {
    if (!file || !prediction) {
      setClinicalGrounding(newGrounding);
      return;
    }
    if (!capabilities.caseSafe) return;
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
    cancelRequests(); resetPanels(); reviseReport(false);
    caseVersion.current += 1;
    selectHistory(null);
    setLoading(false); setIsExplaining(false); setSignedOffAt(null);
    userSelectedModelRef.current = true;
    setSelectedModel(newModel);
    setError(null);
    lastExplanation.current = null;
    privacyReceiptRef.current = null;
    setPrivacySummary(null);
    setPrivacyState(file ? "selected" : "idle");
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
    cancelRequests(); resetPanels(); reviseReport(false);
    caseVersion.current += 1;
    selectHistory(null); setSignedOffAt(null);
    setError(null);
    lastExplanation.current = null;
    privacyReceiptRef.current = null;
    setPrivacySummary(null);
    setPrivacyState(file ? "selected" : "idle");
    setLoading(false); setIsExplaining(false);
    setFailsafeEnabled(enabled);
    setPrediction(null);
    setHeatmapUrl(null);
    setNoActivation(false);
    setMaskWarning("");
    setContourUrl(null);
    setInLungRatio(null);
    setExplanationAuditPass(null);
  };


  return { handleCancelAnalysis, modelLabels, handleReopenReview, activeTab, visitedTabs, chooseTab, file, displayStudyName, privacyState, privacySummary, prediction, audit, availableModels, selectedModel, ttaEnabled, setTtaEnabled, failsafeEnabled, connected, loading, isExplaining, error, setError, previewUrl, heatmapUrl, heatmapHasAlpha, contourUrl, contourHasAlpha, alpha, setAlpha, selectedHead, selectedClass, selectedDiseaseName, clinicalGrounding, inLungRatio, explanationAuditPass, noActivation, maskWarning, viewMode, setViewMode, splitView, setSplitView, inverted, setInverted, zoom, setZoom, wlPreset, brightness, setBrightness, contrast, setContrast, ctrActive, setCtrActive, resetSignal, findingsCount, scanHistory, activeHistoryId, historyOpen, setHistoryOpen, historyStorageIssue, customImpression, signedOffAt, signedRevision, reportRevision, capabilities, reasonText, handleFileSelect, handleRestoreHistory, handleDeleteHistoryItem, handleClearHistory, handleSignOffReport, handleImpressionChange, handleAnalyze, handleSelectPathology, handleToggleGrounding, handleModelChange, handleToggleFailsafe, handleWlPresetChange, handleResetViewport, caseVersion };
}
