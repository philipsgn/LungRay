"use client";

import { KeyboardEvent, useEffect, useRef, useState } from "react";
import DiagnosisDashboard from "./components/DiagnosisDashboard";
import HeatmapViewer from "./components/HeatmapViewer";
import ViewportControlDock from "./components/ViewportControlDock";
import PacsHeader from "./components/PacsHeader";
import UploadDropzone from "./components/UploadDropzone";
import ClinicalRagAssistant from "./components/ClinicalRagAssistant";
import ClinicalReportPanel from "./components/ClinicalReportPanel";
import ScanHistoryDrawer from "./components/ScanHistoryDrawer";
import PlainSummaryCallout from "./components/PlainSummaryCallout";
import { usePacsController } from "./hooks/usePacsController";
import { useLocale } from "./lib/locale";
import { Monitor, BarChart3, FileText, BookOpen, ArrowRight, ShieldCheck, ShieldAlert, ArrowLeft, Play, X, PanelRightClose, PanelRightOpen, ChevronDown } from "lucide-react";

export default function Home() {
  const c = usePacsController();
  const { locale, tr } = useLocale();
  const [inspectorOpen, setInspectorOpen] = useState(true);
  const analyzeBtnRef = useRef<HTMLButtonElement | null>(null);
  const prevHasFileRef = useRef(Boolean(c.file));
  useEffect(() => {
    const hasFile = Boolean(c.file);
    if (!prevHasFileRef.current && hasFile) {
      analyzeBtnRef.current?.focus();
    }
    prevHasFileRef.current = hasFile;
  }, [c.file]);
  const explanationContext = {
    isExplaining: c.isExplaining || c.loading,
    canShowImpression: c.capabilities.canShowImpression,
    auditPass: c.explanationAuditPass,
    inLungRatio: c.inLungRatio,
    maskWarning: c.maskWarning,
    noActivation: c.noActivation,
  };
  const tabs = [
    { id: "viewport" as const, label: tr("Đọc phim", "Viewport"), detail: tr("Ảnh & công cụ", "Image & tools"), icon: Monitor },
    { id: "findings" as const, label: tr("Phát hiện", "Findings"), detail: tr("Điểm số & ngưỡng", "Scores & thresholds"), icon: BarChart3 },
    { id: "report" as const, label: tr("Báo cáo", "Report"), detail: tr("Bản nháp tham khảo", "Reference draft"), icon: FileText },
    { id: "rag" as const, label: tr("Tri thức", "Knowledge"), detail: tr("Nguồn & giải thích", "Sources & context"), icon: BookOpen },
  ];
  function onTabKey(event: KeyboardEvent<HTMLButtonElement>) {
    const index = tabs.findIndex(tab => tab.id === c.activeTab);
    let next = index;
    if (event.key === "ArrowRight") next = (index + 1) % tabs.length;
    else if (event.key === "ArrowLeft") next = (index + tabs.length - 1) % tabs.length;
    else if (event.key === "Home") next = 0;
    else if (event.key === "End") next = tabs.length - 1;
    else return;
    event.preventDefault(); c.chooseTab(tabs[next].id);
    document.getElementById(`tab-${tabs[next].id}`)?.focus();
  }
  const empty = (message: string) => <div className="pacs-empty"><Monitor aria-hidden="true" size={32}/><h2>{message}</h2><p>{tr("Chọn ảnh mẫu đã khử định danh và chạy phân tích để bắt đầu.", "Choose a deidentified sample and run analysis to begin.")}</p><button className="pacs-primary" onClick={() => c.chooseTab("viewport")}>{tr("Đến vùng đọc phim", "Go to viewport")} <ArrowRight size={15}/></button></div>;
  const statusPills = (
    <>
      <span role="note" className="pacs-pill-summary">
        <ShieldCheck size={13} aria-hidden="true"/>
        <span>{tr("Hỗ trợ nghiên cứu · Không tải dữ liệu người bệnh thực", "Research only · Do not upload real patient data")}</span>
      </span>
      <details className="pacs-pill-detail group">
        <summary className="pacs-pill-summary">
          <span>{tr("Chi tiết pháp lý", "Legal details")}</span>
          <ChevronDown size={12} aria-hidden="true" className="transition-transform group-open:rotate-180"/>
        </summary>
        <p className="pacs-pill-body">{tr("Công cụ hỗ trợ nghiên cứu, không phải thiết bị chẩn đoán và không bảo đảm ẩn danh tuyệt đối. Không tải dữ liệu người bệnh thực. Cần rà soát pháp lý theo quy định bảo vệ dữ liệu cá nhân hiện hành tại Việt Nam (Luật 91/2025/QH15, Nghị định 356/2025/NĐ-CP; trước đây là Nghị định 13/2023/NĐ-CP) trước khi dùng lâm sàng.", "Research support only; not a diagnostic device and not a guarantee of complete anonymization. Do not upload real patient data. Legal review under current Vietnamese personal data protection law (Law 91/2025/QH15, Decree 356/2025/ND-CP; formerly Decree 13/2023/ND-CP) is required prior to clinical use.")}</p>
      </details>
      {c.privacyState === "checking" && <span role="status" className="pacs-pill-summary is-checking"><ShieldCheck size={13} aria-hidden="true"/><span>{tr("Đang kiểm tra ẩn danh…", "Checking privacy…")}</span></span>}
      {c.privacyState === "clean" && c.privacySummary && <span role="status" data-testid="privacy-clean-banner" className="pacs-pill-summary is-clean"><ShieldCheck size={13} aria-hidden="true"/><span>{tr(`Ẩn danh OK · ${c.privacySummary.redacted_regions} vùng che`, `Privacy OK · ${c.privacySummary.redacted_regions} masked`)}</span></span>}
      {c.privacyState === "quarantined" && <span role="alert" data-testid="privacy-quarantine-card" className="pacs-pill-summary is-warn"><ShieldAlert size={13} aria-hidden="true"/><span>{tr("Đã tạm dừng phân tích để duyệt thủ công: không thể xác nhận ảnh đã sạch thông tin nhận dạng.", "Analysis stopped for manual review: identifying information could not be confirmed removed.")}</span></span>}
    </>
  );
  return <div className="pacs-shell">
    <PacsHeader selectedModel={c.selectedModel} onSelectModel={c.handleModelChange} availableModels={c.availableModels} modelLabels={c.modelLabels}
      failsafeEnabled={c.failsafeEnabled} onToggleFailsafe={c.handleToggleFailsafe} ttaEnabled={c.ttaEnabled} onToggleTta={c.setTtaEnabled}
      connected={c.connected} disabled={c.loading || c.isExplaining} historyCount={c.scanHistory.length} onOpenHistory={() => c.setHistoryOpen(true)}/>
    <ScanHistoryDrawer isOpen={c.historyOpen} onClose={() => c.setHistoryOpen(false)} items={c.scanHistory} activeId={c.activeHistoryId}
      onSelect={c.handleRestoreHistory} onDeleteItem={c.handleDeleteHistoryItem} onClear={c.handleClearHistory}/>
    <main className="pacs-workspace">
      {/* Slim Command Row: 4-Tab Bar + Legal Pills (empty) or Study Action Toolbar (loaded) */}
      <div className="pacs-command-bar">
        <nav className="pacs-tabs" role="tablist" aria-label={tr("Các bước đọc phim", "Workstation Tabs")}>
          {tabs.map((tab,index) => <button key={tab.id} type="button" role="tab" id={`tab-${tab.id}`} aria-controls={`panel-${tab.id}`} aria-selected={c.activeTab===tab.id}
            tabIndex={c.activeTab===tab.id ? 0 : -1} onKeyDown={onTabKey} onClick={()=>c.chooseTab(tab.id)} className={`pacs-tab ${c.activeTab===tab.id ? "is-active" : ""}`}>
            <span className="pacs-tab-number">0{index+1}</span><tab.icon aria-hidden="true" size={16}/><span><strong>{tab.label}</strong></span>
            {tab.id==="findings" && c.capabilities.caseSafe && <span className="pacs-count">{c.findingsCount}</span>}
          </button>)}
        </nav>
        {c.file ? (
          <UploadDropzone compactInline caseVersion={c.caseVersion.current} onFileSelect={c.handleFileSelect} disabled={c.loading} hasFile={true} activeFileName={c.displayStudyName}
            actionSlot={<div className="flex items-center gap-1.5">{c.activeTab==="viewport" && <button type="button" data-testid="toggle-inspector-sidebar" aria-expanded={inspectorOpen} title={tr("Ẩn/mở bảng bên", "Toggle side panel")} aria-label={tr("Ẩn/mở bảng bên", "Toggle side panel")} className="inline-flex h-8 w-8 items-center justify-center rounded-lg border border-[var(--line)] bg-[var(--panel-card)] text-[var(--muted)] transition hover:border-[var(--accent)]/50 hover:text-white active:scale-[0.96]" onClick={()=>setInspectorOpen(v=>!v)}>{inspectorOpen ? <PanelRightClose size={14} aria-hidden="true"/> : <PanelRightOpen size={14} aria-hidden="true"/>}</button>}{(c.loading || c.isExplaining) && <button type="button" title={tr("Hủy chờ", "Cancel request")} aria-label={tr("Hủy chờ", "Cancel request")} className="inline-flex h-8 w-8 items-center justify-center rounded-lg border border-[var(--line)] bg-[var(--panel-card)] text-[var(--muted)] hover:text-white active:scale-[0.96]" onClick={c.handleCancelAnalysis}><X size={14}/></button>}<button ref={analyzeBtnRef} type="button" className="inline-flex h-8 items-center gap-1.5 rounded-lg bg-[#0A7A74] hover:bg-[#086661] px-3 text-[11px] font-semibold text-white transition active:scale-[0.96] disabled:opacity-40 whitespace-nowrap" disabled={!c.file || c.loading || c.isExplaining || !c.availableModels.includes(c.selectedModel)} onClick={c.handleAnalyze}><Play size={12} aria-hidden="true"/>{c.privacyState === "checking" && c.loading ? tr("Kiểm tra…", "Checking…") : c.loading ? tr("Đang chạy…", "Running…") : tr("Phân tích", "Analyze")}</button></div>}/>
        ) : (
          <div className="pacs-inline-status">{statusPills}</div>
        )}
      </div>

      {/* Status Pill Strip (shown beneath toolbar only when a study is loaded) */}
      {c.file && <div className="pacs-status-strip">{statusPills}</div>}

      {!c.availableModels.includes(c.selectedModel) && <p role="status" className="pacs-warning">{tr("Mô hình của ca đã lưu hiện không khả dụng. Hãy chọn mô hình đang có để phân tích lại.", "This saved model is unavailable. Select an available model before reanalysis.")}</p>}
      {c.historyStorageIssue && <p role="status" className="pacs-warning">{tr("Không thể cập nhật lịch sử cục bộ. Phiên hiện tại vẫn dùng được; kiểm tra lại sau khi tải lại trang.", "Local history could not be updated. This session remains usable; verify after reload.")}</p>}
      {c.error && <div role="alert" className="pacs-warning">{c.error}</div>}
      {c.prediction && c.reasonText && !c.loading && !c.isExplaining && <div role="status" data-testid="report-policy-warning" className="pacs-warning"><ShieldAlert size={16}/><span>{c.reasonText}</span></div>}
      <section id="panel-viewport" role="tabpanel" aria-labelledby="tab-viewport" tabIndex={0} hidden={c.activeTab!=="viewport"} key={`viewport-${c.caseVersion.current}`}>
        {!c.file ? (
          <div className="pacs-stage-enter">
            <UploadDropzone onFileSelect={c.handleFileSelect} disabled={c.loading} hasFile={false} activeFileName={c.displayStudyName}/>
          </div>
        ) : (
          <div className="pacs-section-stack pacs-stage-enter">
            {c.prediction && <PlainSummaryCallout tab="viewport" prediction={c.prediction} locale={locale} selectedDiseaseName={c.selectedDiseaseName} {...explanationContext} />}
            <div className={`pacs-reading-grid ${inspectorOpen ? "" : "is-focus"}`}>
              <HeatmapViewer key={c.previewUrl} isUnavailable={c.prediction?.inference_source==="unavailable"} original={c.previewUrl} heatmap={c.heatmapUrl} heatmapHasAlpha={c.heatmapHasAlpha}
                contour={c.contourUrl} contourHasAlpha={c.contourHasAlpha} alpha={c.alpha} diseaseName={c.selectedDiseaseName} isGrounded={c.clinicalGrounding && c.explanationAuditPass === true}
                inLungRatio={c.maskWarning ? null : c.inLungRatio} isExplaining={c.isExplaining || c.loading} isRejected={Boolean(c.prediction && !c.capabilities.caseSafe)}
                viewMode={c.viewMode} onViewModeChange={c.setViewMode} splitView={c.splitView} onSplitViewChange={c.setSplitView} inverted={c.inverted} zoom={c.zoom}
                brightness={c.brightness} contrast={c.contrast} ctrActive={c.ctrActive} onCtrToggle={()=>c.setCtrActive(v=>!v)} resetSignal={c.resetSignal} onResetViewport={c.handleResetViewport}/>
              <div hidden={!inspectorOpen}><ViewportControlDock hasFile={Boolean(c.file)} prediction={c.prediction} loading={c.loading} isExplaining={c.isExplaining} findingsCount={c.findingsCount}
                selectedHead={c.selectedHead} selectedClass={c.selectedClass} selectedDiseaseName={c.selectedDiseaseName} onSelectPathology={c.handleSelectPathology}
                alpha={c.alpha} onAlphaChange={c.setAlpha} clinicalGrounding={c.clinicalGrounding} onToggleGrounding={c.handleToggleGrounding} viewMode={c.viewMode} onViewModeChange={c.setViewMode}
                splitView={c.splitView} onSplitViewChange={c.setSplitView} wlPreset={c.wlPreset} onWlPresetChange={c.handleWlPresetChange} brightness={c.brightness} onBrightnessChange={c.setBrightness}
                contrast={c.contrast} onContrastChange={c.setContrast} inverted={c.inverted} onInvertedChange={c.setInverted} zoom={c.zoom} onZoomChange={c.setZoom}
                ctrActive={c.ctrActive} onCtrToggle={()=>c.setCtrActive(v=>!v)} onResetViewport={c.handleResetViewport} maskWarning={c.maskWarning} inLungRatio={c.inLungRatio} noActivation={c.noActivation}/></div>
            </div>
          </div>
        )}
      </section>
      <section id="panel-findings" role="tabpanel" aria-labelledby="tab-findings" tabIndex={0} hidden={c.activeTab!=="findings"} key={`findings-${c.caseVersion.current}`}>
        {c.visitedTabs.includes("findings") && <><DiagnosisDashboard prediction={c.prediction} auditRatio={c.inLungRatio} auditPass={c.explanationAuditPass} selectedHead={c.selectedHead}
          selectedClass={c.selectedClass} onSelectPathology={c.handleSelectPathology} onNavigateToScan={()=>c.chooseTab("viewport")} onBypassFailsafe={()=>c.handleToggleFailsafe(false)} isExplaining={c.isExplaining || c.loading}/>
          {c.prediction && <div className="pacs-panel-footer"><button className="pacs-quiet" onClick={()=>c.chooseTab("viewport")}><ArrowLeft size={15}/>{tr("Về ảnh", "Back to image")}</button><button className="pacs-primary" onClick={()=>c.chooseTab("report")}>{tr("Xem bản báo cáo", "Review report")}<ArrowRight size={15}/></button></div>}</>}
      </section>
      <section id="panel-report" role="tabpanel" aria-labelledby="tab-report" tabIndex={0} hidden={c.activeTab!=="report"}>
        {c.prediction ? <ClinicalReportPanel prediction={c.prediction} filename={c.displayStudyName ?? ""} selectedModel={c.selectedModel} previewUrl={c.previewUrl} heatmapUrl={c.heatmapUrl}
          heatmapHasAlpha={c.heatmapHasAlpha} alpha={c.alpha} targetDiseaseName={c.selectedDiseaseName} inLungRatio={c.inLungRatio} maskWarning={c.maskWarning} isExplaining={c.isExplaining || c.loading}
          customImpression={c.customImpression} onImpressionChange={c.handleImpressionChange} signedOffAt={c.signedOffAt} reportRevision={c.reportRevision}
          canSignOff={c.capabilities.canSignOff} canExport={c.capabilities.canExport} withheldReason={c.reasonText} onSignOff={c.handleSignOffReport} onReopenReview={c.handleReopenReview} onOpenRag={()=>c.chooseTab("rag")}/> : empty(tr("Chưa có báo cáo", "No report yet"))}
      </section>
      <section id="panel-rag" role="tabpanel" aria-labelledby="tab-rag" tabIndex={0} hidden={c.activeTab!=="rag"} key={`rag-${c.caseVersion.current}`}>
        {c.visitedTabs.includes("rag") && (c.prediction ? <div className="pacs-section-stack pacs-stage-enter"><PlainSummaryCallout tab="rag" prediction={c.prediction} locale={locale} selectedDiseaseName={c.selectedDiseaseName} {...explanationContext} /><ClinicalRagAssistant prediction={c.prediction} ratio={c.inLungRatio}/></div> : empty(tr("Chưa có ngữ cảnh ca", "No study context yet")))}
      </section>
      <footer className="pacs-workspace-footer"><span>LUNGRAY / RESEARCH WORKSTATION</span><span>{tr("Lịch sử lưu trên trình duyệt · Bản duyệt demo cục bộ", "Browser-local history · Local demo review only")}</span></footer>
    </main>
  </div>;
}
