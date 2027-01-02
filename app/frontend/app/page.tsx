"use client";

import { KeyboardEvent } from "react";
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
import { Monitor, BarChart3, FileText, BookOpen, ArrowRight, ShieldCheck, ShieldAlert, ArrowLeft } from "lucide-react";

export default function Home() {
  const c = usePacsController();
  const { locale, tr } = useLocale();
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
  return <div className="pacs-shell">
    <PacsHeader selectedModel={c.selectedModel} onSelectModel={c.handleModelChange} availableModels={c.availableModels} modelLabels={c.modelLabels}
      failsafeEnabled={c.failsafeEnabled} onToggleFailsafe={c.handleToggleFailsafe} ttaEnabled={c.ttaEnabled} onToggleTta={c.setTtaEnabled}
      connected={c.connected} disabled={c.loading || c.isExplaining} historyCount={c.scanHistory.length} onOpenHistory={() => c.setHistoryOpen(true)}/>
    <ScanHistoryDrawer isOpen={c.historyOpen} onClose={() => c.setHistoryOpen(false)} items={c.scanHistory} activeId={c.activeHistoryId}
      onSelect={c.handleRestoreHistory} onDeleteItem={c.handleDeleteHistoryItem} onClear={c.handleClearHistory}/>
    <main className="pacs-workspace">
      <div className="pacs-workspace-heading">
        <div><p className="pacs-eyebrow">LUNGRAY WORKSPACE <span>/</span> {tr("BẢN DEMO B2B", "B2B DEMONSTRATION")}</p><h1>{tr("Không gian đọc phim", "Imaging workspace")}</h1><p className="pacs-subtitle">{tr("Ảnh, kết quả và bằng chứng trong cùng một luồng làm việc.", "Images, results and evidence in one connected workflow.")}</p></div>
        <div className="pacs-case-chip"><span className="pacs-status-dot"/><div><small>{tr("CA HIỆN TẠI", "CURRENT STUDY")}</small><strong title={c.displayStudyName}>{c.displayStudyName ?? tr("Chưa có ảnh", "No scan loaded")}</strong></div></div>
      </div>
      <div className="pacs-demo-note" role="note"><ShieldCheck size={16} aria-hidden="true"/><span>{tr("Công cụ hỗ trợ nghiên cứu, không phải thiết bị chẩn đoán và không bảo đảm ẩn danh tuyệt đối. Không tải dữ liệu người bệnh thực. Cần rà soát pháp lý theo quy định bảo vệ dữ liệu cá nhân hiện hành tại Việt Nam (Luật 91/2025/QH15, Nghị định 356/2025/NĐ-CP; trước đây là Nghị định 13/2023/NĐ-CP) trước khi dùng lâm sàng.", "Research support only; not a diagnostic device and not a guarantee of complete anonymization. Do not upload real patient data. Legal review under current Vietnamese personal data protection law (Law 91/2025/QH15, Decree 356/2025/ND-CP; formerly Decree 13/2023/ND-CP) is required prior to clinical use.")}</span></div>
      {c.privacyState === "checking" && <div role="status" className="pacs-demo-note"><ShieldCheck size={16} aria-hidden="true"/><span>{tr("Đang kiểm tra và ẩn danh hình ảnh trước khi phân tích…", "Checking and anonymizing image before analysis…")}</span></div>}
      {c.privacyState === "clean" && c.privacySummary && <div role="status" data-testid="privacy-clean-banner" className="pacs-demo-note"><ShieldCheck size={16} aria-hidden="true"/><span>{tr(`Đã xác minh ẩn danh (${c.privacySummary.pseudonym_id} · đã che ${c.privacySummary.redacted_regions} vùng chữ).`, `Privacy check cleared (${c.privacySummary.pseudonym_id} · ${c.privacySummary.redacted_regions} region(s) masked).`)}</span></div>}
      {c.privacyState === "quarantined" && <div role="alert" data-testid="privacy-quarantine-card" className="pacs-warning"><ShieldAlert size={16} aria-hidden="true"/><span>{tr("Đã tạm dừng phân tích để duyệt thủ công: không thể xác nhận ảnh đã sạch thông tin nhận dạng.", "Analysis stopped for manual review: identifying information could not be confirmed removed.")}</span></div>}
      {!c.availableModels.includes(c.selectedModel) && <p role="status" className="pacs-warning">{tr("Mô hình của ca đã lưu hiện không khả dụng. Hãy chọn mô hình đang có để phân tích lại.", "This saved model is unavailable. Select an available model before reanalysis.")}</p>}
      {c.historyStorageIssue && <p role="status" className="pacs-warning">{tr("Không thể cập nhật lịch sử cục bộ. Phiên hiện tại vẫn dùng được; kiểm tra lại sau khi tải lại trang.", "Local history could not be updated. This session remains usable; verify after reload.")}</p>}
      <nav className="pacs-tabs" role="tablist" aria-label={tr("Các bước đọc phim", "Workstation Tabs")}>
        {tabs.map((tab,index) => <button key={tab.id} type="button" role="tab" id={`tab-${tab.id}`} aria-controls={`panel-${tab.id}`} aria-selected={c.activeTab===tab.id}
          tabIndex={c.activeTab===tab.id ? 0 : -1} onKeyDown={onTabKey} onClick={()=>c.chooseTab(tab.id)} className={`pacs-tab ${c.activeTab===tab.id ? "is-active" : ""}`}>
          <span className="pacs-tab-number">0{index+1}</span><tab.icon aria-hidden="true" size={18}/><span><strong>{tab.label}</strong><small>{tab.detail}</small></span>
          {tab.id==="findings" && c.capabilities.caseSafe && <span className="pacs-count">{c.findingsCount}</span>}
        </button>)}
      </nav>
      {c.error && <div role="alert" className="pacs-warning">{c.error}</div>}
      {c.prediction && c.reasonText && !c.loading && !c.isExplaining && <div role="status" data-testid="report-policy-warning" className="pacs-warning"><ShieldAlert size={16}/><span>{c.reasonText}</span></div>}
      <section id="panel-viewport" role="tabpanel" aria-labelledby="tab-viewport" tabIndex={0} hidden={c.activeTab!=="viewport"} key={`viewport-${c.caseVersion.current}`}>
        <div className="pacs-section-stack">
          <UploadDropzone onFileSelect={c.handleFileSelect} disabled={c.loading} hasFile={Boolean(c.file)} activeFileName={c.displayStudyName}
            actionSlot={<div className="flex gap-2">{(c.loading || c.isExplaining) && <button type="button" className="pacs-quiet" onClick={c.handleCancelAnalysis}>{tr("Hủy chờ", "Cancel request")}</button>}<button type="button" className="pacs-primary" disabled={!c.file || c.loading || c.isExplaining || !c.availableModels.includes(c.selectedModel)} onClick={c.handleAnalyze}>{c.privacyState === "checking" && c.loading ? tr("Đang kiểm tra ẩn danh…", "Checking privacy…") : c.loading ? tr("Đang phân tích…", "Analyzing…") : tr("Chạy phân tích AI", "Run AI Analysis")}<ArrowRight size={16}/></button></div>}/>
          {c.prediction && <PlainSummaryCallout tab="viewport" prediction={c.prediction} locale={locale} selectedDiseaseName={c.selectedDiseaseName} {...explanationContext} />}
          <div className="pacs-reading-grid">
            <HeatmapViewer key={c.previewUrl} isUnavailable={c.prediction?.inference_source==="unavailable"} original={c.previewUrl} heatmap={c.heatmapUrl} heatmapHasAlpha={c.heatmapHasAlpha}
              contour={c.contourUrl} contourHasAlpha={c.contourHasAlpha} alpha={c.alpha} diseaseName={c.selectedDiseaseName} isGrounded={c.clinicalGrounding && c.explanationAuditPass === true}
              inLungRatio={c.maskWarning ? null : c.inLungRatio} isExplaining={c.isExplaining || c.loading} isRejected={Boolean(c.prediction && !c.capabilities.caseSafe)}
              viewMode={c.viewMode} onViewModeChange={c.setViewMode} splitView={c.splitView} onSplitViewChange={c.setSplitView} inverted={c.inverted} zoom={c.zoom}
              brightness={c.brightness} contrast={c.contrast} ctrActive={c.ctrActive} onCtrToggle={()=>c.setCtrActive(v=>!v)} resetSignal={c.resetSignal} onResetViewport={c.handleResetViewport}/>
            <ViewportControlDock hasFile={Boolean(c.file)} prediction={c.prediction} loading={c.loading} isExplaining={c.isExplaining} findingsCount={c.findingsCount}
              selectedHead={c.selectedHead} selectedClass={c.selectedClass} selectedDiseaseName={c.selectedDiseaseName} onSelectPathology={c.handleSelectPathology}
              alpha={c.alpha} onAlphaChange={c.setAlpha} clinicalGrounding={c.clinicalGrounding} onToggleGrounding={c.handleToggleGrounding} viewMode={c.viewMode} onViewModeChange={c.setViewMode}
              splitView={c.splitView} onSplitViewChange={c.setSplitView} wlPreset={c.wlPreset} onWlPresetChange={c.handleWlPresetChange} brightness={c.brightness} onBrightnessChange={c.setBrightness}
              contrast={c.contrast} onContrastChange={c.setContrast} inverted={c.inverted} onInvertedChange={c.setInverted} zoom={c.zoom} onZoomChange={c.setZoom}
              ctrActive={c.ctrActive} onCtrToggle={()=>c.setCtrActive(v=>!v)} onResetViewport={c.handleResetViewport} maskWarning={c.maskWarning} inLungRatio={c.inLungRatio} noActivation={c.noActivation}/>
          </div>
        </div>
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
        {c.visitedTabs.includes("rag") && (c.prediction ? <div className="pacs-section-stack"><div className="pacs-panel-heading"><div><p className="pacs-eyebrow">{tr("TÀI LIỆU THAM KHẢO", "GROUNDED REFERENCES")}</p><h2>{tr("Tri thức theo ca, có dẫn nguồn", "Case-grounded knowledge")}</h2><p>{tr("Tài liệu tham khảo giữ nguyên ngôn ngữ nguồn. Không phải kết luận chẩn đoán.", "Source extracts retain their original language. References do not establish a diagnosis.")}</p></div></div><PlainSummaryCallout tab="rag" prediction={c.prediction} locale={locale} selectedDiseaseName={c.selectedDiseaseName} {...explanationContext} /><ClinicalRagAssistant prediction={c.prediction} ratio={c.inLungRatio}/></div> : empty(tr("Chưa có ngữ cảnh ca", "No study context yet")))}
      </section>
      <footer className="pacs-workspace-footer"><span>LUNGRAY / RESEARCH WORKSTATION</span><span>{tr("Lịch sử lưu trên trình duyệt · Bản duyệt demo cục bộ", "Browser-local history · Local demo review only")}</span></footer>
    </main>
  </div>;
}
