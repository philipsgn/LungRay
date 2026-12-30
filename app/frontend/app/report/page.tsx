"use client";

import React, { useCallback, useEffect, useState } from "react";
import Link from "next/link";
import {
  ArrowLeft,
  BookOpen,
  Check,
  ChevronDown,
  ChevronUp,
  Copy,
  ExternalLink,
  Printer,
  ShieldAlert,
} from "lucide-react";
import { useLungRayLanguage } from "../lib/i18n";
import {
  BOOTSTRAP_LOC_DELTAS,
  CALIBRATION_TABLE,
  DEMO_CASES,
  LOC_PER_CLASS_TABLE,
  LOC_VARIANTS_TABLE,
  MANDATORY_DISCLOSURES,
  PAPER_COPY,
  PAPER_META,
  PATHOLOGY_APPENDIX,
  REFERENCES,
  SPLIT_TABLE,
  type PaperLang,
} from "./data/paperData";
import { Stage1ArchitectureDiagram, Stage2SafetyRagDiagram } from "./components/PaperDiagrams";
import { PaperFigureLightbox } from "./components/PaperFigureLightbox";

function PlainSummaryBox({ label, text }: { label: string; text: string }) {
  return (
    <div className="my-4 rounded-md border-l-4 border-[#0F766E] bg-[#F0FDFA] px-4 py-3 text-[14.5px] leading-relaxed text-[#0F172A]">
      <span className="inline-block text-[11px] font-bold uppercase tracking-wider text-[#0F766E] mr-2">
        {label}:
      </span>
      <span>{text}</span>
    </div>
  );
}

export default function ReportPage() {
  const [rawLang, setLang] = useLungRayLanguage();
  const lang: PaperLang = rawLang === "en" ? "en" : "vi";
  const copy = PAPER_COPY[lang];
  const [activeId, setActiveId] = useState<string>("abstract");
  const [copiedBib, setCopiedBib] = useState(false);
  const [appendixOpen, setAppendixOpen] = useState(false);
  const [mobileTocOpen, setMobileTocOpen] = useState(false);

  const handleCopyBib = useCallback(async () => {
    try {
      await navigator.clipboard.writeText(PAPER_META.bibtex);
      setCopiedBib(true);
      window.setTimeout(() => setCopiedBib(false), 2200);
    } catch {
      setCopiedBib(false);
    }
  }, []);

  useEffect(() => {
    const ids = copy.toc.map((t) => t.id);
    const observer = new IntersectionObserver(
      (entries) => {
        const visible = entries.filter((e) => e.isIntersecting);
        if (visible.length > 0) {
          visible.sort((a, b) => a.boundingClientRect.top - b.boundingClientRect.top);
          setActiveId(visible[0].target.id);
        }
      },
      { rootMargin: "-80px 0px -65% 0px", threshold: [0.05, 0.25] }
    );
    ids.forEach((id) => {
      const el = document.getElementById(id);
      if (el) observer.observe(el);
    });
    return () => observer.disconnect();
  }, [copy.toc]);

  return (
    <div className="min-h-screen bg-[#F8FAFC] text-[#0F172A] antialiased print:bg-white">
      {/* Sticky Academic Top Bar */}
      <header className="sticky top-0 z-40 h-13 bg-white/95 backdrop-blur-md border-b border-slate-300 print:hidden">
        <div className="max-w-[1320px] mx-auto h-full px-4 sm:px-6 flex items-center justify-between gap-3">
          <div className="flex items-center gap-3 min-w-0">
            <Link
              href="/"
              className="inline-flex items-center gap-1.5 text-xs font-semibold text-[#1E3A5F] hover:text-slate-950 whitespace-nowrap focus:outline-none focus-visible:ring-2 focus-visible:ring-[#1E3A5F] rounded px-1.5 py-1"
            >
              <ArrowLeft size={14} aria-hidden="true" />
              <span>{copy.buttons.backToPacs}</span>
            </Link>
            <span className="text-slate-300 hidden sm:inline" aria-hidden="true">|</span>
            <span className="text-[11px] font-mono uppercase tracking-wider text-slate-600 truncate hidden md:inline">
              {PAPER_META.monographTag}
            </span>
          </div>

          <div className="flex items-center gap-1.5 sm:gap-2 shrink-0">
            <button
              type="button"
              onClick={() => window.print()}
              aria-label={copy.buttons.printPdf}
              className="inline-flex items-center gap-1.5 rounded border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-100 hover:text-slate-950 transition cursor-pointer focus:outline-none focus-visible:ring-2 focus-visible:ring-[#1E3A5F]"
            >
              <Printer size={13} aria-hidden="true" />
              <span className="hidden sm:inline">{copy.buttons.printPdf}</span>
            </button>
            <button
              type="button"
              onClick={handleCopyBib}
              aria-label={copiedBib ? copy.buttons.copiedBib : copy.buttons.copyBib}
              className="inline-flex items-center gap-1.5 rounded border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-100 hover:text-slate-950 transition cursor-pointer focus:outline-none focus-visible:ring-2 focus-visible:ring-[#1E3A5F]"
            >
              {copiedBib ? <Check size={13} className="text-[#0F766E]" aria-hidden="true" /> : <Copy size={13} aria-hidden="true" />}
              <span className="hidden sm:inline">{copiedBib ? copy.buttons.copiedBib : copy.buttons.copyBib}</span>
            </button>
            <div
              role="group"
              aria-label="Language"
              className="inline-flex rounded border border-slate-300 bg-slate-50 p-0.5 font-mono text-[11px]"
            >
              {(["vi", "en"] as const).map((code) => (
                <button
                  key={code}
                  type="button"
                  aria-pressed={lang === code}
                  onClick={() => setLang(code)}
                  className={`px-2 py-1 rounded font-bold uppercase cursor-pointer transition ${
                    lang === code
                      ? "bg-[#1E3A5F] text-white"
                      : "text-slate-600 hover:text-slate-950"
                  }`}
                >
                  {code}
                </button>
              ))}
            </div>
          </div>
        </div>
      </header>

      {/* Mobile Collapsible TOC */}
      <div className="lg:hidden sticky top-13 z-30 bg-white border-b border-slate-200 px-4 py-2 print:hidden">
        <button
          type="button"
          onClick={() => setMobileTocOpen((v) => !v)}
          aria-expanded={mobileTocOpen}
          className="w-full flex items-center justify-between text-xs font-semibold text-slate-800 cursor-pointer"
        >
          <span className="inline-flex items-center gap-1.5">
            <BookOpen size={14} aria-hidden="true" />
            {copy.tocTitle}
          </span>
          {mobileTocOpen ? <ChevronUp size={15} /> : <ChevronDown size={15} />}
        </button>
        {mobileTocOpen && (
          <nav aria-label={copy.tocTitle} className="mt-2 pb-1 flex flex-wrap gap-1.5">
            {copy.toc.map((item) => (
              <a
                key={item.id}
                href={`#${item.id}`}
                onClick={() => setMobileTocOpen(false)}
                className={`text-xs px-2.5 py-1 rounded border transition ${
                  activeId === item.id
                    ? "border-[#1E3A5F] bg-[#1E3A5F] text-white font-semibold"
                    : "border-slate-300 bg-slate-50 text-slate-700"
                }`}
              >
                {item.label}
              </a>
            ))}
          </nav>
        )}
      </div>

      {/* Main Two-Column arXiv HTML5 Layout */}
      <div className="max-w-[1320px] mx-auto px-4 sm:px-6 py-8 sm:py-10 lg:grid lg:grid-cols-[235px_minmax(0,1fr)] lg:gap-10 items-start print:block print:p-0">
        {/* Sticky Left Table of Contents (arXiv HTML5 style) */}
        <aside className="hidden lg:block sticky top-20 print:hidden">
          <div className="rounded-md border border-slate-200 bg-white p-4">
            <p className="text-[11px] font-bold uppercase tracking-wider text-slate-500 mb-3 pb-2 border-b border-slate-200">
              {copy.tocTitle}
            </p>
            <nav aria-label={copy.tocTitle} className="flex flex-col gap-1">
              {copy.toc.map((item) => (
                <a
                  key={item.id}
                  href={`#${item.id}`}
                  aria-current={activeId === item.id ? "location" : undefined}
                  className={`text-[13px] leading-snug px-2.5 py-1.5 rounded border-l-2 transition ${
                    activeId === item.id
                      ? "border-[#1E3A5F] bg-[#E9EEF5] text-[#1E3A5F] font-semibold"
                      : "border-transparent text-slate-600 hover:text-slate-950 hover:bg-slate-50"
                  }`}
                >
                  {item.label}
                </a>
              ))}
            </nav>
            <div className="mt-4 pt-3 border-t border-slate-200 text-[11px] text-slate-500 space-y-1.5 font-mono">
              <p className="text-[#0F766E] font-semibold">
                {lang === "vi" ? PAPER_META.statusBadgeVi : PAPER_META.statusBadgeEn}
              </p>
              <a
                href={PAPER_META.codeUrl}
                target="_blank"
                rel="noreferrer"
                className="inline-flex items-center gap-1 text-[#1E3A5F] hover:underline"
              >
                GitHub <ExternalLink size={11} aria-hidden="true" />
              </a>
            </div>
          </div>
        </aside>

        {/* Central White Paper Sheet */}
        <article className="bg-white border border-slate-200 rounded-md shadow-xs px-5 py-8 sm:px-12 sm:py-12 print:border-0 print:shadow-none print:p-0">
          {/* Paper Title Block */}
          <header className="text-center pb-8 border-b border-slate-300">
            <p className="font-mono text-[11px] uppercase tracking-[0.14em] text-[#B45309] font-semibold mb-3">
              {PAPER_META.monographTag} &bull; {lang === "vi" ? PAPER_META.dateVi : PAPER_META.dateEn}
            </p>
            <h1
              className="text-2xl sm:text-[32px] leading-[1.24] font-bold text-[#0F172A] max-w-4xl mx-auto"
              style={{ fontFamily: "Georgia, 'Times New Roman', serif" }}
            >
              {copy.title}
            </h1>
            <p className="mt-3 text-sm sm:text-base text-slate-600 max-w-3xl mx-auto">
              {copy.subtitle}
            </p>
            <p className="mt-4 text-sm font-medium text-slate-800">{PAPER_META.authors}</p>
            <p className="mt-1 text-xs text-slate-500">{PAPER_META.affiliation}</p>
            <div className="mt-5 flex flex-wrap justify-center gap-2 text-[11px] font-mono">
              <span className="rounded-full bg-[#E9EEF5] text-[#1E3A5F] border border-[#CBD5E1] px-3 py-1 font-semibold">
                {lang === "vi" ? PAPER_META.statusBadgeVi : PAPER_META.statusBadgeEn}
              </span>
              <span className="rounded-full bg-slate-100 text-slate-700 border border-slate-300 px-3 py-1">
                v5 SHA-256: {PAPER_META.checkpointSha.slice(0, 12)}…
              </span>
              <a
                href={PAPER_META.liveDemoUrl}
                target="_blank"
                rel="noreferrer"
                className="rounded-full bg-white text-[#1E3A5F] border border-[#1E3A5F] px-3 py-1 hover:bg-[#E9EEF5] transition inline-flex items-center gap-1"
              >
                Live Demo <ExternalLink size={11} aria-hidden="true" />
              </a>
            </div>
          </header>

          {/* Abstract */}
          <section id="abstract" className="my-8 scroll-mt-20 max-w-[72ch] mx-auto">
            <h2
              className="text-center text-sm font-bold uppercase tracking-[0.14em] text-[#1E3A5F] mb-3"
              style={{ fontFamily: "Georgia, 'Times New Roman', serif" }}
            >
              {copy.abstractTitle}
            </h2>
            <p className="text-[15px] leading-[1.72] text-slate-800 text-justify font-serif">
              {copy.abstractBody}
            </p>
            <PlainSummaryBox label={copy.plainLabel} text={copy.abstractPlain} />

            {/* Compact Headline Metric Strip */}
            <div className="mt-6 grid grid-cols-2 sm:grid-cols-4 gap-3 text-center">
              {[
                { k: "Pair-Weighted Box-IoU", v: "0.3945", sub: "+18.9% vs NB16 (0.3318)" },
                { k: "Macro-6 Box-IoU", v: "0.3290", sub: "NB18-B (per-class α)" },
                { k: "NIH-14 / VinDr Maj.", v: "0.8276 / 0.9825", sub: "Macro AUROC (unchanged)" },
                { k: "15-Bin ECE Reduction", v: "−44% to −69%", sub: "Platt-L2 (λ = 0.05)" },
              ].map((m) => (
                <div key={m.k} className="rounded border border-slate-200 bg-slate-50 px-3 py-3">
                  <div className="text-[17px] font-bold text-[#1E3A5F] font-serif">{m.v}</div>
                  <div className="text-[11px] font-semibold text-slate-800 mt-0.5">{m.k}</div>
                  <div className="text-[10.5px] text-slate-500 mt-0.5">{m.sub}</div>
                </div>
              ))}
            </div>
          </section>

          {/* Section 1 */}
          <section id="sec-1" className="pt-8 border-t border-slate-200 scroll-mt-20">
            <h2
              className="text-xl sm:text-2xl font-bold text-[#0F172A] mb-2"
              style={{ fontFamily: "Georgia, 'Times New Roman', serif" }}
            >
              {copy.sections.s1Title}
            </h2>
            <PlainSummaryBox label={copy.plainLabel} text={copy.sections.s1Plain} />
            <ul className="mt-4 space-y-2.5 text-[15px] leading-relaxed text-slate-800 list-disc pl-6">
              {copy.sections.s1Bullets.map((b) => (
                <li key={b}>{b}</li>
              ))}
            </ul>
          </section>

          {/* Section 2: Datasets & Booktabs Table 1 */}
          <section id="sec-2" className="mt-10 pt-8 border-t border-slate-200 scroll-mt-20">
            <h2
              className="text-xl sm:text-2xl font-bold text-[#0F172A] mb-2"
              style={{ fontFamily: "Georgia, 'Times New Roman', serif" }}
            >
              {copy.sections.s2Title}
            </h2>
            <PlainSummaryBox label={copy.plainLabel} text={copy.sections.s2Plain} />
            <div className="mt-5 overflow-x-auto">
              <p className="text-[13px] font-serif text-slate-700 mb-2">
                <strong>Table 1.</strong>{" "}
                {lang === "vi"
                  ? "Phân chia dữ liệu 3 bệnh viện theo nguyên tắc chống rò rỉ (seed = 42, khớp SHA-256 trên NB16–NB18)."
                  : "Three-hospital dataset partitioning under zero-leakage controls (seed = 42, identical SHA-256 manifest across NB16–NB18)."}
              </p>
              <table className="w-full text-[13.5px] border-collapse">
                <thead>
                  <tr className="border-t-2 border-b border-[#0F172A] text-left">
                    <th className="py-2 pr-3 font-semibold">{lang === "vi" ? "Nguồn dữ liệu" : "Cohort"}</th>
                    <th className="py-2 px-3 font-semibold text-right">Train</th>
                    <th className="py-2 px-3 font-semibold text-right">Val</th>
                    <th className="py-2 px-3 font-semibold text-right">Holdout</th>
                    <th className="py-2 pl-3 font-semibold">{lang === "vi" ? "Quy tắc gán nhãn & tách" : "Split & Label Policy"}</th>
                  </tr>
                </thead>
                <tbody>
                  {SPLIT_TABLE.map((row, idx) => (
                    <tr
                      key={row.source}
                      className={idx === SPLIT_TABLE.length - 1 ? "border-b-2 border-[#0F172A]" : "border-b border-slate-200"}
                    >
                      <td className="py-2.5 pr-3 font-medium text-slate-900">{row.source}</td>
                      <td className="py-2.5 px-3 text-right font-mono text-[13px]">{row.train}</td>
                      <td className="py-2.5 px-3 text-right font-mono text-[13px]">{row.val}</td>
                      <td className="py-2.5 px-3 text-right font-mono text-[13px]">{row.holdout}</td>
                      <td className="py-2.5 pl-3 text-slate-700">{lang === "vi" ? row.policyVi : row.policyEn}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>

          {/* Section 3: Stage 1 SVG Diagram */}
          <section id="sec-3" className="mt-10 pt-8 border-t border-slate-200 scroll-mt-20">
            <h2
              className="text-xl sm:text-2xl font-bold text-[#0F172A] mb-2"
              style={{ fontFamily: "Georgia, 'Times New Roman', serif" }}
            >
              {copy.sections.s3Title}
            </h2>
            <PlainSummaryBox label={copy.plainLabel} text={copy.sections.s3Plain} />
            <PaperFigureLightbox
              id="fig-1"
              caption={copy.captions.fig1}
              zoomHint={copy.buttons.zoomHint}
              closeLabel={copy.buttons.close}
            >
              <Stage1ArchitectureDiagram lang={lang} />
            </PaperFigureLightbox>
          </section>

          {/* Section 4: Stage 2 SVG Diagram */}
          <section id="sec-4" className="mt-10 pt-8 border-t border-slate-200 scroll-mt-20">
            <h2
              className="text-xl sm:text-2xl font-bold text-[#0F172A] mb-2"
              style={{ fontFamily: "Georgia, 'Times New Roman', serif" }}
            >
              {copy.sections.s4Title}
            </h2>
            <PlainSummaryBox label={copy.plainLabel} text={copy.sections.s4Plain} />
            <PaperFigureLightbox
              id="fig-2"
              caption={copy.captions.fig2}
              zoomHint={copy.buttons.zoomHint}
              closeLabel={copy.buttons.close}
            >
              <Stage2SafetyRagDiagram lang={lang} />
            </PaperFigureLightbox>
          </section>

          {/* Section 5: Experimental Results & 4 Real 300-DPI Figures */}
          <section id="sec-5" className="mt-10 pt-8 border-t border-slate-200 scroll-mt-20">
            <h2
              className="text-xl sm:text-2xl font-bold text-[#0F172A] mb-2"
              style={{ fontFamily: "Georgia, 'Times New Roman', serif" }}
            >
              {copy.sections.s5Title}
            </h2>
            <PlainSummaryBox label={copy.plainLabel} text={copy.sections.s5Plain} />

            {/* Table 2A: Localization Variants */}
            <div className="mt-5 overflow-x-auto">
              <p className="text-[13px] font-serif text-slate-700 mb-2">
                <strong>Table 2.</strong>{" "}
                {lang === "vi"
                  ? "Định vị Box-IoU trên VinDr-CXR holdout đầy đủ (759 ảnh, 1.253 cặp hộp). Kiểm toán độc lập Codex CLI: max_abs_iou_err = 5.29e-7."
                  : "Box-IoU evaluation on the full VinDr-CXR holdout (759 images, 1,253 annotated pairs). Independent Codex CLI audit: max_abs_iou_err = 5.29e-7."}
              </p>
              <table className="w-full text-[13px] border-collapse">
                <thead>
                  <tr className="border-t-2 border-b border-[#0F172A] text-left">
                    <th className="py-2 pr-3 font-semibold">{lang === "vi" ? "Phiên bản" : "Variant"}</th>
                    <th className="py-2 px-2 font-semibold text-right">α</th>
                    <th className="py-2 px-2 font-semibold text-right">Pair-Wt IoU</th>
                    <th className="py-2 px-2 font-semibold text-right">Macro-6</th>
                    <th className="py-2 px-2 font-semibold text-right">Non-Cardio</th>
                    <th className="py-2 px-2 font-semibold text-right">@0.30</th>
                    <th className="py-2 px-2 font-semibold text-right">@0.50</th>
                    <th className="py-2 pl-2 font-semibold text-right">{lang === "vi" ? "Rỗng" : "Empty"}</th>
                  </tr>
                </thead>
                <tbody>
                  {LOC_VARIANTS_TABLE.map((row, idx) => (
                    <tr
                      key={row.id}
                      className={`${row.highlight ? "bg-[#F0FDFA] font-semibold" : ""} ${
                        idx === LOC_VARIANTS_TABLE.length - 1 ? "border-b-2 border-[#0F172A]" : "border-b border-slate-200"
                      }`}
                    >
                      <td className="py-2 pr-3">{lang === "vi" ? row.labelVi : row.labelEn}</td>
                      <td className="py-2 px-2 text-right font-mono">{row.alpha}</td>
                      <td className="py-2 px-2 text-right font-mono text-[#1E3A5F]">{row.pairWeighted}</td>
                      <td className="py-2 px-2 text-right font-mono">{row.macro6}</td>
                      <td className="py-2 px-2 text-right font-mono">{row.nonCardio}</td>
                      <td className="py-2 px-2 text-right font-mono">{row.hit030}</td>
                      <td className="py-2 px-2 text-right font-mono">{row.hit050}</td>
                      <td className="py-2 pl-2 text-right font-mono">{row.empty}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            {/* Table 2B: Per-Class + Bootstrap */}
            <div className="mt-6 overflow-x-auto">
              <p className="text-[13px] font-serif text-slate-700 mb-2">
                <strong>Table 2b.</strong>{" "}
                {lang === "vi"
                  ? "Phân rã theo 6 lớp bệnh học (*Nodule không đạt ≤10% hộp rỗng trên val nên fallback về α = 0.90)."
                  : "Per-class Box-IoU breakdown (*Nodule failed the ≤10% validation empty-box rule and fell back to global α = 0.90)."}
              </p>
              <table className="w-full text-[13px] border-collapse">
                <thead>
                  <tr className="border-t-2 border-b border-[#0F172A] text-left">
                    <th className="py-2 pr-3 font-semibold">{lang === "vi" ? "Bệnh lý" : "Pathology"}</th>
                    <th className="py-2 px-2 font-semibold text-right">n</th>
                    <th className="py-2 px-2 font-semibold text-right">NB16</th>
                    <th className="py-2 px-2 font-semibold text-right">NB17</th>
                    <th className="py-2 px-2 font-semibold text-right">NB18-A</th>
                    <th className="py-2 px-2 font-semibold text-right">NB18-B</th>
                    <th className="py-2 px-2 font-semibold text-right">α_c</th>
                    <th className="py-2 pl-2 font-semibold text-right">{lang === "vi" ? "Rỗng NB18-B" : "Empty NB18-B"}</th>
                  </tr>
                </thead>
                <tbody>
                  {LOC_PER_CLASS_TABLE.map((row, idx) => (
                    <tr
                      key={row.pathology}
                      className={idx === LOC_PER_CLASS_TABLE.length - 1 ? "border-b-2 border-[#0F172A]" : "border-b border-slate-200"}
                    >
                      <td className="py-2 pr-3 font-medium">{row.pathology}</td>
                      <td className="py-2 px-2 text-right font-mono">{row.n}</td>
                      <td className="py-2 px-2 text-right font-mono">{row.nb16}</td>
                      <td className="py-2 px-2 text-right font-mono">{row.nb17}</td>
                      <td className="py-2 px-2 text-right font-mono">{row.nb18a}</td>
                      <td className="py-2 px-2 text-right font-mono font-semibold text-[#0F766E]">{row.nb18b}</td>
                      <td className="py-2 px-2 text-right font-mono">{row.selectedAlpha}</td>
                      <td className={`py-2 pl-2 text-right font-mono ${row.fallbackNote ? "text-[#B45309] font-semibold" : ""}`}>
                        {row.emptyNb18b}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
              <div className="mt-3 text-[12px] text-slate-600 font-mono space-y-1 bg-slate-50 border border-slate-200 rounded p-3">
                <p className="font-sans font-semibold text-slate-800 mb-1">
                  {lang === "vi" ? "95% Paired Image Bootstrap CI (10.000 lượt lặp, seed = 42):" : "95% Paired Image Bootstrap CI (10,000 replicates, seed = 42):"}
                </p>
                {BOOTSTRAP_LOC_DELTAS.map((d) => (
                  <p key={d.pair}>
                    <strong>{d.pair}:</strong> Pair-Wt {d.pairWeighted} · Macro-6 {d.macro6} · Non-Cardio {d.nonCardio} · Pneumo {d.pneumo}
                  </p>
                ))}
              </div>
            </div>

            {/* Table 3: Platt-L2 Calibration */}
            <div className="mt-7 overflow-x-auto">
              <p className="text-[13px] font-serif text-slate-700 mb-2">
                <strong>Table 3.</strong>{" "}
                {lang === "vi"
                  ? "Hiệu chuẩn Platt-L2 đa nguồn (λ = 0.05). Cả 12/12 khoảng tin cậy 95% của chênh lệch (Calibrated − Raw) đều nằm hoàn toàn dưới 0. Kiểm toán Codex CLI: max_abs_err = 4.98e-7."
                  : "Source-specific Platt-L2 calibration (λ = 0.05). All 12/12 95% bootstrap CIs for (Calibrated − Raw) lie strictly below zero. Codex CLI audit: max_abs_err = 4.98e-7."}
              </p>
              <table className="w-full text-[13px] border-collapse">
                <thead>
                  <tr className="border-t-2 border-b border-[#0F172A] text-left">
                    <th className="py-2 pr-3 font-semibold">{lang === "vi" ? "Nguồn đánh giá" : "Evaluation Source"}</th>
                    <th className="py-2 px-2 font-semibold text-right">n</th>
                    <th className="py-2 px-2 font-semibold text-right">{lang === "vi" ? "Lớp" : "Cls"}</th>
                    <th className="py-2 px-2 font-semibold text-right">AUROC</th>
                    <th className="py-2 px-2 font-semibold text-right">Brier (Raw → Cal)</th>
                    <th className="py-2 px-2 font-semibold text-right">NLL (Raw → Cal)</th>
                    <th className="py-2 px-2 font-semibold text-right">15-Bin ECE</th>
                    <th className="py-2 pl-2 font-semibold text-right">95% CI Δ ECE</th>
                  </tr>
                </thead>
                <tbody>
                  {CALIBRATION_TABLE.map((row, idx) => (
                    <tr
                      key={row.sourceEn}
                      className={idx === CALIBRATION_TABLE.length - 1 ? "border-b-2 border-[#0F172A]" : "border-b border-slate-200"}
                    >
                      <td className="py-2.5 pr-3 font-medium">{lang === "vi" ? row.sourceVi : row.sourceEn}</td>
                      <td className="py-2.5 px-2 text-right font-mono">{row.n}</td>
                      <td className="py-2.5 px-2 text-right font-mono">{row.classes}</td>
                      <td className="py-2.5 px-2 text-right font-mono font-semibold text-[#1E3A5F]">{row.auroc}</td>
                      <td className="py-2.5 px-2 text-right font-mono">{row.brier}</td>
                      <td className="py-2.5 px-2 text-right font-mono">{row.nll}</td>
                      <td className="py-2.5 px-2 text-right font-mono text-[#0F766E] font-semibold">{row.ece}</td>
                      <td className="py-2.5 pl-2 text-right font-mono text-[12px]">{row.deltaEceCi}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            {/* Real 300-DPI Figures 3–6 */}
            <div className="mt-8 grid grid-cols-1 xl:grid-cols-2 gap-6">
              <PaperFigureLightbox id="fig-3" caption={copy.captions.fig3} zoomHint={copy.buttons.zoomHint} closeLabel={copy.buttons.close}>
                {/* eslint-disable-next-line @next/next/no-img-element */}
                <img src="/paper-figures/fig1_learning_curves_18ep.png" alt={copy.captions.fig3} className="w-full h-auto block" />
              </PaperFigureLightbox>
              <PaperFigureLightbox id="fig-4" caption={copy.captions.fig4} zoomHint={copy.buttons.zoomHint} closeLabel={copy.buttons.close}>
                {/* eslint-disable-next-line @next/next/no-img-element */}
                <img src="/paper-figures/fig2_per_class_3hospitals_auroc.png" alt={copy.captions.fig4} className="w-full h-auto block" />
              </PaperFigureLightbox>
              <PaperFigureLightbox id="fig-5" caption={copy.captions.fig5} zoomHint={copy.buttons.zoomHint} closeLabel={copy.buttons.close}>
                {/* eslint-disable-next-line @next/next/no-img-element */}
                <img src="/paper-figures/fig3_calibration_alert_burden.png" alt={copy.captions.fig5} className="w-full h-auto block" />
              </PaperFigureLightbox>
              <PaperFigureLightbox id="fig-6" caption={copy.captions.fig6} zoomHint={copy.buttons.zoomHint} closeLabel={copy.buttons.close}>
                {/* eslint-disable-next-line @next/next/no-img-element */}
                <img src="/paper-figures/fig4_localization_iou_progression.png" alt={copy.captions.fig6} className="w-full h-auto block" />
              </PaperFigureLightbox>
            </div>
          </section>

          {/* Section 6: Qualitative 4-Case Grid + Collapsible 16-Pathology Appendix */}
          <section id="sec-6" className="mt-10 pt-8 border-t border-slate-200 scroll-mt-20">
            <h2
              className="text-xl sm:text-2xl font-bold text-[#0F172A] mb-2"
              style={{ fontFamily: "Georgia, 'Times New Roman', serif" }}
            >
              {copy.sections.s6Title}
            </h2>
            <PlainSummaryBox label={copy.plainLabel} text={copy.sections.s6Plain} />

            {/* Fig. 7: 4-Panel arXiv Qualitative Grid */}
            <PaperFigureLightbox id="fig-7" caption={copy.captions.fig7} zoomHint={copy.buttons.zoomHint} closeLabel={copy.buttons.close}>
              <div className="grid grid-cols-2 md:grid-cols-4 gap-3 bg-white p-1">
                {DEMO_CASES.map((c) => (
                  <div key={c.id} className="flex flex-col">
                    <div className="aspect-square bg-[#0F172A] rounded overflow-hidden border border-slate-300">
                      {/* eslint-disable-next-line @next/next/no-img-element */}
                      <img src={c.img} alt={lang === "vi" ? c.titleVi : c.titleEn} className="w-full h-full object-cover" />
                    </div>
                    <div className="mt-2 text-center">
                      <span className="font-serif font-bold text-sm text-[#0F172A]">{c.tag}</span>{" "}
                      <span className="text-xs font-semibold text-slate-800">{lang === "vi" ? c.titleVi : c.titleEn}</span>
                    </div>
                    <p className="mt-1 text-[11.5px] leading-snug text-slate-600 text-center">
                      {lang === "vi" ? c.descVi : c.descEn}
                    </p>
                  </div>
                ))}
              </div>
            </PaperFigureLightbox>

            {/* Collapsible Appendix A: 16 Pathologies */}
            <div className="mt-6 border border-slate-300 rounded-md overflow-hidden bg-slate-50">
              <button
                type="button"
                onClick={() => setAppendixOpen((v) => !v)}
                aria-expanded={appendixOpen}
                className="w-full px-4 py-3 flex items-center justify-between text-left bg-white hover:bg-slate-50 transition cursor-pointer focus:outline-none focus-visible:ring-2 focus-visible:ring-[#1E3A5F]"
              >
                <span className="font-serif font-bold text-[15px] text-[#1E3A5F]">
                  {lang === "vi" ? "Phụ lục A · Bách khoa 16 bệnh lý ngực (ICD-10)" : "Appendix A · 16 Thoracic Pathologies Reference (ICD-10)"}
                </span>
                <span className="inline-flex items-center gap-1.5 text-xs font-medium text-slate-600 print:hidden">
                  {appendixOpen ? copy.buttons.collapseAppendix : copy.buttons.expandAppendix}
                  {appendixOpen ? <ChevronUp size={15} /> : <ChevronDown size={15} />}
                </span>
              </button>
              {appendixOpen && (
                <div className="p-4 grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3.5 border-t border-slate-200">
                  {PATHOLOGY_APPENDIX.map((p) => (
                    <div key={p.code} className="bg-white border border-slate-200 rounded-md overflow-hidden flex flex-col">
                      <div className="aspect-[4/3] bg-slate-900 overflow-hidden">
                        {/* eslint-disable-next-line @next/next/no-img-element */}
                        <img src={p.plate} alt={lang === "vi" ? p.nameVi : p.nameEn} className="w-full h-full object-cover" />
                      </div>
                      <div className="p-2.5 flex-1 flex flex-col">
                        <div className="flex items-center justify-between gap-2 text-[10.5px] font-mono text-slate-500">
                          <span>ICD-10: {p.icd10}</span>
                          <span className="px-1.5 py-0.5 rounded bg-slate-100 text-slate-700 font-semibold">
                            {lang === "vi" ? p.tierVi : p.tierEn}
                          </span>
                        </div>
                        <h3 className="mt-1 text-[13.5px] font-bold text-[#0F172A]">
                          {lang === "vi" ? p.nameVi : p.nameEn}
                        </h3>
                        <p className="mt-1 text-[12px] leading-snug text-slate-600">
                          {lang === "vi" ? p.summaryVi : p.summaryEn}
                        </p>
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </section>

          {/* Section 7: 5 Mandatory Disclosures + References + BibTeX */}
          <section id="sec-7" className="mt-10 pt-8 border-t border-slate-200 scroll-mt-20">
            <h2
              className="text-xl sm:text-2xl font-bold text-[#0F172A] mb-2"
              style={{ fontFamily: "Georgia, 'Times New Roman', serif" }}
            >
              {copy.sections.s7Title}
            </h2>
            <PlainSummaryBox label={copy.plainLabel} text={copy.sections.s7Plain} />

            <div className="mt-5 rounded-md border border-[#B45309]/40 bg-[#FFFBEB] p-4 sm:p-5 space-y-3">
              <div className="flex items-center gap-2 text-sm font-bold text-[#92400E]">
                <ShieldAlert size={16} aria-hidden="true" />
                <span>
                  {lang === "vi"
                    ? "6 giới hạn khoa học bắt buộc công bố (Codex CLI NB18 Audit)"
                    : "Six Mandatory Scientific Disclosures (Codex CLI NB18 Audit)"}
                </span>
              </div>
              <ol className="space-y-2.5 text-[14px] leading-relaxed text-[#0F172A]">
                {MANDATORY_DISCLOSURES.map((d) => (
                  <li key={d.num} className="pl-1">
                    <span className="font-mono font-bold text-[#92400E] mr-1.5">[{d.num}]</span>
                    <strong>{lang === "vi" ? d.titleVi : d.titleEn}:</strong>{" "}
                    {lang === "vi" ? d.bodyVi : d.bodyEn}
                  </li>
                ))}
              </ol>
            </div>

            {/* References */}
            <div className="mt-8">
              <h3
                className="text-lg font-bold text-[#0F172A] mb-3 pb-1 border-b border-slate-300"
                style={{ fontFamily: "Georgia, 'Times New Roman', serif" }}
              >
                {lang === "vi" ? "Tài liệu tham khảo (DOI / arXiv)" : "References (DOI / arXiv)"}
              </h3>
              <ol className="space-y-2 text-[13.5px] leading-relaxed text-slate-800">
                {REFERENCES.map((r) => (
                  <li key={r.id}>
                    <span className="font-mono text-slate-500 mr-1.5">[{r.id}]</span>
                    {r.authors} ({r.year}). <em>{r.title}</em>. {r.venue}.{" "}
                    <a
                      href={r.url}
                      target="_blank"
                      rel="noreferrer"
                      className="text-[#1E3A5F] hover:underline font-mono text-[12px]"
                    >
                      {r.linkLabel}
                    </a>
                  </li>
                ))}
              </ol>
            </div>

            {/* BibTeX Block */}
            <div className="mt-8">
              <div className="flex items-center justify-between mb-2">
                <h3
                  className="text-sm font-bold uppercase tracking-wider text-slate-700"
                  style={{ fontFamily: "Georgia, 'Times New Roman', serif" }}
                >
                  BibTeX Citation
                </h3>
                <button
                  type="button"
                  onClick={handleCopyBib}
                  className="print:hidden inline-flex items-center gap-1 text-xs font-medium text-[#1E3A5F] hover:underline cursor-pointer"
                >
                  {copiedBib ? <Check size={12} /> : <Copy size={12} />}
                  {copiedBib ? copy.buttons.copiedBib : copy.buttons.copyBib}
                </button>
              </div>
              <pre className="overflow-x-auto rounded-md border border-slate-300 bg-slate-50 p-3.5 text-[12px] leading-relaxed text-slate-800 font-mono">
                {PAPER_META.bibtex}
              </pre>
            </div>
          </section>

          <footer className="mt-10 pt-5 border-t border-slate-300 text-xs text-slate-500 flex flex-wrap items-center justify-between gap-2 font-mono">
            <span>{PAPER_META.monographTag}</span>
            <span>
              {lang === "vi"
                ? "Chỉ phục vụ nghiên cứu học thuật · Không thay thế chẩn đoán lâm sàng"
                : "Research monograph only · Not a clinical diagnostic device"}
            </span>
          </footer>
        </article>
      </div>
    </div>
  );
}
