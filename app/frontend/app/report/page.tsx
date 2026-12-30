"use client";

import React, { useCallback, useEffect, useState } from "react";
import Link from "next/link";
import Image from "next/image";
import {
  BookOpen,
  Check,
  ChevronDown,
  ChevronUp,
  Copy,
  ExternalLink,
  Printer,
  ShieldAlert,
} from "lucide-react";
import {
  BOOTSTRAP_LOC_DELTAS,
  CALIBRATION_TABLE,
  DEMO_CASES,
  KEY_CONTRIBUTIONS,
  LOC_PER_CLASS_TABLE,
  LOC_VARIANTS_TABLE,
  MANDATORY_DISCLOSURES,
  PAPER_COPY,
  PAPER_META,
  PATHOLOGY_APPENDIX,
  REFERENCES,
  SAFETY_GATE_TABLE,
  SPLIT_TABLE,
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
  const copy = PAPER_COPY;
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
    <div lang="en" className="min-h-screen bg-[#F8FAFC] text-[#0F172A] antialiased print:bg-white font-sans">
      {/* Sticky Academic Top Bar with Unified 3-Tab Navigation */}
      <header className="sticky top-0 z-40 border-b border-slate-200 bg-white/95 backdrop-blur-md print:hidden">
        <div className="max-w-[1460px] mx-auto min-h-[60px] px-4 sm:px-6 py-2.5 flex flex-wrap items-center justify-between gap-2.5 md:grid md:grid-cols-[1fr_auto_1fr] md:items-center md:gap-4">
          <Link href="/" className="flex shrink-0 items-center gap-2.5 md:justify-self-start">
            <span className="inline-flex h-9 w-9 shrink-0 items-center justify-center rounded-[10px] bg-[#0D1520] p-1 ring-1 ring-slate-900/10">
              <Image src="/brand-icon.png" alt="LungRay" width={28} height={28} className="h-7 w-7 object-contain" priority />
            </span>
            <div className="leading-none">
              <div className="flex items-baseline font-sans text-[20px] font-bold tracking-[-0.025em] leading-none">
                <span className="text-[#0F172A]">Lung</span><span className="text-[#0D9488]">Ray</span>
              </div>
              <p className="mt-1 hidden font-mono text-[9.5px] font-medium uppercase leading-none tracking-[0.14em] text-slate-500 sm:block">
                Research Monograph
              </p>
            </div>
          </Link>
          <div className="order-3 flex w-full justify-center md:order-none md:w-auto md:justify-self-center">
            <nav aria-label="Primary navigation" className="inline-flex h-9 shrink-0 items-center gap-0.5 rounded-xl border border-slate-200 bg-slate-100 p-1 text-xs font-medium">
              <Link
                href="/"
                className="inline-flex h-7 items-center justify-center rounded-lg px-3 text-slate-600 hover:text-slate-950 transition whitespace-nowrap"
              >
                Demo
              </Link>
              <a
                href="/pipeline-atlas.html"
                className="inline-flex h-7 items-center justify-center rounded-lg px-3 text-slate-600 hover:text-slate-950 transition whitespace-nowrap"
              >
                Atlas
              </a>
              <Link
                href="/report"
                aria-current="page"
                className="inline-flex h-7 items-center justify-center rounded-lg px-3 bg-[#0D9488] text-white font-semibold shadow-xs whitespace-nowrap"
              >
                Report
              </Link>
            </nav>
          </div>

          <div className="flex items-center gap-2 shrink-0 md:justify-self-end">
            <button
              type="button"
              onClick={() => window.print()}
              aria-label={copy.buttons.printPdf}
              className="inline-flex h-9 items-center gap-1.5 rounded-xl border border-slate-300 bg-white px-3 text-xs font-medium text-slate-700 hover:bg-slate-100 hover:text-slate-950 transition cursor-pointer focus:outline-none focus-visible:ring-2 focus-visible:ring-[#0D9488]"
            >
              <Printer size={13} aria-hidden="true" />
              <span className="hidden sm:inline">{copy.buttons.printPdf}</span>
            </button>
            <button
              type="button"
              onClick={handleCopyBib}
              aria-label={copiedBib ? copy.buttons.copiedBib : copy.buttons.copyBib}
              className="inline-flex h-9 items-center gap-1.5 rounded-xl border border-slate-300 bg-white px-3 text-xs font-medium text-slate-700 hover:bg-slate-100 hover:text-slate-950 transition cursor-pointer focus:outline-none focus-visible:ring-2 focus-visible:ring-[#0D9488]"
            >
              {copiedBib ? <Check size={13} className="text-[#0D9488]" aria-hidden="true" /> : <Copy size={13} aria-hidden="true" />}
              <span className="hidden sm:inline">{copiedBib ? copy.buttons.copiedBib : copy.buttons.copyBib}</span>
            </button>
          </div>
        </div>
      </header>

      {/* Mobile Collapsible TOC */}
      <div className="lg:hidden sticky top-[103px] md:top-[60px] z-30 bg-white border-b border-slate-200 px-4 py-2 print:hidden">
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
        {/* Sticky Left Table of Contents */}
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
              <p className="text-[#0F766E] font-semibold">{PAPER_META.statusBadge}</p>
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
              {PAPER_META.monographTag} &bull; {PAPER_META.date}
            </p>
            <h1 className="font-serif text-2xl sm:text-[32px] leading-[1.24] font-bold text-[#0F172A] max-w-4xl mx-auto">
              {copy.title}
            </h1>
            <p className="mt-3 text-sm sm:text-base text-slate-600 max-w-3xl mx-auto">
              {copy.subtitle}
            </p>
            <p className="mt-4 text-sm font-medium text-slate-800">{PAPER_META.authors}</p>
            <p className="mt-1 text-xs text-slate-500">{PAPER_META.affiliation}</p>
            <div className="mt-5 flex flex-wrap justify-center gap-2 text-[11px] font-mono">
              <span className="rounded-full bg-[#E9EEF5] text-[#1E3A5F] border border-[#CBD5E1] px-3 py-1 font-semibold">
                {PAPER_META.statusBadge}
              </span>
              <Link
                href={PAPER_META.liveDemoUrl}
                className="rounded-full bg-white text-[#1E3A5F] border border-[#1E3A5F] px-3 py-1 hover:bg-[#E9EEF5] transition inline-flex items-center gap-1"
              >
                Interactive Demo
              </Link>
              <a
                href={PAPER_META.atlasUrl}
                className="rounded-full bg-white text-slate-700 border border-slate-300 px-3 py-1 hover:bg-slate-100 transition inline-flex items-center gap-1"
              >
                Architecture Atlas
              </a>
            </div>
          </header>

          {/* Abstract */}
          <section id="abstract" className="my-8 scroll-mt-20 max-w-[72ch] mx-auto">
            <h2 className="font-serif text-center text-sm font-bold uppercase tracking-[0.14em] text-[#1E3A5F] mb-3">
              {copy.abstractTitle}
            </h2>
            <p className="text-[15.5px] leading-[1.72] text-slate-800 text-justify font-serif">
              {copy.abstractBody}
            </p>
            <p className="mt-3 text-[12.5px] leading-relaxed text-slate-600 font-serif">
              <strong className="text-slate-900">Keywords:</strong> {PAPER_META.keywords}
            </p>
            <PlainSummaryBox label={copy.plainLabel} text={copy.abstractPlain} />

            {/* Exhibition Key Contributions Strip (15-second overview) */}
            <div className="mt-6 grid grid-cols-1 sm:grid-cols-3 gap-3">
              {KEY_CONTRIBUTIONS.map((item) => (
                <div key={item.label} className="rounded-md border border-slate-300 bg-white px-4 py-3.5 text-left">
                  <div className="font-mono text-[10px] font-semibold uppercase tracking-wider text-[#0F766E]">
                    {item.label}
                  </div>
                  <div className="font-serif text-xl font-bold text-[#1E3A5F] mt-1 tabular-nums">
                    {item.metric}
                  </div>
                  <p className="text-[12px] leading-snug text-slate-600 mt-1">
                    {item.detail}
                  </p>
                </div>
              ))}
            </div>

            {/* Compact Headline Metric Strip */}
            <div className="mt-4 grid grid-cols-2 sm:grid-cols-4 gap-3 text-center">
              {[
                { k: "Pair-Weighted Box-IoU", v: "0.3945", sub: "+18.9% vs 32×32 (0.3318)" },
                { k: "Macro-6 Box-IoU", v: "0.3290", sub: "Per-class calibrated α" },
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
            <h2 className="font-serif text-xl sm:text-2xl font-bold text-[#0F172A] mb-2">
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
            <h2 className="font-serif text-xl sm:text-2xl font-bold text-[#0F172A] mb-2">
              {copy.sections.s2Title}
            </h2>
            <PlainSummaryBox label={copy.plainLabel} text={copy.sections.s2Plain} />
            <div className="mt-5 overflow-x-auto">
              <p className="text-[13px] font-serif text-slate-700 mb-2">
                <strong>Table 1.</strong>{" "}
                Three-hospital dataset partitioning under zero-leakage controls (fixed seed = 42 across all experiments).
              </p>
              <table className="w-full text-[13.5px] border-collapse">
                <thead>
                  <tr className="border-t-2 border-b border-[#0F172A] text-left">
                    <th className="py-2 pr-3 font-semibold">Cohort</th>
                    <th className="py-2 px-3 font-semibold text-right">Train</th>
                    <th className="py-2 px-3 font-semibold text-right">Val</th>
                    <th className="py-2 px-3 font-semibold text-right">Holdout</th>
                    <th className="py-2 pl-3 font-semibold">Split &amp; Label Policy</th>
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
                      <td className="py-2.5 pl-3 text-slate-700">{row.policy}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>

          {/* Section 3: Stage 1 SVG Diagram */}
          <section id="sec-3" className="mt-10 pt-8 border-t border-slate-200 scroll-mt-20">
            <h2 className="font-serif text-xl sm:text-2xl font-bold text-[#0F172A] mb-2">
              {copy.sections.s3Title}
            </h2>
            <PlainSummaryBox label={copy.plainLabel} text={copy.sections.s3Plain} />
            <PaperFigureLightbox
              id="fig-1"
              caption={copy.captions.fig1}
              zoomHint={copy.buttons.zoomHint}
              closeLabel={copy.buttons.close}
            >
              <Stage1ArchitectureDiagram />
            </PaperFigureLightbox>
          </section>

          {/* Section 4: Stage 2 SVG Diagram */}
          <section id="sec-4" className="mt-10 pt-8 border-t border-slate-200 scroll-mt-20">
            <h2 className="font-serif text-xl sm:text-2xl font-bold text-[#0F172A] mb-2">
              {copy.sections.s4Title}
            </h2>
            <PlainSummaryBox label={copy.plainLabel} text={copy.sections.s4Plain} />
            <PaperFigureLightbox
              id="fig-2"
              caption={copy.captions.fig2}
              zoomHint={copy.buttons.zoomHint}
              closeLabel={copy.buttons.close}
            >
              <Stage2SafetyRagDiagram />
            </PaperFigureLightbox>

            {/* Booktabs Table 1b: Safety Gate & Retrieval Parameters */}
            <div className="mt-6 overflow-x-auto">
              <p className="text-[13px] font-serif text-slate-700 mb-2">
                <strong>Table 1b.</strong>{" "}
                Consolidated clinical safety gates, anatomical pre-processing, dual operating points, and offline citation verifier results.
              </p>
              <table className="w-full text-[13px] border-collapse">
                <thead>
                  <tr className="border-t-2 border-b border-[#0F172A] text-left">
                    <th className="py-2 pr-3 font-semibold">Tier</th>
                    <th className="py-2 px-3 font-semibold">Mechanism</th>
                    <th className="py-2 px-3 font-semibold">Configuration</th>
                    <th className="py-2 pl-3 font-semibold">Verified Outcome</th>
                  </tr>
                </thead>
                <tbody>
                  {SAFETY_GATE_TABLE.map((row, idx) => (
                    <tr
                      key={row.tier}
                      className={idx === SAFETY_GATE_TABLE.length - 1 ? "border-b-2 border-[#0F172A]" : ""}
                    >
                      <td className="py-2.5 pr-3 font-mono text-[12px] font-semibold text-[#1E3A5F] whitespace-nowrap">{row.tier}</td>
                      <td className="py-2.5 px-3 font-medium text-slate-900">{row.mechanism}</td>
                      <td className="py-2.5 px-3 font-mono text-[12px] text-slate-700">{row.configuration}</td>
                      <td className="py-2.5 pl-3 text-slate-700 tabular-nums">{row.measuredOutcome}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>

          {/* Section 5: Experimental Results & 4 Real 300-DPI Figures */}
          <section id="sec-5" className="mt-10 pt-8 border-t border-slate-200 scroll-mt-20">
            <h2 className="font-serif text-xl sm:text-2xl font-bold text-[#0F172A] mb-2">
              {copy.sections.s5Title}
            </h2>
            <PlainSummaryBox label={copy.plainLabel} text={copy.sections.s5Plain} />

            {/* Table 2A: Localization Variants */}
            <div className="mt-5 overflow-x-auto">
              <p className="text-[13px] font-serif text-slate-700 mb-2">
                <strong>Table 2.</strong>{" "}
                Box-IoU evaluation on the full VinDr-CXR holdout (759 images, 1,253 annotated pairs; recomputed tolerance ≤ 5.29e-7).
              </p>
              <table className="w-full text-[13px] border-collapse">
                <thead>
                  <tr className="border-t-2 border-b border-[#0F172A] text-left">
                    <th className="py-2 pr-3 font-semibold">Variant</th>
                    <th className="py-2 px-2 font-semibold text-right">α</th>
                    <th className="py-2 px-2 font-semibold text-right">Pair-Wt IoU</th>
                    <th className="py-2 px-2 font-semibold text-right">Macro-6</th>
                    <th className="py-2 px-2 font-semibold text-right">Non-Cardio</th>
                    <th className="py-2 px-2 font-semibold text-right">@0.30</th>
                    <th className="py-2 px-2 font-semibold text-right">@0.50</th>
                    <th className="py-2 pl-2 font-semibold text-right">Empty</th>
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
                      <td className="py-2 pr-3">{row.label}</td>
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
                Per-class Box-IoU breakdown (*Nodule did not satisfy the ≤10% validation empty-box rule and fell back to global α = 0.90).
              </p>
              <table className="w-full text-[13px] border-collapse">
                <thead>
                  <tr className="border-t-2 border-b border-[#0F172A] text-left">
                    <th className="py-2 pr-3 font-semibold">Pathology</th>
                    <th className="py-2 px-2 font-semibold text-right">n</th>
                    <th className="py-2 px-2 font-semibold text-right">32×32</th>
                    <th className="py-2 px-2 font-semibold text-right">FPN (0.75)</th>
                    <th className="py-2 px-2 font-semibold text-right">FPN (0.90)</th>
                    <th className="py-2 px-2 font-semibold text-right">Per-Class α</th>
                    <th className="py-2 px-2 font-semibold text-right">α_c</th>
                    <th className="py-2 pl-2 font-semibold text-right">Empty</th>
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
                      <td className="py-2 px-2 text-right font-mono">{row.spatial32}</td>
                      <td className="py-2 px-2 text-right font-mono">{row.fpn64Global75}</td>
                      <td className="py-2 px-2 text-right font-mono">{row.fpn64Global90}</td>
                      <td className="py-2 px-2 text-right font-mono font-semibold text-[#0F766E]">{row.fpn64PerClass}</td>
                      <td className="py-2 px-2 text-right font-mono">{row.selectedAlpha}</td>
                      <td className={`py-2 pl-2 text-right font-mono ${row.fallbackNote ? "text-[#B45309] font-semibold" : ""}`}>
                        {row.emptyPerClass}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
              <div className="mt-3 text-[12px] text-slate-600 font-mono space-y-1 bg-slate-50 border border-slate-200 rounded p-3">
                <p className="font-sans font-semibold text-slate-800 mb-1">
                  95% Paired Image Bootstrap CI (10,000 replicates, seed = 42):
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
                Source-specific Platt-L2 calibration (λ = 0.05). All 12/12 95% bootstrap CIs for (Calibrated − Raw) lie strictly below zero (recomputed tolerance ≤ 4.98e-7).
              </p>
              <table className="w-full text-[13px] border-collapse">
                <thead>
                  <tr className="border-t-2 border-b border-[#0F172A] text-left">
                    <th className="py-2 pr-3 font-semibold">Evaluation Source</th>
                    <th className="py-2 px-2 font-semibold text-right">n</th>
                    <th className="py-2 px-2 font-semibold text-right">Cls</th>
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
                      key={row.source}
                      className={idx === CALIBRATION_TABLE.length - 1 ? "border-b-2 border-[#0F172A]" : "border-b border-slate-200"}
                    >
                      <td className="py-2.5 pr-3 font-medium">{row.source}</td>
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
            <h2 className="font-serif text-xl sm:text-2xl font-bold text-[#0F172A] mb-2">
              {copy.sections.s6Title}
            </h2>
            <PlainSummaryBox label={copy.plainLabel} text={copy.sections.s6Plain} />

            {/* Fig. 7: 4-Panel Qualitative Grid */}
            <PaperFigureLightbox id="fig-7" caption={copy.captions.fig7} zoomHint={copy.buttons.zoomHint} closeLabel={copy.buttons.close}>
              <div className="grid grid-cols-2 md:grid-cols-4 gap-3 bg-white p-1">
                {DEMO_CASES.map((c) => (
                  <div key={c.id} className="flex flex-col">
                    <div className="aspect-square bg-[#0F172A] rounded overflow-hidden border border-slate-300">
                      {/* eslint-disable-next-line @next/next/no-img-element */}
                      <img src={c.img} alt={c.title} className="w-full h-full object-cover" />
                    </div>
                    <div className="mt-2 text-center">
                      <span className="font-serif font-bold text-sm text-[#0F172A]">{c.tag}</span>{" "}
                      <span className="text-xs font-semibold text-slate-800">{c.title}</span>
                    </div>
                    <p className="mt-1 text-[11.5px] leading-snug text-slate-600 text-center">
                      {c.desc}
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
                  Appendix A · 16 Thoracic Pathologies Reference (ICD-10)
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
                        <img src={p.plate} alt={p.name} className="w-full h-full object-cover" />
                      </div>
                      <div className="p-2.5 flex-1 flex flex-col">
                        <div className="flex items-center justify-between gap-2 text-[10.5px] font-mono text-slate-500">
                          <span>ICD-10: {p.icd10}</span>
                          <span className="px-1.5 py-0.5 rounded bg-slate-100 text-slate-700 font-semibold">
                            {p.tier}
                          </span>
                        </div>
                        <h3 className="mt-1 text-[13.5px] font-bold text-[#0F172A]">{p.name}</h3>
                        <p className="mt-1 text-[12px] leading-snug text-slate-600">{p.summary}</p>
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </section>

          {/* Section 7: 6 Mandatory Disclosures + References + BibTeX */}
          <section id="sec-7" className="mt-10 pt-8 border-t border-slate-200 scroll-mt-20">
            <h2 className="font-serif text-xl sm:text-2xl font-bold text-[#0F172A] mb-2">
              {copy.sections.s7Title}
            </h2>
            <PlainSummaryBox label={copy.plainLabel} text={copy.sections.s7Plain} />

            <div className="mt-5 rounded-md border border-[#B45309]/40 bg-[#FFFBEB] p-4 sm:p-5 space-y-3">
              <div className="flex items-center gap-2 text-sm font-bold text-[#92400E]">
                <ShieldAlert size={16} aria-hidden="true" />
                <span>Six Mandatory Scientific Disclosures</span>
              </div>
              <ol className="space-y-2.5 text-[14px] leading-relaxed text-[#0F172A]">
                {MANDATORY_DISCLOSURES.map((d) => (
                  <li key={d.num} className="pl-1">
                    <span className="font-mono font-bold text-[#92400E] mr-1.5">[{d.num}]</span>
                    <strong>{d.title}:</strong> {d.body}
                  </li>
                ))}
              </ol>
            </div>

            {/* References */}
            <div className="mt-8">
              <h3 className="font-serif text-lg font-bold text-[#0F172A] mb-3 pb-1 border-b border-slate-300">
                References (DOI / arXiv)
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
                <h3 className="font-serif text-sm font-bold uppercase tracking-wider text-slate-700">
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
            <span>Research monograph only · Not a clinical diagnostic device</span>
          </footer>
        </article>
      </div>
    </div>
  );
}
