"use client";

import { AlertTriangle, CheckCircle2, Info, Lock } from "lucide-react";
import { buildTabSummary, type PlainSummaryContext, type SummaryTab, type SummaryTone } from "../lib/plainSummary";

const TONE_STYLE: Record<SummaryTone, { wrap: string; label: string }> = {
  safe: {
    wrap: "border-[var(--line)] border-l-4 border-l-[var(--accent)] bg-[var(--panel-card)] text-[var(--ink)]",
    label: "text-[var(--accent)]",
  },
  caution: {
    wrap: "border-amber-500/30 border-l-4 border-l-amber-400 bg-amber-500/10 text-[var(--ink)]",
    label: "text-amber-300",
  },
  locked: {
    wrap: "border-rose-500/30 border-l-4 border-l-rose-400 bg-rose-500/10 text-rose-100",
    label: "text-rose-300",
  },
  idle: {
    wrap: "border-[var(--line)] border-l-4 border-l-slate-400 bg-[var(--panel-card)] text-[var(--ink)]",
    label: "text-[var(--muted)]",
  },
};

function ToneIcon({ tone }: { tone: SummaryTone }) {
  if (tone === "locked") return <Lock aria-hidden="true" className="mt-0.5 h-4 w-4 shrink-0 text-rose-300 print:text-black" />;
  if (tone === "caution") return <AlertTriangle aria-hidden="true" className="mt-0.5 h-4 w-4 shrink-0 text-amber-300 print:text-black" />;
  if (tone === "safe") return <CheckCircle2 aria-hidden="true" className="mt-0.5 h-4 w-4 shrink-0 text-[var(--accent)] print:text-black" />;
  return <Info aria-hidden="true" className="mt-0.5 h-4 w-4 shrink-0 text-[var(--muted)] print:text-black" />;
}

export default function PlainSummaryCallout({
  tab,
  ...ctx
}: { tab: SummaryTab } & PlainSummaryContext) {
  const summary = buildTabSummary(tab, ctx);
  const style = TONE_STYLE[summary.tone];

  return (
    <aside
      data-testid={`plain-summary-${tab}`}
      aria-label={summary.title}
      className={`flex items-start gap-2.5 rounded-xl border px-3.5 py-2.5 text-sm leading-relaxed ${style.wrap} print:break-inside-avoid print:border-black print:bg-white print:text-black`}
    >
      <ToneIcon tone={summary.tone} />
      <div className="min-w-0">
        <p className={`text-[11px] font-semibold uppercase tracking-[0.14em] ${style.label} print:text-black`}>
          {summary.title}
        </p>
        <p className="mt-0.5 text-xs leading-5 sm:text-[13px] print:text-black">{summary.text}</p>
      </div>
    </aside>
  );
}
