"use client";

import React, { useEffect, useRef, useState } from "react";
import { Maximize2, X } from "lucide-react";

interface PaperFigureLightboxProps {
  id?: string;
  caption: string;
  zoomHint: string;
  closeLabel: string;
  minModalWidthClass?: string;
  children: React.ReactNode;
}

export function PaperFigureLightbox({
  id,
  caption,
  zoomHint,
  closeLabel,
  minModalWidthClass = "min-w-[680px] sm:min-w-0",
  children,
}: PaperFigureLightboxProps) {
  const [open, setOpen] = useState(false);
  const triggerRef = useRef<HTMLButtonElement | null>(null);
  const closeRef = useRef<HTMLButtonElement | null>(null);
  const wasOpenRef = useRef(false);

  useEffect(() => {
    if (open) {
      wasOpenRef.current = true;
      closeRef.current?.focus();
      const onKey = (e: KeyboardEvent) => {
        if (e.key === "Escape") {
          setOpen(false);
        } else if (e.key === "Tab") {
          e.preventDefault();
          closeRef.current?.focus();
        }
      };
      window.addEventListener("keydown", onKey);
      return () => window.removeEventListener("keydown", onKey);
    }
    if (wasOpenRef.current) {
      wasOpenRef.current = false;
      triggerRef.current?.focus();
    }
    return undefined;
  }, [open]);

  return (
    <>
      <figure id={id} className="my-7 scroll-mt-20 break-inside-avoid">
        <div className="group relative border border-slate-300 rounded-md bg-white p-2 sm:p-3 overflow-hidden shadow-xs print:shadow-none">
          <button
            ref={triggerRef}
            type="button"
            onClick={() => setOpen(true)}
            aria-label={`${zoomHint}: ${caption}`}
            className="w-full block text-left cursor-zoom-in focus:outline-none focus-visible:ring-2 focus-visible:ring-[#1E3A5F] rounded"
          >
            {children}
          </button>
          <span
            aria-hidden="true"
            className="print:hidden pointer-events-none absolute top-2.5 right-2.5 inline-flex items-center gap-1 rounded bg-white/95 border border-slate-300 px-2 py-1 text-[11px] font-medium text-slate-700 opacity-0 group-hover:opacity-100 group-focus-within:opacity-100 transition-opacity"
          >
            <Maximize2 size={12} />
            {zoomHint}
          </span>
        </div>
        <figcaption className="mt-2.5 text-[13px] leading-relaxed text-slate-700 font-serif border-l-2 border-[#1E3A5F] pl-3">
          {caption}
        </figcaption>
      </figure>

      {open && (
        <div
          role="dialog"
          aria-modal="true"
          aria-label={caption}
          onClick={() => setOpen(false)}
          className="fixed inset-0 z-50 bg-slate-950/80 backdrop-blur-xs flex items-center justify-center p-4 sm:p-8 print:hidden"
        >
          <div
            onClick={(e) => e.stopPropagation()}
            className="relative max-w-6xl w-full max-h-[92vh] overflow-auto bg-white rounded-lg border border-slate-300 p-4 sm:p-6 shadow-2xl"
          >
            <button
              ref={closeRef}
              type="button"
              onClick={() => setOpen(false)}
              aria-label={closeLabel}
              className="sticky top-0 float-right inline-flex items-center gap-1 rounded-md bg-slate-900 text-white px-2.5 py-1.5 text-xs font-medium hover:bg-slate-700 focus:outline-none focus-visible:ring-2 focus-visible:ring-[#1E3A5F] cursor-pointer"
            >
              <X size={14} aria-hidden="true" />
              {closeLabel}
            </button>
            <div className={`mt-2 clear-both ${minModalWidthClass}`}>{children}</div>
            <p className="mt-3 text-sm leading-relaxed text-slate-700 font-serif border-t border-slate-200 pt-2.5">
              {caption}
            </p>
          </div>
        </div>
      )}
    </>
  );
}
