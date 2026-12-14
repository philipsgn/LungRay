"use client";

import { createContext, useContext, useEffect, useState, ReactNode } from "react";

export type Locale = "vi" | "en";
type LocaleContextValue = {
  locale: Locale;
  setLocale: (locale: Locale) => void;
  tr: (vi: string, en: string) => string;
};
const LocaleContext = createContext<LocaleContextValue>({
  locale: "en", setLocale: () => {}, tr: (_vi, en) => en,
});

/** Translate interface copy only; model outputs and medical source extracts stay unchanged. */
export function LocaleProvider({ children }: { children: ReactNode }) {
  const [locale, setLocale] = useState<Locale>("vi");
  const [ready, setReady] = useState(false);
  useEffect(() => {
    try {
      const stored = localStorage.getItem("lungray.ui.locale");
      if (stored === "vi" || stored === "en") setLocale(stored);
    } catch { /* Storage-disabled browsers retain the usable session default. */ }
    setReady(true);
  }, []);
  useEffect(() => {
    document.documentElement.lang = locale;
    if (ready) {
      try { localStorage.setItem("lungray.ui.locale", locale); } catch { /* Optional preference persistence. */ }
    }
  }, [locale, ready]);
  return <LocaleContext.Provider value={{ locale, setLocale, tr: (vi, en) => locale === "vi" ? vi : en }}>{children}</LocaleContext.Provider>;
}

export function useLocale() { return useContext(LocaleContext); }
