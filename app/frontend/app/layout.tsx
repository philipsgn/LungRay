import type { Metadata, Viewport } from "next";
import "./globals.css";
import localFont from "next/font/local";
import { LocaleProvider } from "./lib/locale";

const workstationFont = localFont({ src: "./fonts/GeistVF.woff", display: "swap" });

export const metadata: Metadata = {
  title: "LungRay · CXR Diagnostics",
  description: "Chest Radiography Diagnostics & Visual Localization",
  other: {
    "mobile-web-app-capable": "yes",
  },
};

export const viewport: Viewport = {
  width: "device-width",
  initialScale: 1,
  viewportFit: "cover",
  themeColor: "#070B12",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="vi">
      <body className={`${workstationFont.className} antialiased min-h-screen`}><LocaleProvider>{children}</LocaleProvider></body>
    </html>
  );
}
