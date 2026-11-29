import type { Metadata, Viewport } from "next";
import "./globals.css";
import localFont from "next/font/local";

const workstationFont = localFont({ src: "./fonts/GeistVF.woff", display: "swap" });

export const metadata: Metadata = {
  title: "LungRay · CXR Diagnostics",
  description: "Chest Radiography Diagnostics & Visual Localization",
  appleWebApp: {
    capable: true,
    title: "LungRay",
    statusBarStyle: "black-translucent",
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
    <html lang="en">
      <body className={`${workstationFont.className} antialiased min-h-screen`}>{children}</body>
    </html>
  );
}
