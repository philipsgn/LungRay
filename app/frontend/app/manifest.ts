import type { MetadataRoute } from "next";

export default function manifest(): MetadataRoute.Manifest {
  return {
    name: "LungRay CXR Diagnostics",
    short_name: "LungRay",
    description: "Multi-Task Chest Radiograph Diagnostics, WSOL Localization & Clinical RAG",
    start_url: "/",
    display: "standalone",
    background_color: "#070B12",
    theme_color: "#0A7A74",
    icons: [
      {
        src: "/brand-icon.png",
        sizes: "128x128",
        type: "image/png",
      },
    ],
  };
}
