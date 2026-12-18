import type { Metadata } from "next";
import "./globals.css";
import { Providers } from "./providers";

export const metadata: Metadata = {
  title: "GeoSpatial 3D · AI Platform",
  description:
    "3D Spatial Intelligence Workspace for PostGIS Mapping, 3DGS Reconstruction, Computer Vision, Smart Routing & GeoAdapt Copilot",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className="dark">
      <body className="min-h-screen overflow-hidden bg-slate-950 text-slate-100 antialiased selection:bg-cyan-500/30 selection:text-cyan-100">
        <Providers>{children}</Providers>
      </body>
    </html>
  );
}
