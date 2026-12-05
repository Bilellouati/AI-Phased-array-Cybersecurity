import "./globals.css";
import type { Metadata } from "next";

export const metadata: Metadata = {
  title: "ArrayShield – FCNN vs LCMV anti-jamming",
  description: "Neural-network beamformer versus LCMV for an 8-element antenna array under jamming.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
