import type { Metadata } from "next";
import { Suspense, type ReactNode } from "react";
import { Nav } from "@/components/Nav";
import "./globals.css";

export const metadata: Metadata = {
  title: "Pulse: recovery and activity intelligence",
  description: "Readiness, injury risk and illness warnings from wearable data, plus deep-learning activity recognition.",
};

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en">
      <body>
        <Suspense>
          <Nav />
        </Suspense>
        <main className="main">
          <Suspense fallback={<div className="skeleton" />}>{children}</Suspense>
        </main>
      </body>
    </html>
  );
}
