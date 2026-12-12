"use client";

import Link from "next/link";
import type { AthleteSummary } from "@/lib/api";

export function AthletePicker({ athletes, active, base }: { athletes: AthleteSummary[]; active: string; base: string }) {
  return (
    <div className="athletes">
      {athletes.map((a) => (
        <Link key={a.key} href={`${base}?a=${a.key}`} className={`athlete-chip ${a.key === active ? "active" : ""}`} scroll={false}>
          <span className={`mini bg-${a.zone}`}>{a.readiness}</span>
          <span className="who">
            <b>{a.name}</b>
            {a.illness_flag ? " 🤒" : ""}
            <span>{a.tag}</span>
          </span>
        </Link>
      ))}
    </div>
  );
}
