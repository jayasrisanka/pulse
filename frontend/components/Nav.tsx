"use client";

import Link from "next/link";
import { usePathname, useSearchParams } from "next/navigation";

const LINKS = [
  { href: "/", label: "Today" },
  { href: "/trends", label: "Trends" },
  { href: "/live", label: "Live activity" },
  { href: "/model", label: "Model report" },
];

export function Nav() {
  const path = usePathname();
  const params = useSearchParams();
  const a = params.get("a");
  return (
    <nav className="nav">
      <Link href="/" className="brand">
        <svg width="22" height="22" viewBox="0 0 32 32" aria-hidden>
          <path d="M3 17h6l3-7 5 14 3-7h9" fill="none" stroke="currentColor" strokeWidth="3" strokeLinecap="round" strokeLinejoin="round" />
        </svg>
        Pulse <small>recovery &amp; activity intelligence</small>
      </Link>
      <div className="nav-links">
        {LINKS.map((l) => (
          <Link
            key={l.href}
            href={a && (l.href === "/" || l.href === "/trends") ? `${l.href}?a=${a}` : l.href}
            className={path === l.href ? "active" : ""}
          >
            {l.label}
          </Link>
        ))}
      </div>
    </nav>
  );
}
