export const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8300";

export async function api<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_URL}${path}`, { cache: "no-store", ...init });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    } catch {
      /* not JSON */
    }
    throw new Error(detail || `Request failed (${res.status})`);
  }
  return res.json() as Promise<T>;
}

export type Zone = "ready" | "moderate" | "recover";

export type AthleteSummary = {
  key: string;
  name: string;
  persona: string;
  tag: string;
  readiness: number;
  zone: Zone;
  illness_flag: boolean;
};

export type Driver = {
  key: string;
  label: string;
  value: number;
  baseline: number;
  unit: string;
  z: number;
  points: number;
  better: "higher" | "lower";
};

export type Option = {
  key: string;
  label: string;
  detail: string;
  minutes: number;
  rpe: number;
  type: string | null;
  load: number;
  forecast: { low: number; mid: number; high: number };
  acwr_after: number | null;
  injury_risk: number;
  relative_risk: number;
  recommended: boolean;
};

export type CoachNote = { note: string; model: string; created_at: string };

export type Today = {
  athlete: { key: string; name: string; persona: string };
  date: string;
  readiness: { score: number; zone: Zone; drivers: Driver[]; yesterday: number | null; week_avg: number | null };
  training: {
    acwr: number | null;
    acute7: number;
    chronic7: number;
    fitness: number;
    fatigue: number;
    last_session: { date: string; types: string[]; minutes: number; load: number } | null;
    days_trained_7: number;
  };
  illness: { flag: boolean; score: number | null; threshold: number; rhr_above: number | null; hrv_change_pct: number | null };
  injury: {
    base_rate_7d: number;
    planned_risk: number;
    planned_relative: number;
    drivers: { feature: string; text: string; value: number; log_odds: number }[];
  };
  options: Option[];
  recommendation: { key: string; reason: string };
  coach: CoachNote | null;
};

export type Session = { type: string; label: string; minutes: number; rpe: number; load: number };

export type Trends = {
  dates: string[];
  readiness: (number | null)[];
  forecast: { low: number | null; mid: number | null; high: number | null }[];
  hrv: number[];
  hrv_base: (number | null)[];
  rhr: number[];
  rhr_base: (number | null)[];
  sleep: number[];
  load: number[];
  fitness: number[];
  fatigue: number[];
  acwr: (number | null)[];
  sick: boolean[];
  injured: boolean[];
  illness_flag: boolean[];
  sessions: Session[][];
  sleep_need: number;
};

export type Segment = { activity: string; start: number; end: number; confidence?: number; reps: number | null };

export type Recognition = {
  segments: Segment[];
  summary: {
    duration_min: number;
    active_min: number;
    minutes: Record<string, number>;
    reps: Record<string, number>;
    estimated_load: number;
    estimated_rpe: number;
  };
  labels: Record<string, string>;
  activities: string[];
  truth?: Segment[];
  accuracy?: number;
  recording?: { seconds: number; notes: string[] };
  signal?: { hz: number; acc: number[][]; gyro: number[][] };
};

export type Workout = { key: string; name: string; seconds: number; activities: string[] };

export const ZONE_LABEL: Record<Zone, string> = { ready: "Ready to train", moderate: "Take it steady", recover: "Prioritise recovery" };

export const ACTIVITY_COLOR: Record<string, string> = {
  rest: "#5b6270",
  walking: "#7cc4ff",
  running: "#ff8a5c",
  stairs: "#c79bff",
  cycling: "#3ddc97",
  squats: "#ffd166",
  push_ups: "#ff6b9a",
  jumping_jacks: "#4ee1e8",
};

export const ACTIVITY_LABEL: Record<string, string> = {
  rest: "Rest",
  walking: "Walking",
  running: "Running",
  stairs: "Stair climbing",
  cycling: "Cycling",
  squats: "Squats",
  push_ups: "Push-ups",
  jumping_jacks: "Jumping jacks",
};

export const fmtDate = (iso: string, opts: Intl.DateTimeFormatOptions = { month: "short", day: "numeric" }) =>
  new Date(`${iso}T12:00:00`).toLocaleDateString("en-US", opts);
