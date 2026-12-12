"use client";

import { useSearchParams } from "next/navigation";
import { useEffect, useState } from "react";
import { AthletePicker } from "@/components/AthletePicker";
import { TimeChart } from "@/components/Charts";
import { api, fmtDate, type AthleteSummary, type Trends } from "@/lib/api";

const RANGES = [30, 60, 120, 180];

export default function TrendsPage() {
  const params = useSearchParams();
  const key = params.get("a") ?? "maya";
  const [days, setDays] = useState(60);
  const [athletes, setAthletes] = useState<AthleteSummary[]>([]);
  const [d, setD] = useState<Trends | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api<AthleteSummary[]>("/athletes").then(setAthletes).catch((e) => setError(String(e.message ?? e)));
  }, []);
  useEffect(() => {
    setD(null);
    api<Trends>(`/athletes/${key}/trends?days=${days}`).then(setD).catch((e) => setError(String(e.message ?? e)));
  }, [key, days]);

  if (error) return <div className="error">Couldn&apos;t reach the Pulse API: {error}</div>;
  const labels = d ? d.dates.map((x) => fmtDate(x)) : [];
  const sickShade = d ? [{ flags: d.sick, className: "shade-sick" }, { flags: d.injured, className: "shade-injured" }] : [];
  const errors = d
    ? d.readiness.map((r, i) => (r != null && d.forecast[i].mid != null ? Math.abs(r - (d.forecast[i].mid as number)) : null)).filter((x): x is number => x != null)
    : [];
  const within = d
    ? d.readiness.filter((r, i) => r != null && d.forecast[i].low != null && r >= (d.forecast[i].low as number) && r <= (d.forecast[i].high as number)).length
    : 0;

  return (
    <>
      <div className="page-head">
        <div>
          <h1>Trends</h1>
          <p>Every morning&apos;s readiness, the physiology behind it, and the training that caused it.</p>
        </div>
        <div className="row">
          {RANGES.map((r) => (
            <button key={r} className={`btn ${r === days ? "primary" : ""}`} onClick={() => setDays(r)}>
              {r} days
            </button>
          ))}
        </div>
      </div>
      <AthletePicker athletes={athletes} active={key} base="/trends" />
      {!d ? (
        <div className="skeleton" />
      ) : (
        <div className="grid">
          <section className="card">
            <div className="row between">
              <div>
                <h2>Readiness vs. the model&apos;s forecast</h2>
                <p className="sub">
                  Each day&apos;s forecast was made the evening before, from that day&apos;s data and the training actually done. Average
                  error over this period: <b>{errors.length ? (errors.reduce((a, b) => a + b, 0) / errors.length).toFixed(1) : "–"} points</b>;{" "}
                  {errors.length ? Math.round((within / errors.length) * 100) : 0}% of days landed inside the 80% range.
                </p>
              </div>
            </div>
            <TimeChart
              labels={labels}
              yDomain={[0, 100]}
              height={240}
              shade={[...sickShade, { flags: d.illness_flag, className: "shade-flag" }]}
              bands={[{ lo: d.forecast.map((f) => f.low), hi: d.forecast.map((f) => f.high), className: "forecast" }]}
              lines={[
                { values: d.forecast.map((f) => f.mid), className: "forecast", dashed: true },
                { values: d.readiness, className: "readiness", dots: days <= 60 },
              ]}
              refLines={[
                { y: 67, label: "ready" },
                { y: 34, label: "recover" },
              ]}
              tooltip={(i) => (
                <>
                  <b>{fmtDate(d.dates[i], { weekday: "short", month: "short", day: "numeric" })}</b>
                  <br />
                  Readiness {d.readiness[i] ?? "–"} · forecast {d.forecast[i].mid ?? "–"} ({d.forecast[i].low}–{d.forecast[i].high})
                  {d.illness_flag[i] && <><br />🤒 illness warning</>}
                  {d.sick[i] && <><br />Sick</>}
                </>
              )}
            />
            <div className="legend">
              <span><i style={{ background: "var(--accent)" }} />Readiness</span>
              <span><i style={{ background: "#e9ecf2" }} />Forecast (80% range shaded)</span>
              <span><i className="box" style={{ background: "rgba(255,107,107,.45)" }} />Illness warning</span>
              <span><i className="box" style={{ background: "rgba(255,107,107,.2)" }} />Sick</span>
              <span><i className="box" style={{ background: "rgba(245,196,81,.25)" }} />Injured</span>
            </div>
          </section>

          <div className="grid two">
            <section className="card">
              <h2>Heart-rate variability</h2>
              <p className="sub">Morning HRV (RMSSD) and your rolling 28-day baseline. Lower than usual means less recovered.</p>
              <TimeChart
                labels={labels}
                height={200}
                shade={sickShade}
                lines={[
                  { values: d.hrv_base, className: "hrv-base", dashed: true },
                  { values: d.hrv, className: "hrv" },
                ]}
                tooltip={(i) => (
                  <>
                    <b>{fmtDate(d.dates[i])}</b> HRV {d.hrv[i]} ms (usual {d.hrv_base[i] ?? "–"})
                  </>
                )}
              />
            </section>
            <section className="card">
              <h2>Resting heart rate</h2>
              <p className="sub">Morning resting HR and baseline. A rise of several beats often comes with fatigue or illness.</p>
              <TimeChart
                labels={labels}
                height={200}
                shade={sickShade}
                lines={[
                  { values: d.rhr_base, className: "rhr-base", dashed: true },
                  { values: d.rhr, className: "rhr" },
                ]}
                tooltip={(i) => (
                  <>
                    <b>{fmtDate(d.dates[i])}</b> {d.rhr[i]} bpm (usual {d.rhr_base[i] ?? "–"})
                  </>
                )}
              />
            </section>
          </div>

          <section className="card">
            <h2>Training load, fitness and fatigue</h2>
            <p className="sub">Daily load is minutes × effort (session RPE). Fitness and fatigue are its 42- and 7-day weighted averages.</p>
            <TimeChart
              labels={labels}
              height={230}
              shade={sickShade}
              bars={{ values: d.load, className: "bar-load" }}
              lines={[
                { values: d.fitness, className: "fitness" },
                { values: d.fatigue, className: "fatigue" },
              ]}
              tooltip={(i) => (
                <>
                  <b>{fmtDate(d.dates[i], { weekday: "short", month: "short", day: "numeric" })}</b>
                  {d.sessions[i].length ? (
                    d.sessions[i].map((s, k) => (
                      <div key={k}>
                        {s.label} {s.minutes} min @ RPE {s.rpe} → {s.load}
                      </div>
                    ))
                  ) : (
                    <div>Rest day</div>
                  )}
                  <div className="faint">fitness {d.fitness[i]} · fatigue {d.fatigue[i]}</div>
                </>
              )}
            />
            <div className="legend">
              <span><i className="box" style={{ background: "rgba(255,159,90,.6)" }} />Daily load</span>
              <span><i style={{ background: "var(--ready)" }} />Fitness (42-day)</span>
              <span><i style={{ background: "var(--load)" }} />Fatigue (7-day)</span>
            </div>
          </section>

          <div className="grid two">
            <section className="card">
              <h2>Acute:chronic load ratio</h2>
              <p className="sub">Last 7 days vs. your 4-week average. Spikes above ~1.3–1.5 are associated with more injuries.</p>
              <TimeChart
                labels={labels}
                height={200}
                shade={sickShade}
                refBand={{ lo: 0.8, hi: 1.3, label: "sweet spot 0.8–1.3" }}
                lines={[{ values: d.acwr, className: "acwr" }]}
                yFormat={(v) => v.toFixed(1)}
                tooltip={(i) => (
                  <>
                    <b>{fmtDate(d.dates[i])}</b> ratio {d.acwr[i]?.toFixed(2) ?? "–"}
                  </>
                )}
              />
            </section>
            <section className="card">
              <h2>Sleep</h2>
              <p className="sub">Hours slept vs. your sleep need ({d.sleep_need.toFixed(1)} h).</p>
              <TimeChart
                labels={labels}
                height={200}
                bars={{ values: d.sleep, className: "bar-sleep" }}
                refLines={[{ y: d.sleep_need, label: "need" }]}
                yFormat={(v) => v.toFixed(0)}
                tooltip={(i) => (
                  <>
                    <b>{fmtDate(d.dates[i])}</b> {d.sleep[i]} h
                  </>
                )}
              />
            </section>
          </div>
        </div>
      )}
    </>
  );
}
