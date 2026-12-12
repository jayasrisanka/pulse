"use client";

import { useSearchParams } from "next/navigation";
import { useEffect, useState } from "react";
import { AthletePicker } from "@/components/AthletePicker";
import { AcwrGauge, RangeBar, Ring } from "@/components/Charts";
import { Markdown } from "@/components/Markdown";
import { api, fmtDate, type AthleteSummary, type CoachNote, type Today, ZONE_LABEL } from "@/lib/api";

function signed(n: number) {
  return n > 0 ? `+${n}` : `${n}`;
}

export default function TodayPage() {
  const params = useSearchParams();
  const [athletes, setAthletes] = useState<AthleteSummary[]>([]);
  const [data, setData] = useState<Today | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [coach, setCoach] = useState<CoachNote | null>(null);
  const [writing, setWriting] = useState(false);
  const key = params.get("a") ?? "maya";

  useEffect(() => {
    api<AthleteSummary[]>("/athletes").then(setAthletes).catch((e) => setError(String(e.message ?? e)));
  }, []);
  useEffect(() => {
    setData(null);
    setCoach(null);
    api<Today>(`/athletes/${key}/today`)
      .then((d) => {
        setData(d);
        setCoach(d.coach);
      })
      .catch((e) => setError(String(e.message ?? e)));
  }, [key]);

  const askCoach = async () => {
    setWriting(true);
    try {
      setCoach(await api<CoachNote>(`/athletes/${key}/coach`, { method: "POST" }));
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setWriting(false);
    }
  };

  if (error) return <div className="error">Couldn&apos;t reach the Pulse API: {error}</div>;

  return (
    <>
      <div className="page-head">
        <div>
          <h1>{data ? `Good morning, ${data.athlete.name}` : "Today"}</h1>
          <p>{data ? `${fmtDate(data.date, { weekday: "long", month: "long", day: "numeric" })} · ${data.athlete.persona}` : " "}</p>
        </div>
      </div>
      <AthletePicker athletes={athletes} active={key} base="/" />
      {!data ? (
        <div className="skeleton" />
      ) : (
        <div className="grid today-grid">
          <div className="grid">
            <section className="card readiness-card">
              <Ring score={data.readiness.score} zone={data.readiness.zone} />
              <div className={`zone c-${data.readiness.zone}`}>{ZONE_LABEL[data.readiness.zone]}</div>
              <div className="meta">
                <span>Yesterday {data.readiness.yesterday ?? "–"}</span>
                <span>7-day avg {data.readiness.week_avg ?? "–"}</span>
              </div>
              <div className="drivers">
                {data.readiness.drivers.map((d) => (
                  <div key={d.key} className="driver">
                    <span className="name">{d.label}</span>
                    <span className={`pts ${d.points > 1 ? "pos" : d.points < -1 ? "neg" : "zero"}`}>{signed(d.points)}</span>
                    <span className="val">
                      {d.value} <small>{d.unit} · usual {d.baseline}</small>
                    </span>
                  </div>
                ))}
              </div>
              <p className="note">
                Readiness compares this morning&apos;s HRV, resting heart rate and sleep with your own last 28 days. Points show how
                much each one moves the score.
              </p>
            </section>

            <section className="card">
              <h2>Training load</h2>
              <p className="sub">Last 7 days vs. your 4-week average (acute:chronic ratio)</p>
              <AcwrGauge value={data.training.acwr} />
              <div className="stat-row">
                <div className="stat">
                  <div className="k">Fitness</div>
                  <div className="v">
                    {data.training.fitness} <small>load/day</small>
                  </div>
                </div>
                <div className="stat">
                  <div className="k">Fatigue</div>
                  <div className="v">
                    {data.training.fatigue} <small>load/day</small>
                  </div>
                </div>
                <div className="stat">
                  <div className="k">Trained</div>
                  <div className="v">
                    {data.training.days_trained_7} <small>of 7 days</small>
                  </div>
                </div>
                <div className="stat">
                  <div className="k">Last session</div>
                  <div className="v" style={{ fontSize: 15 }}>
                    {data.training.last_session ? (
                      <>
                        {data.training.last_session.types.join(" + ")} <small>{data.training.last_session.minutes} min</small>
                      </>
                    ) : (
                      "–"
                    )}
                  </div>
                </div>
              </div>
            </section>
          </div>

          <div className="grid">
            {data.illness.flag && (
              <div className="alert">
                <span className="icon">🤒</span>
                <div>
                  <b>Early illness warning.</b> Resting heart rate is {data.illness.rhr_above != null ? `${data.illness.rhr_above} bpm above` : "above"} your
                  normal and HRV is {data.illness.hrv_change_pct != null ? `${Math.abs(data.illness.hrv_change_pct)}% below` : "below"} it, on two
                  mornings in a row, with no hard training to explain it. This pattern often shows up a day or two before symptoms.
                </div>
              </div>
            )}

            <section className="card">
              <h2>Plan for today</h2>
              <p className="sub">Each option is scored by what it would do to tomorrow&apos;s readiness, your load ratio and your 7-day injury risk.</p>
              <div className="options-head">
                <span>Option</span>
                <span>Tomorrow&apos;s readiness</span>
                <span>Load ratio</span>
                <span>Injury risk</span>
              </div>
              <div className="options">
                {data.options.map((o) => (
                  <div key={o.key} className={`option ${o.recommended ? "rec" : ""}`}>
                    <div>
                      <div className="title">
                        {o.label} {o.recommended && <span className="badge">Recommended</span>}
                      </div>
                      <div className="detail">{o.detail}</div>
                    </div>
                    <div>
                      <RangeBar {...o.forecast} />
                      <div className="rb-labels">
                        <span>{o.forecast.low}</span>
                        <b style={{ color: "var(--ink)" }}>{o.forecast.mid}</b>
                        <span>{o.forecast.high}</span>
                      </div>
                    </div>
                    <div>
                      <div className={`num ${(o.acwr_after ?? 0) > 1.35 ? "neg" : ""}`}>{o.acwr_after?.toFixed(2) ?? "–"}</div>
                      <div className="lbl">after today</div>
                    </div>
                    <div>
                      <div className={`num ${o.relative_risk > 1.5 ? "neg" : ""}`}>{o.relative_risk.toFixed(1)}×</div>
                      <div className="lbl">vs typical</div>
                    </div>
                  </div>
                ))}
              </div>
              <p className="reason">{data.recommendation.reason}</p>
            </section>

            <div className="grid two">
              <section className="card coach">
                <div className="row between">
                  <h2>Coach</h2>
                  <button className="btn primary" onClick={askCoach} disabled={writing}>
                    {writing ? "Writing…" : coach ? "Rewrite" : "✦ Get today's advice"}
                  </button>
                </div>
                {coach ? (
                  <>
                    <div className="md" style={{ marginTop: 12 }}>
                      <Markdown text={coach.note} />
                    </div>
                    <p className="note">Written by {coach.model}. Training guidance, not medical advice.</p>
                  </>
                ) : (
                  <p className="sub" style={{ marginTop: 10 }}>
                    A plain-English summary of today&apos;s numbers and plan. Pulse&apos;s models make the recommendation; the AI coach
                    explains it.
                  </p>
                )}
              </section>

              <section className="card">
                <h2>Injury risk, next 7 days</h2>
                <p className="sub">If you do the planned session, compared with a typical athlete-week</p>
                <div className={`risk-big ${data.injury.planned_relative > 1.5 ? "neg" : data.injury.planned_relative < 0.9 ? "pos" : ""}`}>
                  {data.injury.planned_relative.toFixed(1)}×
                </div>
                <div className="muted small">
                  {(data.injury.planned_risk * 100).toFixed(1)}% chance vs. {(data.injury.base_rate_7d * 100).toFixed(1)}% typical
                </div>
                {data.injury.drivers.length > 0 && (
                  <>
                    <div className="timeline-label">What&apos;s pushing it up</div>
                    <ul className="list">
                      {data.injury.drivers.map((d) => (
                        <li key={d.feature}>{d.text}</li>
                      ))}
                    </ul>
                  </>
                )}
                <p className="note">A risk estimate from training patterns, not a diagnosis.</p>
              </section>
            </div>
          </div>
        </div>
      )}
    </>
  );
}
