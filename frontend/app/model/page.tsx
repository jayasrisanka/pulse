"use client";

import { useEffect, useState } from "react";
import { Heatmap, TimeChart } from "@/components/Charts";
import { ACTIVITY_COLOR, ACTIVITY_LABEL, api } from "@/lib/api";

type Metrics = {
  activities: string[];
  trained_in_seconds: number;
  activity: {
    windows: { train: number; validation: number; test: number };
    subjects: { train: number; validation: number; test: number };
    cnn: { accuracy: number; macro_f1: number };
    baseline: { accuracy: number; macro_f1: number };
    cnn_no_augmentation?: { accuracy: number; macro_f1: number };
    per_class_f1: Record<string, number>;
    confusion: number[][];
    history: { epoch: number; loss: number; val_accuracy: number }[];
    parameters: number;
    workouts: { recordings: number; second_accuracy_raw: number; second_accuracy_smoothed: number; exact_segment_count: number };
    reps: { sets: number; mae: number; exact: number; within_one: number; mae_by_exercise: Record<string, number> };
    latency_ms: number;
  };
  recovery: {
    athletes: { train: number; test: number; days_each: number };
    forecast: { test_days: number; mae: number; mae_persistence: number; mae_7day_mean: number; interval_coverage_80: number; interval_width: number };
    injury: {
      test_days: number;
      base_rate_7d: number;
      roc_auc: number;
      roc_auc_acwr: number;
      pr_auc: number;
      pr_auc_acwr: number;
      top_decile_lift: number;
      acwr_rule_lift: number | null;
      acwr_rule_share_flagged: number;
      calibration: { decile: number; predicted: number; observed: number }[];
    };
    illness: {
      episodes: number;
      caught_before_symptoms: number;
      false_alarms_per_athlete_month: number;
      threshold: number;
      sweep: { threshold: number; caught_before_symptoms: number; false_alarms_per_athlete_month: number }[];
    };
  };
};

const pct = (v: number, d = 1) => `${(v * 100).toFixed(d)}%`;

function HBars({ rows, max, fmt }: { rows: { label: string; value: number; color: string }[]; max: number; fmt: (v: number) => string }) {
  return (
    <div className="hbars">
      {rows.map((r) => (
        <div key={r.label} className="hbar">
          <span>{r.label}</span>
          <span className="track">
            <span className="fill" style={{ width: `${(r.value / max) * 100}%`, background: r.color, display: "block" }} />
          </span>
          <span className="val">{fmt(r.value)}</span>
        </div>
      ))}
    </div>
  );
}

export default function ModelPage() {
  const [m, setM] = useState<Metrics | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    api<Metrics>("/model").then(setM).catch((e) => setError(String(e.message ?? e)));
  }, []);
  if (error) return <div className="error">Couldn&apos;t reach the Pulse API: {error}</div>;
  if (!m) return <div className="skeleton" />;
  const a = m.activity;
  const r = m.recovery;
  const labels = m.activities.map((x) => ACTIVITY_LABEL[x]);

  return (
    <>
      <div className="page-head">
        <div>
          <h1>Model report</h1>
          <p>
            How well each model works on people and athletes it never saw during training. All data is simulated, so treat these
            numbers as a demonstration of method, not of real-world accuracy.
          </p>
        </div>
      </div>

      <div className="kpis">
        <div className="kpi">
          <div className="k">Activity recognition (8 classes)</div>
          <div className="v">{pct(a.cnn.accuracy)}</div>
          <div className="d">CNN on 8 unseen people · features + boosting: {pct(a.baseline.accuracy)}</div>
        </div>
        <div className="kpi">
          <div className="k">Rep counting</div>
          <div className="v">±{a.reps.mae.toFixed(1)}</div>
          <div className="d">mean reps off · {pct(a.reps.within_one, 0)} within one rep</div>
        </div>
        <div className="kpi">
          <div className="k">Next-day readiness forecast</div>
          <div className="v">{r.forecast.mae.toFixed(1)} pts</div>
          <div className="d">average error · &quot;same as today&quot;: {r.forecast.mae_persistence.toFixed(1)}</div>
        </div>
        <div className="kpi">
          <div className="k">7-day injury risk</div>
          <div className="v">{r.injury.roc_auc.toFixed(2)}</div>
          <div className="d">ROC-AUC · load ratio alone: {r.injury.roc_auc_acwr.toFixed(2)}</div>
        </div>
      </div>

      <h2 style={{ margin: "26px 0 12px" }}>Activity recognition</h2>
      <div className="grid two">
        <section className="card">
          <h2>Accuracy on unseen people</h2>
          <p className="sub">
            {a.subjects.train} people for training, {a.subjects.validation} for early stopping, {a.subjects.test} held out for testing. Splitting by
            person (not by window) is what makes this an honest test.
          </p>
          <HBars
            max={1}
            fmt={(v) => pct(v)}
            rows={[
              { label: "Features + gradient boosting", value: a.baseline.accuracy, color: "#5b6270" },
              ...(a.cnn_no_augmentation ? [{ label: "CNN, no augmentation", value: a.cnn_no_augmentation.accuracy, color: "#7cc4ff" }] : []),
              { label: "CNN + augmentation", value: a.cnn.accuracy, color: "var(--accent)" },
            ]}
          />
          <p className="note">
            Augmentation randomly rotates, mirrors and rescales each training window to mimic how differently people wear a watch (tilt,
            face on the inside of the wrist, left vs. right hand).
            {a.cnn_no_augmentation &&
              ` It adds ${((a.cnn.accuracy - a.cnn_no_augmentation.accuracy) * 100).toFixed(1)} points on people the model hasn't seen.`}{" "}
            Model size: {a.parameters.toLocaleString()} parameters · {a.latency_ms} ms per window on one CPU core.
          </p>
        </section>
        <section className="card">
          <h2>Per-activity F1</h2>
          <p className="sub">Walking vs. stair climbing and cycling vs. rest are the hard pairs, as they are with real wrist data.</p>
          <HBars
            max={1}
            fmt={(v) => v.toFixed(3)}
            rows={m.activities.map((k) => ({ label: ACTIVITY_LABEL[k], value: a.per_class_f1[k], color: ACTIVITY_COLOR[k] }))}
          />
        </section>
      </div>

      <div className="grid two" style={{ marginTop: 16 }}>
        <section className="card">
          <h2>Confusion matrix (% of each true activity)</h2>
          <p className="sub">Rows are what people were doing; columns are what the CNN predicted for each 2.56 s window.</p>
          <Heatmap matrix={a.confusion} labels={labels} />
        </section>
        <div className="grid">
          <section className="card">
            <h2>From windows to workouts</h2>
            <p className="sub">
              On {a.workouts.recordings} full multi-activity workouts by new people, smoothing the per-window predictions with a sticky hidden Markov
              model (Viterbi) removes short false switches.
            </p>
            <HBars
              max={1}
              fmt={(v) => pct(v)}
              rows={[
                { label: "Raw window predictions", value: a.workouts.second_accuracy_raw, color: "#5b6270" },
                { label: "After HMM smoothing", value: a.workouts.second_accuracy_smoothed, color: "var(--accent)" },
              ]}
            />
            <p className="note">Share of seconds labelled with the right activity. {pct(a.workouts.exact_segment_count, 0)} of workouts came out with exactly the right number of segments.</p>
          </section>
          <section className="card">
            <h2>Rep counting</h2>
            <p className="sub">
              Band-pass filter, principal component, autocorrelation for the rep period, then peak counting. Tested on {a.reps.sets} sets.
            </p>
            <HBars
              max={Math.max(1, ...Object.values(a.reps.mae_by_exercise))}
              fmt={(v) => `±${v.toFixed(2)}`}
              rows={Object.entries(a.reps.mae_by_exercise).map(([k, v]) => ({ label: ACTIVITY_LABEL[k], value: v, color: ACTIVITY_COLOR[k] }))}
            />
          </section>
          <section className="card">
            <h2>Training curve</h2>
            <TimeChart
              labels={a.history.map((h) => `${h.epoch}`)}
              height={150}
              yDomain={[0.5, 1]}
              yFormat={(v) => `${Math.round(v * 100)}%`}
              lines={[{ values: a.history.map((h) => h.val_accuracy), className: "readiness", dots: true }]}
              tooltip={(i) => (
                <>
                  Epoch {a.history[i].epoch}: validation {pct(a.history[i].val_accuracy)} · loss {a.history[i].loss}
                </>
              )}
            />
            <p className="note">Validation accuracy by epoch; the best epoch is kept.</p>
          </section>
        </div>
      </div>

      <h2 style={{ margin: "30px 0 12px" }}>Recovery models</h2>
      <p className="muted" style={{ marginTop: -6 }}>
        Trained on {r.athletes.train} simulated athletes × {r.athletes.days_each} days; tested on {r.athletes.test} different athletes.
      </p>
      <div className="grid three">
        <section className="card">
          <h2>Readiness forecast</h2>
          <p className="sub">Predicting tomorrow&apos;s readiness (0–100) from today&apos;s data and today&apos;s training. Lower is better.</p>
          <HBars
            max={r.forecast.mae_persistence}
            fmt={(v) => v.toFixed(1)}
            rows={[
              { label: "Same as today", value: r.forecast.mae_persistence, color: "#5b6270" },
              { label: "Last 7-day average", value: r.forecast.mae_7day_mean, color: "#7cc4ff" },
              { label: "Gradient boosting", value: r.forecast.mae, color: "var(--accent)" },
            ]}
          />
          <p className="note">
            Quantile models give an 80% range: it contained the actual value {pct(r.forecast.interval_coverage_80)} of the time (target 80%), with an
            average width of {r.forecast.interval_width} points.
          </p>
        </section>
        <section className="card">
          <h2>Injury risk calibration</h2>
          <p className="sub">Predicted vs. observed 7-day injury rate by risk decile (logistic regression).</p>
          <TimeChart
            labels={r.injury.calibration.map((c) => `D${c.decile}`)}
            height={180}
            yFormat={(v) => `${(v * 100).toFixed(0)}%`}
            lines={[
              { values: r.injury.calibration.map((c) => c.predicted), className: "forecast", dots: true },
              { values: r.injury.calibration.map((c) => c.observed), className: "readiness", dots: true },
            ]}
            tooltip={(i) => (
              <>
                Decile {r.injury.calibration[i].decile}: predicted {pct(r.injury.calibration[i].predicted)}, observed {pct(r.injury.calibration[i].observed)}
              </>
            )}
          />
          <div className="legend">
            <span><i style={{ background: "#e9ecf2" }} />Predicted</span>
            <span><i style={{ background: "var(--accent)" }} />Observed</span>
          </div>
          <p className="note">
            ROC-AUC {r.injury.roc_auc} vs. {r.injury.roc_auc_acwr} for the load ratio alone; PR-AUC {r.injury.pr_auc} vs. {r.injury.pr_auc_acwr} (base
            rate {pct(r.injury.base_rate_7d)}). The riskiest 10% of days carry {r.injury.top_decile_lift}× the average risk. Injury prediction is
            noisy in real life too; the value is in ranking risk, not certainty.
          </p>
        </section>
        <section className="card">
          <h2>Illness early warning</h2>
          <p className="sub">Resting HR up and HRV down over two mornings, unexplained by a hard session. The threshold trades early catches against false alarms.</p>
          <table className="tbl">
            <thead>
              <tr>
                <th>Threshold</th>
                <th>Caught before symptoms</th>
                <th>False alarms / month</th>
              </tr>
            </thead>
            <tbody>
              {r.illness.sweep.map((s) => (
                <tr key={s.threshold} className={s.threshold === r.illness.threshold ? "hl" : ""}>
                  <td>
                    {s.threshold}
                    {s.threshold === r.illness.threshold ? " ✓" : ""}
                  </td>
                  <td>{pct(s.caught_before_symptoms, 0)}</td>
                  <td>{s.false_alarms_per_athlete_month.toFixed(2)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="note">
            {r.illness.episodes} illness episodes in held-out athletes. Pulse uses {r.illness.threshold}: about half of illnesses flagged a day ahead at
            roughly one false alarm per athlete-month, similar to what published wearable studies report.
          </p>
        </section>
      </div>
    </>
  );
}
