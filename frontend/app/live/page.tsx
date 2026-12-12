"use client";

import { useEffect, useRef, useState } from "react";
import { TimeChart } from "@/components/Charts";
import { ACTIVITY_COLOR, ACTIVITY_LABEL, API_URL, api, type Recognition, type Segment, type Workout } from "@/lib/api";

type Tick = {
  t: number;
  acc: number[][];
  current?: string;
  confidence?: number;
  proba?: Record<string, number>;
  reps?: number | null;
  segment_start?: number;
  truth?: string | null;
};

const REP_ACTIVITIES = new Set(["squats", "push_ups", "jumping_jacks"]);
const WINDOW_S = 12;

function Timeline({ segments, total, cursor }: { segments: Segment[]; total: number; cursor?: number }) {
  return (
    <div className="timeline">
      {segments.map((s, i) => (
        <div
          key={i}
          className="seg"
          title={`${ACTIVITY_LABEL[s.activity]} ${s.start.toFixed(0)}–${s.end.toFixed(0)} s${s.reps ? ` · ${s.reps} reps` : ""}`}
          style={{ left: `${(s.start / total) * 100}%`, width: `${((s.end - s.start) / total) * 100}%`, background: ACTIVITY_COLOR[s.activity] }}
        />
      ))}
      {cursor != null && <div className="cursor" style={{ left: `${(cursor / total) * 100}%` }} />}
    </div>
  );
}

function grow(list: Segment[], activity: string | null | undefined, t: number, step: number): Segment[] {
  if (!activity) return list;
  const last = list[list.length - 1];
  if (last && last.activity === activity) return [...list.slice(0, -1), { ...last, end: t }];
  return [...list, { activity, start: last ? last.end : Math.max(t - step, 0), end: t, reps: null }];
}

function Legend() {
  return (
    <div className="legend">
      {Object.entries(ACTIVITY_LABEL).map(([k, v]) => (
        <span key={k}>
          <i className="box" style={{ background: ACTIVITY_COLOR[k] }} />
          {v}
        </span>
      ))}
    </div>
  );
}

function Summary({ r }: { r: Recognition }) {
  const truthReps = (r.truth ?? []).filter((s) => s.reps != null);
  return (
    <div className="seg-list">
      {r.segments.map((s, i) => {
        const truth = r.truth?.find((t) => t.activity === s.activity && t.start < s.end && t.end > s.start && t.reps != null);
        return (
          <div key={i} className="seg-row">
            <span className="sw" style={{ background: ACTIVITY_COLOR[s.activity] }} />
            <span>
              {ACTIVITY_LABEL[s.activity]}{" "}
              <span className="faint mono tiny">
                {s.start.toFixed(0)}–{s.end.toFixed(0)} s
              </span>
            </span>
            <span className="mono">{s.reps != null ? `${s.reps} reps` : ""}</span>
            <span className="mono faint tiny">{truth && truthReps.length ? `actual ${truth.reps}` : s.confidence != null ? `${Math.round(s.confidence * 100)}%` : ""}</span>
          </div>
        );
      })}
    </div>
  );
}

export default function LivePage() {
  const [workouts, setWorkouts] = useState<Workout[]>([]);
  const [workout, setWorkout] = useState("circuit");
  const [speed, setSpeed] = useState(4);
  const [running, setRunning] = useState(false);
  const [total, setTotal] = useState(1);
  const [tick, setTick] = useState<Tick | null>(null);
  const [signal, setSignal] = useState<number[][]>([]);
  const [predicted, setPredicted] = useState<Segment[]>([]);
  const [truth, setTruth] = useState<Segment[]>([]);
  const [result, setResult] = useState<Recognition | null>(null);
  const [upload, setUpload] = useState<Recognition | null>(null);
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const es = useRef<EventSource | null>(null);

  useEffect(() => {
    api<Workout[]>("/live/workouts").then(setWorkouts).catch((e) => setError(String(e.message ?? e)));
    return () => es.current?.close();
  }, []);

  const start = () => {
    es.current?.close();
    setRunning(true);
    setTick(null);
    setSignal([]);
    setPredicted([]);
    setTruth([]);
    setResult(null);
    setError(null);
    const source = new EventSource(`${API_URL}/live/stream?workout=${workout}&speed=${speed}`);
    es.current = source;
    source.addEventListener("start", (e) => setTotal(JSON.parse((e as MessageEvent).data).seconds));
    source.addEventListener("tick", (e) => {
      const d: Tick = JSON.parse((e as MessageEvent).data);
      setTick(d);
      setSignal((s) => [...s, ...d.acc].slice(-WINDOW_S * 10));
      setPredicted((p) => grow(p, d.current, d.t, 0.5));
      setTruth((p) => grow(p, d.truth, d.t, 0.5));
    });
    source.addEventListener("done", (e) => {
      setResult(JSON.parse((e as MessageEvent).data));
      setRunning(false);
      source.close();
    });
    source.onerror = () => {
      setRunning(false);
      source.close();
    };
  };
  const stop = () => {
    es.current?.close();
    setRunning(false);
  };

  const onFile = async (f: File | undefined) => {
    if (!f) return;
    setUploading(true);
    setError(null);
    setUpload(null);
    const body = new FormData();
    body.append("file", f);
    try {
      setUpload(await api<Recognition>("/recognize", { method: "POST", body }));
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setUploading(false);
    }
  };

  const current = tick?.current;
  const probs = tick?.proba ? Object.entries(tick.proba).sort((a, b) => b[1] - a[1]) : [];
  const t0 = tick ? tick.t - signal.length / 10 : 0;
  const sigLabels = signal.map((_, i) => `${Math.round(t0 + i / 10)}s`);
  const selected = workouts.find((w) => w.key === workout);

  return (
    <>
      <div className="page-head">
        <div>
          <h1>Live activity recognition</h1>
          <p>
            A 1D convolutional network reads 2.56-second windows of watch motion (accelerometer + gyroscope at 50 Hz), a hidden Markov
            filter smooths its guesses, and a signal-processing rep counter tracks strength sets. The person in these recordings was never
            seen during training.
          </p>
        </div>
      </div>

      <section className="card" style={{ marginBottom: 16 }}>
        <div className="row between">
          <div className="row">
            <select value={workout} onChange={(e) => setWorkout(e.target.value)} disabled={running}>
              {workouts.map((w) => (
                <option key={w.key} value={w.key}>
                  {w.name} ({Math.round(w.seconds / 60)} min)
                </option>
              ))}
            </select>
            <select value={speed} onChange={(e) => setSpeed(Number(e.target.value))} disabled={running}>
              {[1, 2, 4, 8, 16].map((s) => (
                <option key={s} value={s}>
                  {s}× speed
                </option>
              ))}
            </select>
            {running ? (
              <button className="btn" onClick={stop}>
                ■ Stop
              </button>
            ) : (
              <button className="btn primary" onClick={start}>
                ▶ Start workout
              </button>
            )}
          </div>
          <a className="btn" href={`${API_URL}/live/${workout}.csv`}>
            Download this recording (CSV)
          </a>
        </div>
        {selected && <p className="note">Includes: {selected.activities.map((a) => ACTIVITY_LABEL[a]).join(", ")}</p>}
      </section>

      {error && <div className="error" style={{ marginBottom: 16 }}>{error}</div>}

      <div className="grid live-grid">
        <div className="grid">
          <section className="card">
            <h2>Watch accelerometer</h2>
            <p className="sub">Last {WINDOW_S} seconds, three axes in g (gravity included)</p>
            {signal.length > 1 ? (
              <TimeChart
                labels={sigLabels}
                height={210}
                yDomain={[-3, 3]}
                yFormat={(v) => v.toFixed(0)}
                lines={[
                  { values: signal.map((s) => s[0]), className: "hrv" },
                  { values: signal.map((s) => s[1]), className: "fitness" },
                  { values: signal.map((s) => s[2]), className: "fatigue" },
                ]}
              />
            ) : (
              <div className="dropzone">Press Start to stream a recorded workout through the model.</div>
            )}
            <div className="timeline-label">Pulse (live, smoothed)</div>
            <Timeline segments={predicted} total={total} cursor={tick?.t} />
            <div className="timeline-label">What actually happened</div>
            <Timeline segments={truth} total={total} cursor={tick?.t} />
            <Legend />
          </section>

          {result && (
            <section className="card">
              <div className="row between">
                <h2>Workout summary</h2>
                {result.accuracy != null && (
                  <span className="mono">
                    <b className="pos">{(result.accuracy * 100).toFixed(1)}%</b> <span className="muted">of seconds labelled correctly</span>
                  </span>
                )}
              </div>
              <p className="sub">
                After the workout, Pulse re-runs the whole recording with Viterbi smoothing, which can also look ahead. Estimated load:{" "}
                {result.summary.estimated_load} (minutes × typical effort per activity).
              </p>
              <div className="timeline-label">Pulse</div>
              <Timeline segments={result.segments} total={total} />
              <div className="timeline-label">Actual</div>
              <Timeline segments={result.truth ?? []} total={total} />
              <Summary r={result} />
            </section>
          )}
        </div>

        <div className="grid">
          <section className="card">
            <h2>Right now</h2>
            <div className="now">
              <div className="act" style={{ color: current ? ACTIVITY_COLOR[current] : "var(--faint)" }}>
                {current ? ACTIVITY_LABEL[current] : "Waiting…"}
              </div>
              <div className="conf">{tick?.confidence != null ? `${Math.round(tick.confidence * 100)}% confident · ${tick.t.toFixed(0)} s` : " "}</div>
              {current && REP_ACTIVITIES.has(current) && (
                <>
                  <div className="reps">{tick?.reps ?? 0}</div>
                  <div className="muted small">reps this set</div>
                </>
              )}
            </div>
            <div className="probs">
              {probs.map(([k, v]) => (
                <div key={k} className="prob">
                  <span>{ACTIVITY_LABEL[k]}</span>
                  <span className="track">
                    <span className="fill" style={{ width: `${v * 100}%`, background: ACTIVITY_COLOR[k], display: "block" }} />
                  </span>
                  <span className="pct">{Math.round(v * 100)}%</span>
                </div>
              ))}
            </div>
            {probs.length > 0 && <p className="note">Bars are the CNN&apos;s raw output for the latest window; the headline is the smoothed state.</p>}
          </section>

          <section className="card">
            <h2>Try your own recording</h2>
            <p className="sub">
              Upload a CSV with columns <span className="mono">t, acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z</span> from a watch (phone apps such as
              Sensor Logger work too). Units and sample rate are detected and converted.
            </p>
            <input type="file" accept=".csv,text/csv" onChange={(e) => onFile(e.target.files?.[0])} disabled={uploading} />
            {uploading && <p className="muted small">Analysing…</p>}
            {upload && (
              <>
                <p className="note">{upload.recording?.notes.join(" ")}</p>
                <div className="timeline-label">
                  {upload.recording?.seconds}s · {upload.summary.active_min.toFixed(1)} active min
                </div>
                <Timeline segments={upload.segments} total={upload.recording?.seconds ?? 1} />
                <Summary r={upload} />
              </>
            )}
            <p className="note">The model was trained on simulated wrist data, so real recordings, especially from a phone in a pocket, will be less accurate.</p>
          </section>
        </div>
      </div>
    </>
  );
}
