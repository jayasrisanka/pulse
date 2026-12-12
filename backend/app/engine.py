"""The Pulse service: demo athletes, their 'today' view, trends, the what-if planner, and activity
recognition on recordings."""

from __future__ import annotations

import json
import pickle
from datetime import date
from pathlib import Path

import numpy as np

from . import athletes as A
from . import recovery as R
from .har import Recognizer
from .sensors import ACTIVITIES, FS, LABELS, REP_ACTIVITIES, WORKOUTS, workout

PERSONA_SEED = 7

# Rough session intensity (RPE) per recognised activity, used to estimate training load from a recording.
ACTIVITY_RPE = {
    "rest": 0,
    "walking": 3,
    "stairs": 6,
    "running": 7,
    "cycling": 5,
    "squats": 6,
    "push_ups": 6,
    "jumping_jacks": 7,
}


def _f(x, d=1):
    if x is None or not np.isfinite(x):
        return None
    return int(round(float(x))) if d == 0 else round(float(x), d)


class Pulse:
    def __init__(self, artifacts: Path, end: date | None = None):
        self.recognizer = Recognizer.load(artifacts)
        with open(artifacts / "recovery.pkl", "rb") as fh:
            self.models: R.RecoveryModels = pickle.load(fh)
        self.metrics = json.loads((artifacts / "metrics.json").read_text())
        self.end = end or date.today()
        self.athletes = {p.key: A.simulate(p, 240, seed=PERSONA_SEED, end=self.end) for p in A.PERSONAS}
        self.frames = {k: R.daily_frame(a) for k, a in self.athletes.items()}
        self.coach_notes: dict[str, dict] = {}

    # Athletes ----------------------------------------------------------------------------------

    def _get(self, key: str) -> tuple[dict, dict]:
        if key not in self.athletes:
            raise KeyError(key)
        return self.athletes[key], self.frames[key]

    def list(self) -> list[dict]:
        out = []
        for key, a in self.athletes.items():
            f = self.frames[key]
            score = f["readiness"][-1]
            out.append(
                {
                    "key": key,
                    "name": a["profile"].name,
                    "persona": a["profile"].persona,
                    "tag": a["profile"].tag,
                    "readiness": _f(score, 0),
                    "zone": R.zone(score),
                    "illness_flag": bool(R.illness_flags(a, f)[-1]),
                }
            )
        return out

    def _options(self, a: dict, f: dict) -> list[dict]:
        planned = a["planned_today"]
        typical = a["typical_load"]
        main_type = planned[0].type if planned else "run"
        opts = [{"key": "rest", "label": "Rest day", "detail": "No training", "minutes": 0, "rpe": 0, "type": None}]
        opts.append(
            {
                "key": "easy",
                "label": "Easy session",
                "detail": f"30 min easy {A.SESSION_TYPES[main_type]['label'].lower()}",
                "minutes": 30,
                "rpe": 3,
                "type": main_type,
            }
        )
        if planned:
            minutes = sum(s.minutes for s in planned)
            rpe = sum(s.load for s in planned) / max(minutes, 1)
            detail = " + ".join(
                f"{A.SESSION_TYPES[s.type]['label']} {s.minutes:.0f} min @ RPE {s.rpe:.0f}" for s in planned
            )
            opts.append(
                {
                    "key": "planned",
                    "label": "Planned session",
                    "detail": detail,
                    "minutes": minutes,
                    "rpe": rpe,
                    "type": main_type,
                }
            )
        else:
            opts.append(
                {
                    "key": "planned",
                    "label": "Moderate session",
                    "detail": "No session planned; 45 min @ RPE 5",
                    "minutes": 45,
                    "rpe": 5,
                    "type": main_type,
                }
            )
        hard_min = max(60.0, 1.3 * typical / 7)
        opts.append(
            {
                "key": "hard",
                "label": "Hard session",
                "detail": f"{hard_min:.0f} min @ RPE 8 (intervals or long effort)",
                "minutes": hard_min,
                "rpe": 8,
                "type": main_type,
            }
        )
        return opts

    def evaluate(self, a: dict, f: dict, minutes: float, rpe: float) -> dict:
        t = len(a["dates"]) - 1
        feats = R.features_at(a, f, t, minutes * rpe)
        low, mid, high = self.models.forecast([feats])[0]
        risk = float(self.models.injury_risk([feats])[0])
        return {
            "load": round(minutes * rpe),
            "forecast": {"low": _f(low, 0), "mid": _f(mid, 0), "high": _f(high, 0)},
            "acwr_after": _f(feats["acwr_after"], 2),
            "injury_risk": round(risk, 4),
            "relative_risk": round(risk / self.models.injury_base_rate, 2),
            "_feats": feats,
        }

    def today(self, key: str) -> dict:
        a, f = self._get(key)
        t = len(a["dates"]) - 1
        p = a["profile"]
        score = float(f["readiness"][t])
        z = {"hrv": f["z_hrv"][t], "rhr": f["z_rhr"][t], "sleep": f["z_sleep"][t]}

        def without(name):
            zz = dict(z)
            zz[name] = 0.0
            return float(R.readiness_from_z(zz["hrv"], zz["rhr"], zz["sleep"]))

        hrv_base = float(np.exp(f["hrv_base"][t]))
        drivers = [
            {
                "key": "hrv",
                "label": "Heart-rate variability",
                "value": _f(a["hrv"][t], 0),
                "baseline": _f(hrv_base, 0),
                "unit": "ms",
                "z": _f(z["hrv"], 2),
                "points": _f(score - without("hrv"), 0),
                "better": "higher",
            },
            {
                "key": "rhr",
                "label": "Resting heart rate",
                "value": _f(a["rhr"][t], 0),
                "baseline": _f(f["rhr_base"][t], 0),
                "unit": "bpm",
                "z": _f(z["rhr"], 2),
                "points": _f(score - without("rhr"), 0),
                "better": "lower",
            },
            {
                "key": "sleep",
                "label": "Sleep",
                "value": _f(a["sleep"][t], 1),
                "baseline": _f(p.sleep_need, 1),
                "unit": "h",
                "z": _f(z["sleep"], 2),
                "points": _f(score - without("sleep"), 0),
                "better": "higher",
            },
        ]

        ill_score = R.illness_score(a, f)[t]
        ill_flag = bool(R.illness_flags(a, f)[t])

        options = []
        for o in self._options(a, f):
            ev = self.evaluate(a, f, o["minutes"], o["rpe"])
            feats = ev.pop("_feats")
            options.append(
                {
                    **o,
                    "minutes": round(o["minutes"]),
                    "rpe": round(o["rpe"], 1),
                    **ev,
                    "_drivers": self.models.injury_drivers(feats),
                }
            )
        rec_key, reason, adjusted = self._recommend(a, f, options, score, ill_flag)
        if adjusted:
            options.insert(3, adjusted)
        for o in options:
            o["recommended"] = o["key"] == rec_key
        planned = next(o for o in options if o["key"] == "planned")
        risk_drivers = [d for d in planned["_drivers"] if d["log_odds"] > 0.05][:3]
        for o in options:
            o.pop("_drivers", None)

        load = a["load"]
        return {
            "athlete": {"key": key, "name": p.name, "persona": p.persona},
            "date": a["dates"][t].isoformat(),
            "readiness": {
                "score": round(score),
                "zone": R.zone(score),
                "drivers": drivers,
                "yesterday": _f(f["readiness"][t - 1], 0),
                "week_avg": _f(np.nanmean(f["readiness"][t - 6 : t + 1]), 0),
            },
            "training": {
                "acwr": _f(f["acwr"][t], 2),
                "acute7": round(float(f["acute7"][t])),
                "chronic7": round(float(f["chronic28"][t])),
                "fitness": round(float(f["ctl"][t])),
                "fatigue": round(float(f["atl"][t])),
                "last_session": self._last_session(a),
                "days_trained_7": int((load[t - 7 : t] > 0).sum()),
            },
            "illness": {
                "flag": ill_flag,
                "score": _f(ill_score, 2),
                "threshold": R.ILLNESS_THRESHOLD,
                "rhr_above": _f(a["rhr"][t] - f["rhr_base"][t], 1),
                "hrv_change_pct": _f((a["hrv"][t] / hrv_base - 1) * 100, 0),
            },
            "injury": {
                "base_rate_7d": round(self.models.injury_base_rate, 4),
                "planned_risk": planned["injury_risk"],
                "planned_relative": planned["relative_risk"],
                "drivers": [self._driver_text(d) for d in risk_drivers],
            },
            "options": options,
            "recommendation": {"key": rec_key, "reason": reason},
            "coach": self.coach_notes.get(key),
        }

    @staticmethod
    def _driver_text(d: dict) -> dict:
        text = {
            "acwr_excess": "A sharp jump in training load (ACWR above 1.3)",
            "week_change": "A big increase on last week",
            "monotony": "Very similar load every day (monotony)",
            "load_today_rel": "A big session relative to your fitness",
            "hrv_z3": "HRV below your normal for several days",
            "z_rhr": "Resting heart rate above normal",
            "sleep7_debt": "Short sleep over the past week",
            "recently_injured": "Returning from an injury in the last 60 days",
            "injuries_365": "Previous injuries this year",
        }[d["feature"]]
        return {
            "feature": d["feature"],
            "text": text,
            "value": round(d["value"], 2),
            "log_odds": round(d["log_odds"], 2),
        }

    MIN_FORECAST, MAX_ACWR, MAX_RELATIVE_RISK = 45, 1.35, 2.0

    def _acceptable(self, o: dict) -> bool:
        return (
            o["forecast"]["mid"] >= self.MIN_FORECAST
            and (o["acwr_after"] or 0) <= self.MAX_ACWR
            and o["relative_risk"] <= self.MAX_RELATIVE_RISK
        )

    def _why_not(self, o: dict) -> str:
        if (o["acwr_after"] or 0) > self.MAX_ACWR:
            return (
                f"would push your acute:chronic load ratio to {o['acwr_after']:.2f}; spikes above about 1.3 "
                "are linked to more injuries"
            )
        if o["relative_risk"] > self.MAX_RELATIVE_RISK:
            return f"would put your 7-day injury risk at {o['relative_risk']:.1f}x your usual"
        return f"would likely drop tomorrow's readiness to about {o['forecast']['mid']:.0f}"

    def _recommend(self, a: dict, f: dict, options: list[dict], score: float, ill_flag: bool):
        """Pick the most training that keeps tomorrow's readiness, load ratio and injury risk in range."""
        by = {o["key"]: o for o in options}
        if ill_flag:
            return (
                "rest",
                (
                    "Resting heart rate is up and HRV is down on two mornings running, an early sign of "
                    "illness. Rest today and see how you feel tomorrow."
                ),
                None,
            )
        planned, hard = by["planned"], by["hard"]
        if self._acceptable(planned):
            if score >= 75 and hard["load"] > planned["load"] and self._acceptable(hard):
                return (
                    "planned",
                    "You're well recovered. The planned session fits, and there's room to push the intensity.",
                    None,
                )
            return (
                "planned",
                "You're ready for the planned session, and your training load stays in a safe range.",
                None,
            )
        problem = self._why_not(planned)
        # Find the longest version of the planned session that still passes every check.
        rpe = min(planned["rpe"], 7) if planned["rpe"] else 5
        for frac in (0.8, 0.65, 0.5, 0.4):
            minutes = planned["minutes"] * frac
            if minutes < 30:
                break
            ev = self.evaluate(a, f, minutes, rpe)
            ev.pop("_feats")
            cand = {
                "key": "adjusted",
                "label": "Adjusted session",
                "type": planned["type"],
                "minutes": round(minutes),
                "rpe": round(rpe, 1),
                **ev,
                "detail": f"{A.SESSION_TYPES[planned['type']]['label']} {minutes:.0f} min @ RPE {rpe:.0f}",
            }
            if self._acceptable(cand):
                return "adjusted", f"The planned session {problem}. A shorter version keeps you on track.", cand
        if self._acceptable(by["easy"]):
            return "easy", f"The planned session {problem}. Keep today easy.", None
        rest = by["rest"]
        if (rest["acwr_after"] or 0) > self.MAX_ACWR:
            now = f["acwr"][-1]
            return (
                "rest",
                (
                    f"Your training load over the past week is {now:.1f}x your 4-week average, the kind of "
                    f"spike linked to more injuries, and even a rest day only brings it to "
                    f"{rest['acwr_after']:.1f}. Rest today and build back gradually."
                ),
                None,
            )
        return (
            "rest",
            f"Even an easy session {self._why_not(by['easy'])}. A rest day gives you the best tomorrow.",
            None,
        )

    def _last_session(self, a: dict) -> dict | None:
        for i in range(len(a["dates"]) - 2, -1, -1):
            if a["sessions"][i]:
                s = a["sessions"][i]
                return {
                    "date": a["dates"][i].isoformat(),
                    "types": [A.SESSION_TYPES[x.type]["label"] for x in s],
                    "minutes": round(sum(x.minutes for x in s)),
                    "load": round(sum(x.load for x in s)),
                }
        return None

    def trends(self, key: str, days: int = 90) -> dict:
        a, f = self._get(key)
        n = len(a["dates"])
        lo = max(n - days, 0)
        # Backtest: forecast for each day from the previous day's data and the training actually done.
        feats = [R.features_at(a, f, t - 1, a["load"][t - 1]) for t in range(lo, n)]
        fc = self.models.forecast(feats)
        flags = R.illness_flags(a, f)
        return {
            "dates": [d.isoformat() for d in a["dates"][lo:]],
            "readiness": [_f(v, 0) for v in f["readiness"][lo:]],
            "forecast": [{"low": _f(x[0], 0), "mid": _f(x[1], 0), "high": _f(x[2], 0)} for x in fc],
            "hrv": [_f(v, 0) for v in a["hrv"][lo:]],
            "hrv_base": [_f(np.exp(v), 0) if np.isfinite(v) else None for v in f["hrv_base"][lo:]],
            "rhr": [_f(v, 1) for v in a["rhr"][lo:]],
            "rhr_base": [_f(v, 1) for v in f["rhr_base"][lo:]],
            "sleep": [_f(v, 1) for v in a["sleep"][lo:]],
            "load": [round(float(v)) for v in a["load"][lo:]],
            "fitness": [round(float(v)) for v in f["ctl"][lo:]],
            "fatigue": [round(float(v)) for v in f["atl"][lo:]],
            "acwr": [_f(v, 2) for v in f["acwr"][lo:]],
            "sick": [bool(v) for v in a["sick"][lo:]],
            "injured": [bool(v) for v in a["injured"][lo:]],
            "illness_flag": [bool(v) for v in flags[lo:]],
            "sessions": [
                [
                    {
                        "type": s.type,
                        "label": A.SESSION_TYPES[s.type]["label"],
                        "minutes": round(s.minutes),
                        "rpe": round(s.rpe, 1),
                        "load": round(s.load),
                    }
                    for s in a["sessions"][i]
                ]
                for i in range(lo, n)
            ],
            "sleep_need": a["profile"].sleep_need,
        }

    def coach_facts(self, key: str) -> dict:
        today = self.today(key)
        a = self.athletes[key]
        recent = []
        for i in range(len(a["dates"]) - 8, len(a["dates"]) - 1):
            for s in a["sessions"][i]:
                recent.append(
                    {
                        "date": a["dates"][i].isoformat(),
                        "type": A.SESSION_TYPES[s.type]["label"],
                        "minutes": round(s.minutes),
                        "rpe": round(s.rpe, 1),
                    }
                )
        return {
            "athlete": today["athlete"]["name"],
            "about": today["athlete"]["persona"],
            "date": today["date"],
            "readiness": {k: today["readiness"][k] for k in ("score", "zone", "yesterday", "week_avg")},
            "drivers": [
                {k: d[k] for k in ("label", "value", "baseline", "unit", "points")}
                for d in today["readiness"]["drivers"]
            ],
            "training": {k: v for k, v in today["training"].items() if k != "last_session"},
            "illness_warning": today["illness"],
            "injury_risk_if_planned": {
                "relative_to_typical": today["injury"]["planned_relative"],
                "reasons": [d["text"] for d in today["injury"]["drivers"]],
            },
            "options": [
                {k: o[k] for k in ("label", "detail", "load", "forecast", "acwr_after", "relative_risk", "recommended")}
                for o in today["options"]
            ],
            "recommendation": today["recommendation"],
            "last_7_days": recent,
        }

    # Activity recognition -------------------------------------------------------------------------

    def recognise(self, x: np.ndarray, truth: list[dict] | None = None) -> dict:
        result = self.recognizer.analyse(x)
        minutes = {}
        for s in result["segments"]:
            minutes[s["activity"]] = minutes.get(s["activity"], 0) + (s["end"] - s["start"]) / 60
        active = {k: v for k, v in minutes.items() if k != "rest"}
        total = sum(minutes.values())
        load = sum(v * ACTIVITY_RPE[k] for k, v in minutes.items())
        summary = {
            "duration_min": round(total, 2),
            "active_min": round(sum(active.values()), 2),
            "minutes": {k: round(v, 2) for k, v in sorted(minutes.items(), key=lambda kv: -kv[1])},
            "reps": {
                k: sum(s["reps"] or 0 for s in result["segments"] if s["activity"] == k)
                for k in REP_ACTIVITIES
                if k in minutes
            },
            "estimated_load": round(load),
            "estimated_rpe": round(load / total, 1) if total else 0,
        }
        out = {**result, "summary": summary, "labels": LABELS, "activities": ACTIVITIES}
        if truth is not None:
            from .har import frame_accuracy

            out["truth"] = truth
            out["accuracy"] = round(frame_accuracy(result["segments"], truth, len(x) / FS), 4)
        return out

    @staticmethod
    def demo_recording(key: str, subject: int = 101) -> tuple[np.ndarray, list[dict]]:
        if key not in WORKOUTS:
            raise KeyError(key)
        return workout(key, subject)
