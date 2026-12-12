"""Recovery analytics: readiness from personal baselines, next-day forecasts, 7-day injury risk,
illness early warning, and a what-if planner for today's training."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASELINE_DAYS = 28
MIN_BASELINE = 10
W_HRV, W_RHR, W_SLEEP = 0.55, 0.25, 0.20


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


def readiness_from_z(z_hrv, z_rhr, z_sleep):
    """0-100 score. z_rhr is signed so that a *lower* heart rate than usual is positive."""
    comp = W_HRV * np.clip(z_hrv, -3, 3) + W_RHR * np.clip(z_rhr, -3, 3) + W_SLEEP * np.clip(z_sleep, -3, 3)
    return np.clip(100 * _sigmoid(1.15 * comp + 0.35), 1, 99)


def zone(score: float) -> str:
    return "ready" if score >= 67 else "moderate" if score >= 34 else "recover"


def daily_frame(a: dict) -> dict[str, np.ndarray]:
    """Per-day metrics derived from an athlete's history. Everything at day t uses only data known on
    the morning of day t (training loads up to and including yesterday)."""
    n = len(a["dates"])
    ln_hrv, rhr, sleep, load = a["ln_hrv"], a["rhr"], a["sleep"], a["load"]
    need = a["profile"].sleep_need
    f = {
        k: np.full(n, np.nan)
        for k in [
            "hrv_base",
            "hrv_sd",
            "rhr_base",
            "rhr_sd",
            "z_hrv",
            "z_rhr",
            "z_sleep",
            "readiness",
            "atl",
            "ctl",
            "acute7",
            "chronic28",
            "acwr",
            "monotony",
            "week_change",
            "sleep7",
        ]
    }
    typical = a["typical_load"]
    atl = ctl = typical
    for t in range(n):
        lo = max(t - BASELINE_DAYS, 0)
        if t - lo >= MIN_BASELINE:
            hb, hs = ln_hrv[lo:t].mean(), max(ln_hrv[lo:t].std(), 0.05)
            rb, rs = rhr[lo:t].mean(), max(rhr[lo:t].std(), 1.0)
            f["hrv_base"][t], f["hrv_sd"][t], f["rhr_base"][t], f["rhr_sd"][t] = hb, hs, rb, rs
            f["z_hrv"][t] = (ln_hrv[t] - hb) / hs
            f["z_rhr"][t] = (rb - rhr[t]) / rs
            f["z_sleep"][t] = (sleep[t] - need) / 0.75
            f["readiness"][t] = readiness_from_z(f["z_hrv"][t], f["z_rhr"][t], f["z_sleep"][t])
        f["atl"][t], f["ctl"][t] = atl, ctl  # through yesterday
        past = load[max(t - 28, 0) : t]
        acute = load[max(t - 7, 0) : t].sum()
        chronic = past.mean() * 7 if len(past) else acute
        f["acute7"][t], f["chronic28"][t] = acute, chronic
        f["acwr"][t] = acute / max(chronic, 3.5 * typical) if t >= 7 else np.nan
        week = load[max(t - 7, 0) : t]
        f["monotony"][t] = week.mean() / (week.std() + 1e-6) if len(week) else np.nan
        prev = load[max(t - 14, 0) : max(t - 7, 0)].sum()
        f["week_change"][t] = (acute - prev) / max(prev, typical) if t >= 14 else np.nan
        f["sleep7"][t] = sleep[max(t - 6, 0) : t + 1].mean()
        atl += (1 - math.exp(-1 / 7)) * (load[t] - atl)
        ctl += (1 - math.exp(-1 / 42)) * (load[t] - ctl)
    return f


# Features --------------------------------------------------------------------------------

FORECAST_FEATURES = [
    "readiness",
    "z_hrv",
    "z_rhr",
    "z_sleep",
    "hrv_z3",
    "load_today_rel",
    "load_today",
    "load_y_rel",
    "atl_rel",
    "tsb_rel",
    "acwr_after",
    "sleep7_debt",
    "dow_tomorrow",
    "readiness7",
]
INJURY_FEATURES = [
    "acwr_excess",
    "week_change",
    "monotony",
    "load_today_rel",
    "hrv_z3",
    "z_rhr",
    "sleep7_debt",
    "recently_injured",
    "injuries_365",
]


def features_at(a: dict, f: dict, t: int, load_today: float) -> dict[str, float]:
    """Features for day t, given a (possibly hypothetical) training load for today."""
    load = a["load"]
    typical = a["typical_load"]
    ctl = max(f["ctl"][t], 0.5 * typical)
    acute_after = load[max(t - 6, 0) : t].sum() + load_today
    window = np.append(load[max(t - 27, 0) : t], load_today)
    chronic_after = window.mean() * 7
    onset_idx = np.flatnonzero(a["injury_onset"][:t])
    since = t - onset_idx[-1] if len(onset_idx) else 999
    z = f["z_hrv"][max(t - 2, 0) : t + 1]
    acwr_after = acute_after / max(chronic_after, 3.5 * typical)
    return {
        "readiness": f["readiness"][t],
        "z_hrv": f["z_hrv"][t],
        "z_rhr": f["z_rhr"][t],
        "z_sleep": f["z_sleep"][t],
        "hrv_z3": float(np.nanmean(z)) if np.isfinite(z).any() else np.nan,
        "load_today": load_today,
        "load_today_rel": load_today / ctl,
        "load_y_rel": (load[t - 1] if t > 0 else 0) / ctl,
        "atl_rel": f["atl"][t] / ctl,
        "tsb_rel": (f["ctl"][t] - f["atl"][t]) / typical,
        "acwr_after": acwr_after,
        "acwr_excess": max(acwr_after - 1.3, 0.0),  # the risk is in spikes, not in high-but-steady load
        "week_change": f["week_change"][t],
        "monotony": min(f["monotony"][t], 6.0),
        "sleep7_debt": a["profile"].sleep_need - f["sleep7"][t],
        "dow_tomorrow": float((a["weekday"][t] + 1) % 7),
        "readiness7": float(np.nanmean(f["readiness"][max(t - 6, 0) : t + 1])),
        "recently_injured": float(since <= 60),
        "injuries_365": float(((t - onset_idx) <= 365).sum()) if len(onset_idx) else 0.0,
    }


def build_rows(athletes: list[dict]) -> dict[str, np.ndarray]:
    """Training rows for the population: one per athlete-day with a formed baseline."""
    rows, y_next, y_inj, athlete, base_ready, mean7, injured_now, day = [], [], [], [], [], [], [], []
    for k, a in enumerate(athletes):
        f = daily_frame(a)
        n = len(a["dates"])
        onset = a["injury_onset"]
        for t in range(30, n - 1):
            if not np.isfinite(f["readiness"][t]) or not np.isfinite(f["readiness"][t + 1]):
                continue
            feats = features_at(a, f, t, a["load"][t])
            rows.append(feats)
            y_next.append(f["readiness"][t + 1])
            y_inj.append(float(onset[t : min(t + 7, n)].any()))
            injured_now.append(bool(a["injured"][t]))
            athlete.append(k)
            base_ready.append(f["readiness"][t])
            mean7.append(feats["readiness7"])
            day.append(t)
    keys = sorted(set(FORECAST_FEATURES) | set(INJURY_FEATURES))
    return {
        "X": {k: np.array([r[k] for r in rows], dtype=float) for k in keys},
        "y_next": np.array(y_next),
        "y_injury": np.array(y_inj),
        "athlete": np.array(athlete),
        "persistence": np.array(base_ready),
        "mean7": np.array(mean7),
        "injured_now": np.array(injured_now),
        "day": np.array(day),
    }


def matrix(X: dict[str, np.ndarray], cols: list[str], idx=None) -> np.ndarray:
    m = np.column_stack([X[c] for c in cols])
    m = m if idx is None else m[idx]
    return np.nan_to_num(m, nan=0.0)


# Models ------------------------------------------------------------------------------------


@dataclass
class RecoveryModels:
    q10: HistGradientBoostingRegressor
    q50: HistGradientBoostingRegressor
    q90: HistGradientBoostingRegressor
    injury: object  # sklearn pipeline (standardise + logistic regression)
    injury_base_rate: float

    @classmethod
    def fit(cls, rows: dict, idx: np.ndarray, seed: int = 0) -> RecoveryModels:
        Xf = matrix(rows["X"], FORECAST_FEATURES, idx)
        y = rows["y_next"][idx]

        def q(alpha):
            return HistGradientBoostingRegressor(
                loss="quantile", quantile=alpha, max_iter=300, learning_rate=0.06, max_leaf_nodes=31, random_state=seed
            ).fit(Xf, y)

        ok = idx[~rows["injured_now"][idx]]
        Xi = matrix(rows["X"], INJURY_FEATURES, ok)
        yi = rows["y_injury"][ok]
        injury = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=2000)).fit(Xi, yi)
        return cls(q(0.1), q(0.5), q(0.9), injury, float(yi.mean()))

    def forecast(self, feats: list[dict]) -> np.ndarray:
        X = np.nan_to_num(np.array([[r[c] for c in FORECAST_FEATURES] for r in feats], dtype=float))
        out = np.column_stack([self.q10.predict(X), self.q50.predict(X), self.q90.predict(X)])
        out.sort(axis=1)
        return np.clip(out, 1, 99)

    def injury_risk(self, feats: list[dict]) -> np.ndarray:
        X = np.nan_to_num(np.array([[r[c] for c in INJURY_FEATURES] for r in feats], dtype=float))
        return self.injury.predict_proba(X)[:, 1]

    def injury_drivers(self, feat: dict) -> list[dict]:
        """Each feature's push on the log-odds relative to an average athlete-day."""
        scaler, lr = self.injury.named_steps["standardscaler"], self.injury.named_steps["logisticregression"]
        x = np.nan_to_num(np.array([feat[c] for c in INJURY_FEATURES], dtype=float))
        contrib = (x - scaler.mean_) / scaler.scale_ * lr.coef_[0]
        return sorted(
            (
                {"feature": c, "value": float(v), "log_odds": float(w)}
                for c, v, w in zip(INJURY_FEATURES, x, contrib, strict=True)
            ),
            key=lambda d: -d["log_odds"],
        )


# Illness early warning -----------------------------------------------------------------------


def illness_score(a: dict, f: dict) -> np.ndarray:
    """Two-morning average of 'resting HR above normal' plus 'HRV below normal', in standard deviations.

    Hard training does the same thing to both signals, so mornings after an unusually big day are excluded.
    """
    n = len(a["dates"])
    up = (a["rhr"] - f["rhr_base"]) / f["rhr_sd"]
    day = np.clip(up, -3, 4) - np.clip(f["z_hrv"], -4, 3)
    day[a["alcohol"]] = np.nan  # drinks logged in the journal explain it too
    two = np.full(n, np.nan)
    pair = np.vstack([day[1:], day[:-1]])
    count = np.isfinite(pair).sum(axis=0)
    two[1:] = np.where(count > 0, np.nansum(pair, axis=0) / np.maximum(count, 1), np.nan)
    load = a["load"]
    hard_y = np.zeros(n, bool)
    for t in range(1, n):
        past = load[max(t - 29, 0) : t - 1]
        usual = np.median(past[past > 0]) if (past > 0).any() else a["typical_load"]
        hard_y[t] = load[t - 1] > 1.5 * usual  # an unusually big session yesterday
    two[hard_y] = np.nan
    return two


ILLNESS_THRESHOLD = 2.5


def illness_flags(a: dict, f: dict, threshold: float = ILLNESS_THRESHOLD) -> np.ndarray:
    return np.nan_to_num(illness_score(a, f), nan=-9) >= threshold


def illness_report(athletes: list[dict], **kw) -> dict:
    caught = total = false_alarms = quiet_days = 0
    for a in athletes:
        f = daily_frame(a)
        flags = illness_flags(a, f, **kw)
        onsets = np.flatnonzero(a["illness_onset"])
        near = np.zeros(len(flags), bool)
        for o in onsets:
            if o < 40:
                continue
            total += 1
            caught += bool(flags[max(o - 2, 0) : o].any())  # by the morning before symptoms
            near[max(o - 3, 0) : o + 10] = True
        valid = ~near & ~a["sick"] & (np.arange(len(flags)) >= 40)
        false_alarms += int((flags & valid & ~np.roll(flags & valid, 1)).sum())  # count each run once
        quiet_days += int(valid.sum())
    return {
        "episodes": total,
        "caught_before_symptoms": caught / max(total, 1),
        "false_alarms_per_athlete_month": false_alarms / max(quiet_days, 1) * 30,
    }
