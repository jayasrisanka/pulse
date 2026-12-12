"""Simulated athletes: daily training, sleep, heart-rate variability (HRV), resting heart rate (RHR),
illness and injuries over several months.

The physiology follows well-known patterns rather than any one person's data:
- Training load is session RPE x minutes (Foster's sRPE). Fitness and fatigue are 42- and 7-day
  exponentially weighted loads (the Banister fitness-fatigue model).
- A hard day lowers next-morning HRV and raises RHR; fitness slowly does the opposite; short sleep
  and alcohol lower HRV; illness shows up in RHR and HRV a day or two before symptoms.
- Injury risk rises when the acute:chronic workload ratio (ACWR) spikes, when training is monotonous,
  and after a previous injury. The effect sizes are set so that risk is predictable but noisy, as in
  the sports-science literature, not so that a model can predict injuries perfectly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta

import numpy as np

# Session types and the activities they are made of (shared with the activity recognizer).
SESSION_TYPES = {
    "run": {"label": "Run", "activities": ["walking", "running"]},
    "ride": {"label": "Ride", "activities": ["cycling"]},
    "strength": {"label": "Strength", "activities": ["squats", "push_ups", "rest"]},
    "hiit": {"label": "HIIT", "activities": ["jumping_jacks", "squats", "running", "rest"]},
    "hike": {"label": "Hike", "activities": ["walking", "stairs"]},
}


@dataclass
class Session:
    type: str
    minutes: float
    rpe: float  # rating of perceived exertion, 1-10

    @property
    def load(self) -> float:
        return self.minutes * self.rpe


@dataclass
class Profile:
    key: str
    name: str
    persona: str
    week: list[list[tuple[str, float, float]]]  # per weekday: [(type, minutes, rpe), ...]
    hrv_base: float = 4.0  # ln RMSSD (about 55 ms)
    rhr_base: float = 55.0
    sleep_need: float = 7.6
    sleep_mean: float = 7.4
    sleep_sd: float = 0.6
    progression: float = 0.012  # weekly volume growth
    skip: float = 0.08
    spike: float = 0.0  # chance a session is done far harder/longer than planned
    sensitivity: float = 1.0  # how strongly HRV reacts to load
    injury_prone: float = 0.0
    illness_prone: float = 0.0
    alcohol: float = 0.04
    events: list[dict] = field(default_factory=list)  # scripted episodes for the demo athletes
    quiet_last: int = 0  # no random injury/illness in the last N days (keeps demo stories intact)
    today_weekday: int | None = None  # pins "today" to a day of the training week (0 = Monday)
    tag: str = ""


def _w(*days):
    return [list(d) for d in days]


PERSONAS = [
    Profile(
        "maya",
        "Maya",
        "Marathon build, week 14: high volume, well adapted.",
        _w(
            [],
            [("run", 55, 7)],
            [("run", 45, 3), ("strength", 30, 5)],
            [("run", 60, 6)],
            [("ride", 40, 3)],
            [("run", 95, 5)],
            [("run", 40, 3)],
        ),
        hrv_base=4.35,
        rhr_base=47,
        sleep_need=7.8,
        sleep_mean=7.9,
        sleep_sd=0.45,
        progression=0.02,
        skip=0.04,
        sensitivity=0.8,
        quiet_last=40,
        today_weekday=5,
        tag="Marathon build",
    ),
    Profile(
        "dev",
        "Dev",
        "Strength and HIIT four times a week; a stressful week of short sleep.",
        _w(
            [("strength", 60, 7)],
            [("hiit", 35, 8)],
            [],
            [("strength", 60, 7)],
            [("hiit", 30, 8)],
            [("hike", 90, 4)],
            [],
        ),
        hrv_base=3.85,
        rhr_base=58,
        sleep_need=7.5,
        sleep_mean=7.1,
        sleep_sd=0.6,
        alcohol=0.06,
        events=[{"type": "short_sleep", "start": -5, "days": 6, "hours": 1.8}],
        quiet_last=40,
        today_weekday=0,
        tag="Strength & HIIT",
    ),
    Profile(
        "sam",
        "Sam",
        "Back after a three-week break and ramping up too fast.",
        _w(
            [("run", 45, 6)],
            [("ride", 60, 6)],
            [("run", 50, 7)],
            [("strength", 45, 6)],
            [("run", 40, 5)],
            [("ride", 120, 6)],
            [("run", 70, 6)],
        ),
        hrv_base=4.0,
        rhr_base=54,
        progression=0.015,
        injury_prone=0.3,
        events=[{"type": "break", "start": -38, "days": 22}, {"type": "ramp", "start": -16, "days": 16, "factor": 1.6}],
        quiet_last=60,
        today_weekday=2,
        tag="Returning from a break",
    ),
    Profile(
        "priya",
        "Priya",
        "Balanced recreational athlete, coming down with something.",
        _w(
            [("run", 40, 5)],
            [("strength", 45, 6)],
            [("ride", 50, 5)],
            [],
            [("run", 35, 6)],
            [("hike", 100, 4)],
            [("run", 45, 4)],
        ),
        hrv_base=4.1,
        rhr_base=56,
        sleep_need=7.7,
        sleep_mean=7.6,
        events=[{"type": "illness", "onset": 1, "days": 5}],
        quiet_last=40,
        today_weekday=0,
        tag="Recreational",
    ),
    Profile(
        "leo",
        "Leo",
        "Weekend warrior: quiet weekdays, big Saturdays.",
        _w([], [("run", 30, 5)], [], [("strength", 30, 6)], [], [("ride", 150, 7)], [("hike", 120, 5)]),
        hrv_base=3.9,
        rhr_base=60,
        sleep_mean=7.2,
        alcohol=0.1,
        spike=0.12,
        injury_prone=0.2,
        quiet_last=30,
        today_weekday=5,
        tag="Weekend warrior",
    ),
]


def random_profile(i: int, rng: np.random.Generator) -> Profile:
    """A population athlete for training the models."""
    menu = [
        ("run", 45, 6),
        ("run", 70, 5),
        ("run", 35, 8),
        ("ride", 60, 5),
        ("ride", 120, 6),
        ("strength", 50, 6),
        ("hiit", 30, 8),
        ("hike", 100, 4),
    ]
    days_per_week = rng.integers(2, 7)
    week = [[] for _ in range(7)]
    for d in rng.choice(7, days_per_week, replace=False):
        t, m, r = menu[rng.integers(len(menu))]
        week[d].append((t, m * rng.uniform(0.7, 1.3), float(np.clip(r + rng.normal(0, 1), 2, 9.5))))
    return Profile(
        f"pop{i}",
        f"Athlete {i}",
        "population",
        week,
        hrv_base=float(rng.normal(4.0, 0.3)),
        rhr_base=float(rng.normal(56, 5)),
        sleep_need=float(rng.normal(7.6, 0.3)),
        sleep_mean=float(rng.normal(7.3, 0.4)),
        sleep_sd=float(rng.uniform(0.4, 0.9)),
        progression=float(rng.uniform(-0.005, 0.03)),
        skip=float(rng.uniform(0.02, 0.2)),
        spike=float(rng.choice([0, 0, 0.05, 0.15])),
        sensitivity=float(rng.uniform(0.6, 1.5)),
        injury_prone=float(rng.uniform(0, 0.5)),
        illness_prone=float(rng.uniform(0, 0.5)),
        alcohol=float(rng.uniform(0, 0.1)),
    )


def ewma(x: np.ndarray, days: float) -> np.ndarray:
    a = 1 - np.exp(-1 / days)
    out = np.empty(len(x))
    acc = x[:28].mean() if len(x) else 0.0  # seed with early training so the start isn't all zeros
    for i, v in enumerate(x):
        acc = acc + a * (v - acc)
        out[i] = acc
    return out


def simulate(profile: Profile, days: int = 240, seed: int = 0, end: date | None = None) -> dict:
    """Day-by-day history. Index -1 is 'today': the morning measurements exist, training doesn't yet."""
    rng = np.random.default_rng(seed)
    end = end or date.today()
    dates = [end - timedelta(days=days - 1 - i) for i in range(days)]
    sens = profile.sensitivity
    today_wd = end.weekday() if profile.today_weekday is None else profile.today_weekday
    weekday = [(today_wd - (days - 1 - i)) % 7 for i in range(days)]  # position in the training week

    planned = []
    for i in range(days):
        week_no = i // 7
        deload = 0.7 if week_no % 4 == 3 else 1.0
        growth = (1 + profile.progression) ** min(week_no, 20)
        planned.append(
            [
                Session(t, m * growth * deload * rng.uniform(0.85, 1.15), float(np.clip(r + rng.normal(0, 0.6), 1, 10)))
                for t, m, r in profile.week[weekday[i]]
            ]
        )

    # Scripted events (offsets are relative to today: -5 means five days ago).
    short_sleep = np.zeros(days)
    forced_illness_onset = None
    off = np.zeros(days, bool)
    ramp = np.ones(days)
    for e in profile.events:
        if e["type"] == "short_sleep":
            s = days - 1 + e["start"]
            short_sleep[s : s + e["days"]] = e["hours"]
        elif e["type"] == "break":
            s = days - 1 + e["start"]
            off[s : s + e["days"]] = True
        elif e["type"] == "ramp":
            s = days - 1 + e["start"]
            ramp[s : s + e["days"]] = e["factor"]
        elif e["type"] == "illness":
            forced_illness_onset = days - 1 + e["onset"]

    load = np.zeros(days)
    sessions: list[list[Session]] = [[] for _ in range(days)]
    sleep = np.zeros(days)
    ln_hrv = np.zeros(days)
    rhr = np.zeros(days)
    sick = np.zeros(days, bool)
    prodrome = np.zeros(days, bool)
    injured = np.zeros(days, bool)
    injury_onset = np.zeros(days, bool)
    illness_onset = np.zeros(days, bool)
    alcohol = np.zeros(days, bool)

    typical = max(np.mean([sum(m * r for _, m, r in w) for w in profile.week]), 60.0)
    atl = ctl = typical
    hrv_noise = 0.0
    illness_left = injury_left = recovering = 0
    illness_effect = np.zeros(days)
    if forced_illness_onset is not None:
        for k, amp in [(-2, 0.6), (-1, 0.95)]:
            if 0 <= forced_illness_onset + k < days:
                illness_effect[forced_illness_onset + k] = amp
                prodrome[forced_illness_onset + k] = True

    history_load = []
    pending_onset = forced_illness_onset
    for i in range(days):
        quiet = i >= days - profile.quiet_last
        # Illness is decided two days ahead, because HRV and RHR change before symptoms appear.
        if pending_onset is None and illness_left == 0 and not quiet and forced_illness_onset is None and i + 2 < days:
            recent_sleep = sleep[max(i - 7, 0) : i].mean() if i > 0 else profile.sleep_mean
            debt = max(profile.sleep_need - recent_sleep, 0)
            hazard = 0.0035 * (1 + profile.illness_prone) * (1 + 1.5 * max(atl / max(ctl, 1) - 1.1, 0)) * (1 + debt)
            if rng.random() < hazard:
                pending_onset = i + 2
                for k, amp in [(0, 0.6), (1, 0.95)]:
                    illness_effect[i + k] = amp
                    prodrome[i + k] = True
        # Morning measurements reflect yesterday's training and last night's sleep.
        weekend_night = weekday[i] in (5, 6)
        sleep[i] = rng.normal(profile.sleep_mean + (0.35 if weekend_night else 0), profile.sleep_sd) - short_sleep[i]
        if i > 0 and load[i - 1] > 1.6 * typical:
            sleep[i] += 0.25
        alcohol[i] = rng.random() < profile.alcohol * (2.5 if weekday[i] in (5, 6, 0) else 0.6)
        if illness_left > 0 or sick[i]:
            sleep[i] += 0.5
        sleep[i] = float(np.clip(sleep[i], 3.5, 10.5))

        yesterday = load[i - 1] if i > 0 else typical
        hrv_noise = 0.45 * hrv_noise + rng.normal(0, 0.065)
        ln_hrv[i] = (
            profile.hrv_base
            + 0.08 * (ctl / typical - 1)
            - sens * 0.16 * yesterday / max(ctl, 0.5 * typical)
            + sens * 0.10 * (ctl - atl) / typical
            + 0.07 * np.clip(sleep[i] - profile.sleep_need, -3, 1.5)
            - 0.16 * alcohol[i]
            - 0.35 * illness_effect[i]
            + hrv_noise
        )
        rhr[i] = (
            profile.rhr_base
            - 1.5 * (ctl / typical - 1)
            + sens * 2.2 * yesterday / max(ctl, 0.5 * typical)
            + sens * 3.0 * (atl - ctl) / typical
            - 0.8 * np.clip(sleep[i] - profile.sleep_need, -3, 1.5)
            + 3.0 * alcohol[i]
            + 7.0 * illness_effect[i]
            + rng.normal(0, 1.3)
        )

        if pending_onset == i:
            illness_left = int(rng.integers(3, 7)) if forced_illness_onset is None else 5
            illness_onset[i] = True
            pending_onset = None
        if illness_left > 0:
            sick[i] = True
            illness_effect[i] = max(illness_effect[i], 1.0)
            illness_left -= 1
            if illness_left == 0:
                for k, amp in [(1, 0.5), (2, 0.25)]:
                    if i + k < days:
                        illness_effect[i + k] = max(illness_effect[i + k], amp)

        # Training happens after the morning measurement. Today (the last day) hasn't trained yet.
        todays = []
        if i < days - 1 and not off[i] and not sick[i] and injury_left == 0:
            for s in planned[i]:
                if rng.random() < profile.skip:
                    continue
                factor = ramp[i]
                if rng.random() < profile.spike:
                    factor *= rng.uniform(1.6, 2.4)
                todays.append(Session(s.type, s.minutes * factor, float(min(s.rpe * (1.1 if factor > 1.5 else 1), 10))))
        elif injury_left > 0 and i < days - 1 and rng.random() < 0.3:
            todays.append(Session("hike", rng.uniform(20, 40), 2.5))  # light rehab walking
        sessions[i] = todays
        load[i] = sum(s.load for s in todays)

        # Injury hazard from today's workload pattern.
        history_load.append(load[i])
        if injury_left > 0:
            injured[i] = True
            injury_left -= 1
            if injury_left == 0:
                recovering = 42
        elif i < days - 1 and not quiet and load[i] > 0:
            recent = np.array(history_load[-28:])
            acute = recent[-7:].sum()
            chronic = recent.mean() * 7 if len(recent) >= 7 else acute
            acwr = acute / max(chronic, typical * 0.5)
            week = recent[-7:]
            monotony = week.mean() / (week.std() + 1e-6)
            low_hrv = ln_hrv[max(i - 2, 0) : i + 1].mean() < profile.hrv_base - 0.12
            logit = (
                -7.4
                + 2.4 * max(acwr - 1.15, 0)
                + 0.5 * (monotony > 2.0)
                + 0.6 * low_hrv
                + 0.9 * (recovering > 0)
                + 1.2 * profile.injury_prone
                + 0.25 * load[i] / typical
            )
            if rng.random() < 1 / (1 + np.exp(-logit)):
                injury_onset[i] = True
                injury_left = int(rng.integers(7, 22))
        recovering = max(recovering - 1, 0)
        atl += (1 - np.exp(-1 / 7)) * (load[i] - atl)
        ctl += (1 - np.exp(-1 / 42)) * (load[i] - ctl)

    return {
        "profile": profile,
        "dates": dates,
        "weekday": weekday,
        "load": load,
        "sessions": sessions,
        "planned_today": planned[-1],
        "sleep": sleep,
        "ln_hrv": ln_hrv,
        "hrv": np.exp(ln_hrv),
        "rhr": rhr,
        "sick": sick,
        "prodrome": prodrome,
        "illness_onset": illness_onset,
        "injured": injured,
        "injury_onset": injury_onset,
        "alcohol": alcohol,
        "typical_load": typical,
    }


def population(n: int = 300, days: int = 240, seed: int = 1, end: date | None = None) -> list[dict]:
    rng = np.random.default_rng(seed)
    return [simulate(random_profile(i, rng), days, seed=seed * 100_000 + i, end=end) for i in range(n)]
