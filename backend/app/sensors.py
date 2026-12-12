"""Synthetic smartwatch motion data: a 6-axis IMU (accelerometer in g, gyroscope in rad/s) at 50 Hz.

Each activity is a small physical model of the forearm: how it is oriented (which sets how gravity
projects onto the sensor axes) and how it accelerates. Subjects differ in cadence, effort, how the
watch sits on the wrist, which wrist it is on, and sensor bias and noise, so a model has to generalise
to people it has never seen. Several pairs are deliberately hard to separate (walking vs. stairs,
cycling vs. rest), as they are with real wrist data.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.signal.windows import tukey

FS = 50  # Hz
ACTIVITIES = ["rest", "walking", "running", "stairs", "cycling", "squats", "push_ups", "jumping_jacks"]
REP_ACTIVITIES = {"squats", "push_ups", "jumping_jacks"}
LABELS = {
    "rest": "Rest",
    "walking": "Walking",
    "running": "Running",
    "stairs": "Stair climbing",
    "cycling": "Cycling",
    "squats": "Squats",
    "push_ups": "Push-ups",
    "jumping_jacks": "Jumping jacks",
}
CHANNELS = ["acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y", "gyro_z"]


@dataclass
class Subject:
    id: int
    cadence: float  # multiplies step and rep rates
    vigor: float  # multiplies movement amplitudes
    right_wrist: bool
    mount: np.ndarray  # watch strap rotation (3x3)
    acc_bias: np.ndarray
    gyro_bias: np.ndarray
    acc_gain: np.ndarray
    noise: float
    tremor: float
    extra: dict = field(default_factory=dict)


def _rot(roll: np.ndarray, pitch: np.ndarray, yaw: np.ndarray) -> np.ndarray:
    """Rotation matrices (N, 3, 3) for intrinsic yaw-pitch-roll angles in radians."""
    cr, sr, cp, sp, cy, sy = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    r = np.empty((len(roll), 3, 3))
    r[:, 0, 0] = cy * cp
    r[:, 0, 1] = cy * sp * sr - sy * cr
    r[:, 0, 2] = cy * sp * cr + sy * sr
    r[:, 1, 0] = sy * cp
    r[:, 1, 1] = sy * sp * sr + cy * cr
    r[:, 1, 2] = sy * sp * cr - cy * sr
    r[:, 2, 0] = -sp
    r[:, 2, 1] = cp * sr
    r[:, 2, 2] = cp * cr
    return r


def make_subject(subject_id: int, seed: int = 0) -> Subject:
    rng = np.random.default_rng(10_000 * seed + subject_id)
    angles = rng.normal(0, np.radians([18, 10, 15]))
    if rng.random() < 0.15:  # watch face worn on the inside of the wrist
        angles[0] += np.pi
    return Subject(
        id=subject_id,
        cadence=float(rng.normal(1.0, 0.07)),
        vigor=float(np.clip(rng.lognormal(0, 0.22), 0.6, 1.6)),
        right_wrist=bool(rng.random() < 0.25),
        mount=_rot(*[np.array([a]) for a in angles])[0],
        acc_bias=rng.normal(0, 0.025, 3),
        gyro_bias=rng.normal(0, 0.02, 3),
        acc_gain=rng.normal(1.0, 0.025, 3),
        noise=float(rng.uniform(0.008, 0.035)),
        tremor=float(rng.uniform(0.0, 0.015)),
    )


def _smooth_noise(rng: np.random.Generator, n: int, scale_s: float, sd: float) -> np.ndarray:
    """Slowly varying noise with a correlation time of roughly scale_s seconds."""
    k = max(int(scale_s * FS), 1)
    raw = rng.standard_normal(n + 4 * k)
    kernel = np.exp(-0.5 * (np.arange(-2 * k, 2 * k + 1) / k) ** 2)
    out = np.convolve(raw, kernel / np.sqrt((kernel**2).sum()), mode="same")[2 * k : 2 * k + n]
    return sd * out


def _phase(rng: np.random.Generator, n: int, freq: float, jitter: float = 0.04) -> np.ndarray:
    """Cumulative phase (radians) of a rhythm whose rate drifts naturally around freq."""
    f = freq * (1 + _smooth_noise(rng, n, 2.0, jitter))
    return 2 * np.pi * np.cumsum(f) / FS + rng.uniform(0, 2 * np.pi)


def _pulses(phase: np.ndarray, sharpness: float) -> np.ndarray:
    """Impact-like pulse train, one pulse per cycle, zero mean."""
    p = np.exp(sharpness * (np.cos(phase) - 1))
    return p - p.mean()


def _activity_motion(activity: str, n: int, s: Subject, rng: np.random.Generator):
    """Forearm angles (roll, pitch, yaw) in radians and world-frame linear acceleration (n, 3) in g."""
    deg = np.radians
    z = np.zeros(n)
    acc = np.zeros((n, 3))
    reps = 0.0
    v = s.vigor * rng.uniform(0.85, 1.15)  # effort varies from bout to bout

    if activity == "rest":
        # Sitting or standing still; the arm rests in one of several postures and occasionally fidgets.
        pitch = deg(rng.uniform(-80, 30)) + _smooth_noise(rng, n, 3.0, deg(3))
        roll = deg(rng.uniform(-90, 90)) + _smooth_noise(rng, n, 3.0, deg(4))
        yaw = z + _smooth_noise(rng, n, 4.0, deg(5))
        acc += _smooth_noise(rng, n * 3, 0.4, 0.008).reshape(n, 3)
        fidgety = rng.random() < 0.35  # typing, gesturing, shifting in the chair
        if fidgety:
            acc += rng.standard_normal((n, 3)) * rng.uniform(0.01, 0.04)
            roll += _smooth_noise(rng, n, 0.3, deg(6))
            pitch += _smooth_noise(rng, n, 0.4, deg(5))
        if rng.random() < 0.3:  # a bouncing knee or tapping foot shakes the arm rhythmically
            ph = _phase(rng, n, rng.uniform(1.5, 3.0))
            acc[:, 0] += rng.uniform(0.005, 0.03) * np.sin(ph)
            yaw += deg(rng.uniform(0.3, 1.5)) * np.sin(ph)
        for _ in range(rng.poisson(n / FS / (6 if fidgety else 25))):  # a fidget every few seconds
            c, w = rng.integers(0, n), int(rng.uniform(0.5, 1.5) * FS)
            sl = slice(max(c - w, 0), min(c + w, n))
            bump = np.hanning(sl.stop - sl.start)
            pitch[sl] += deg(rng.uniform(-15, 15)) * bump
            acc[sl, rng.integers(0, 3)] += rng.uniform(-0.12, 0.12) * bump
    elif activity in ("walking", "stairs", "running"):
        if activity == "walking":
            carrying = rng.random() < 0.3  # hand in a pocket, holding a phone or a bag
            f_step, bounce, sharp = rng.uniform(1.45, 2.1), rng.uniform(0.15, 0.32), rng.uniform(1.2, 2.2)
            swing = rng.uniform(2, 7) if carrying else rng.uniform(12, 30)
            p0 = rng.uniform(-60, 0) if carrying else rng.uniform(-85, -65)
        elif activity == "stairs":
            down = rng.random() < 0.4
            f_step = rng.uniform(1.3, 1.9)
            bounce, sharp = (rng.uniform(0.25, 0.45), 3.0) if down else (rng.uniform(0.18, 0.32), 2.0)
            swing, p0 = rng.uniform(4, 20), rng.uniform(-80, -40)
        else:
            f_step, swing, bounce = rng.uniform(2.3, 3.0), rng.uniform(18, 38), rng.uniform(0.6, 1.4)
            sharp, p0 = rng.uniform(3.0, 4.5), rng.uniform(-25, 5)
        f_step *= s.cadence
        ph = _phase(rng, n, f_step)
        arm = ph / 2  # the arm swings once per two steps
        pitch = deg(p0) + deg(swing) * v * np.sin(arm) + _smooth_noise(rng, n, 1.0, deg(2))
        roll = deg(rng.uniform(-20, 30)) + deg(6) * v * np.sin(arm + 0.6) + _smooth_noise(rng, n, 1.5, deg(3))
        yaw = deg(8) * v * np.sin(arm + 1.2) + _smooth_noise(rng, n, 3.0, deg(4))
        vert = bounce * v * (_pulses(ph, sharp) / (np.abs(_pulses(ph, sharp)).max() + 1e-9))
        if activity == "stairs":
            vert += 0.08 * v * np.sin(ph / 2 + 0.4)  # left/right step asymmetry while climbing
            for _ in range(rng.poisson(n / FS / 12)):  # a hand on the rail now and then
                c, w = rng.integers(0, n), int(rng.uniform(1, 3) * FS)
                sl = slice(max(c - w, 0), min(c + w, n))
                pitch[sl] = 0.5 * pitch[sl] + 0.5 * deg(-30)
        acc[:, 2] = vert
        acc[:, 0] = 0.35 * bounce * v * np.sin(ph + 0.8) + 0.25 * swing / 30 * v * np.sin(arm) * (f_step / 2) ** 2
        acc[:, 1] = 0.12 * bounce * v * np.sin(arm + 0.3)
    elif activity == "cycling":
        # Hands on the bars: the arm barely moves; road vibration and a faint pedalling rhythm.
        outdoor = rng.random() < 0.55
        pitch = deg(rng.uniform(-25, 10)) + _smooth_noise(rng, n, 2.0, deg(2))
        roll = deg(rng.uniform(-20, 25)) + _smooth_noise(rng, n, 2.0, deg(2.5))
        ph = _phase(rng, n, 1.45 * s.cadence * rng.uniform(0.85, 1.15))
        yaw = deg(rng.uniform(0.3, 3.0)) * np.sin(ph) + _smooth_noise(rng, n, 1.5, deg(3))
        road = (rng.uniform(0.025, 0.08) if outdoor else rng.uniform(0.004, 0.015)) * v
        for _ in range(rng.poisson(n / FS / 20)):  # gear change, drink, standing on the pedals
            c, w = rng.integers(0, n), int(rng.uniform(0.5, 2) * FS)
            sl = slice(max(c - w, 0), min(c + w, n))
            bump = np.hanning(sl.stop - sl.start)
            pitch[sl] += deg(rng.uniform(-20, 20)) * bump
            roll[sl] += deg(rng.uniform(-15, 15)) * bump
        acc += rng.standard_normal((n, 3)) * road
        acc += _smooth_noise(rng, n * 3, 0.15, road).reshape(n, 3)
        pedal = rng.uniform(0.004, 0.04) * v  # how much pedalling leaks into the handlebars
        acc[:, 0] += pedal * np.sin(ph)
        acc[:, 2] += 0.8 * pedal * np.sin(2 * ph + 0.5)
    elif activity == "squats":
        period = rng.uniform(2.2, 3.6) / s.cadence
        ph = _phase(rng, n, 1 / period, jitter=0.06)
        depth = rng.uniform(0.2, 0.5) * v
        ph = ph + 0.35 * np.sin(ph)  # linger at the top of each rep
        arms_forward = rng.random() < 0.6
        p0 = rng.uniform(-10, 15) if arms_forward else rng.uniform(-75, -55)
        pitch = deg(p0) + deg(7) * np.cos(ph) + _smooth_noise(rng, n, 1.5, deg(2))
        roll = deg(rng.uniform(-20, 40)) + _smooth_noise(rng, n, 2.0, deg(3))
        yaw = _smooth_noise(rng, n, 2.0, deg(3))
        omega = 2 * np.pi / period
        acc[:, 2] = depth * omega**2 / 9.81 * np.cos(ph) + 0.03 * v * _pulses(ph, 3.0)
        acc[:, 0] = 0.25 * depth * omega**2 / 9.81 * np.sin(ph)
        reps = (ph[-1] - ph[0]) / (2 * np.pi)
    elif activity == "push_ups":
        # The hand stays planted; the forearm tilts as the elbow bends, rotating gravity on the sensor.
        period = rng.uniform(1.7, 3.0) / s.cadence
        ph = _phase(rng, n, 1 / period, jitter=0.06)
        pitch = deg(rng.uniform(35, 80)) - deg(rng.uniform(5, 24)) * v * (0.5 - 0.5 * np.cos(ph))
        roll = deg(rng.uniform(-15, 15)) + deg(3) * np.sin(ph) + _smooth_noise(rng, n, 2.0, deg(2))
        yaw = deg(rng.uniform(-30, 30)) + _smooth_noise(rng, n, 2.0, deg(2))
        acc[:, 0] = 0.04 * v * np.sin(ph)
        acc[:, 2] = 0.03 * v * np.cos(ph)
        reps = (ph[-1] - ph[0]) / (2 * np.pi)
    elif activity == "jumping_jacks":
        f = rng.uniform(0.85, 1.35) * s.cadence
        ph = _phase(rng, n, f, jitter=0.05)
        sweep = rng.uniform(65, 85) * min(v, 1.2)
        roll = deg(-sweep) * np.cos(ph) + deg(rng.uniform(-10, 10))
        pitch = deg(rng.uniform(-15, 15)) + deg(8) * np.sin(ph) + _smooth_noise(rng, n, 1.0, deg(3))
        yaw = deg(10) * np.sin(ph + 0.5) + _smooth_noise(rng, n, 2.0, deg(3))
        acc[:, 2] = rng.uniform(0.6, 1.1) * v * _pulses(2 * ph, 3.5) / 2
        acc[:, 1] = 0.6 * v * np.sin(ph) * (2 * np.pi * f) ** 2 * 0.5 / 9.81 * 0.3
        reps = (ph[-1] - ph[0]) / (2 * np.pi)
    else:
        raise ValueError(f"unknown activity {activity}")
    return roll, pitch, yaw, acc, reps


# Natural pauses inside a bout that is still labelled as that activity: waiting at a crossing,
# a stair landing, coasting on the bike. (mean seconds between pauses, pause length range)
PAUSES = {"walking": (20, (3, 8)), "stairs": (12, (2, 4)), "running": (40, (3, 8)), "cycling": (18, (4, 10))}


def _pause_envelope(activity: str, n: int, rng: np.random.Generator) -> np.ndarray:
    env = np.ones(n)
    if activity not in PAUSES:
        return env
    every, (lo, hi) = PAUSES[activity]
    for _ in range(rng.poisson(n / FS / every)):
        c, half = rng.integers(0, n), int(rng.uniform(lo, hi) * FS / 2)
        sl = slice(max(c - half, 0), min(c + half, n))
        env[sl] = np.minimum(env[sl], 1 - tukey(sl.stop - sl.start, 0.4))
    return env


def simulate(activity: str, seconds: float, subject: Subject, rng: np.random.Generator) -> tuple[np.ndarray, int]:
    """Raw 50 Hz recording (n, 6) of one bout of an activity and the number of completed reps."""
    n = int(seconds * FS)
    roll, pitch, yaw, acc_world, reps = _activity_motion(activity, n, subject, rng)
    env = _pause_envelope(activity, n, rng)
    if activity == "cycling":
        acc_world = acc_world * (0.4 + 0.6 * env)[:, None]  # road vibration continues while coasting
    else:
        acc_world = acc_world * env[:, None]
    roll, pitch, yaw = (a.mean() + env * (a - a.mean()) for a in (roll, pitch, yaw))
    r = _rot(roll, pitch, yaw)
    specific_force = acc_world + np.array([0.0, 0.0, 1.0])  # what an accelerometer feels, in g
    acc = np.einsum("nji,nj->ni", r, specific_force)  # world -> forearm frame
    ang = np.stack([roll, pitch, yaw], axis=1)
    gyro = np.gradient(ang, 1 / FS, axis=0)
    acc = acc @ subject.mount
    gyro = gyro @ subject.mount
    if subject.right_wrist:  # mirror image of the left wrist
        acc[:, 1] *= -1
        gyro[:, [0, 2]] *= -1
    tremor = subject.tremor * np.sin(2 * np.pi * rng.uniform(8, 11) * np.arange(n) / FS)
    acc = acc * subject.acc_gain + subject.acc_bias + rng.standard_normal((n, 3)) * subject.noise + tremor[:, None]
    gyro = gyro + subject.gyro_bias + rng.standard_normal((n, 3)) * subject.noise * 3
    return np.hstack([acc, gyro]).astype(np.float32), int(np.floor(reps + 1e-6))


def windows(x: np.ndarray, size: int = 128, step: int = 64) -> np.ndarray:
    """Slice a recording into overlapping windows: (n_windows, channels, size)."""
    if len(x) < size:
        return np.empty((0, x.shape[1], size), dtype=np.float32)
    idx = np.arange(0, len(x) - size + 1, step)
    return np.stack([x[i : i + size].T for i in idx]).astype(np.float32)


def dataset(n_subjects: int = 30, seconds: float = 150, seed: int = 0):
    """Labelled windows from several bouts of every activity per subject: X (n, 6, 128), y, subject ids."""
    xs, ys, groups = [], [], []
    for sid in range(n_subjects):
        subject = make_subject(sid, seed)
        rng = np.random.default_rng(1000 * seed + sid)
        for label, activity in enumerate(ACTIVITIES):
            for _ in range(3):  # three separate bouts, each with its own posture and effort
                rec, _ = simulate(activity, seconds / 3, subject, rng)
                w = windows(rec)
                xs.append(w)
                ys.append(np.full(len(w), label))
                groups.append(np.full(len(w), sid))
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(groups)


WORKOUTS = {
    "circuit": {
        "name": "Bodyweight circuit",
        "plan": [
            ("walking", 40),
            ("jumping_jacks", 30),
            ("squats", 40),
            ("rest", 25),
            ("push_ups", 30),
            ("rest", 20),
            ("squats", 35),
            ("jumping_jacks", 25),
            ("walking", 30),
        ],
    },
    "run_commute": {
        "name": "Run, stairs and cool-down",
        "plan": [("walking", 30), ("running", 70), ("stairs", 35), ("walking", 25), ("rest", 30)],
    },
    "bike_and_lift": {
        "name": "Bike ride, then strength",
        "plan": [("cycling", 70), ("walking", 20), ("squats", 35), ("rest", 20), ("push_ups", 30), ("rest", 15)],
    },
}


def workout(key: str, subject_id: int = 101, seed: int = 0) -> tuple[np.ndarray, list[dict]]:
    """A continuous multi-activity recording and its ground-truth segments (start/end in seconds)."""
    spec = WORKOUTS[key]
    subject = make_subject(subject_id, seed + 7)
    rng = np.random.default_rng(subject_id * 31 + seed)
    parts, truth, t = [], [], 0.0
    for activity, seconds in spec["plan"]:
        rec, reps = simulate(activity, seconds, subject, rng)
        parts.append(rec)
        truth.append(
            {"activity": activity, "start": t, "end": t + seconds, "reps": reps if activity in REP_ACTIVITIES else None}
        )
        t += seconds
    x = np.concatenate(parts)
    # Smooth the joins so activity changes are not unrealistically abrupt.
    for b in np.cumsum([len(p) for p in parts])[:-1]:
        lo, hi = max(b - 25, 0), min(b + 25, len(x))
        w = np.linspace(0, 1, hi - lo)[:, None]
        x[lo:hi] = (1 - w) * x[lo] + w * x[hi - 1] + (x[lo:hi] - ((1 - w) * x[lo] + w * x[hi - 1])) * 0.6
    return x.astype(np.float32), truth
