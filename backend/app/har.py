"""Human activity recognition from wrist motion: a 1D CNN, a feature-engineering baseline, smoothing of
per-window predictions into clean workout segments, and rep counting for strength exercises."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy import signal as sps
from torch import nn

from .sensors import ACTIVITIES, FS, REP_ACTIVITIES, windows

WINDOW = 128  # 2.56 s
K = len(ACTIVITIES)


# Feature baseline ------------------------------------------------------------------------


def features(x: np.ndarray) -> np.ndarray:
    """Classic hand-crafted features per window: statistics and spectral peaks per channel and magnitude."""
    acc, gyro = x[:, :3], x[:, 3:]
    mags = np.stack([np.linalg.norm(acc, axis=1), np.linalg.norm(gyro, axis=1)], axis=1)
    z = np.concatenate([x, mags], axis=1)
    centred = z - z.mean(axis=2, keepdims=True)
    spec = np.abs(np.fft.rfft(centred, axis=2))[:, :, 1:]
    freqs = np.fft.rfftfreq(z.shape[2], 1 / FS)[1:]
    return np.concatenate(
        [
            z.mean(axis=2),
            z.std(axis=2),
            np.percentile(z, 10, axis=2),
            np.percentile(z, 90, axis=2),
            freqs[spec.argmax(axis=2)],
            spec.max(axis=2) / (spec.sum(axis=2) + 1e-9),
            (spec**2).sum(axis=2) / z.shape[2],
        ],
        axis=1,
    )


# CNN -------------------------------------------------------------------------------------


class HARNet(nn.Module):
    def __init__(self, channels: int = 6, classes: int = K):
        super().__init__()

        def block(i: int, o: int, k: int) -> nn.Sequential:
            return nn.Sequential(nn.Conv1d(i, o, k, padding=k // 2), nn.BatchNorm1d(o), nn.ReLU())

        self.body = nn.Sequential(
            block(channels, 32, 7),
            nn.MaxPool1d(2),
            block(32, 64, 5),
            nn.MaxPool1d(2),
            block(64, 96, 5),
            nn.MaxPool1d(2),
            block(96, 96, 3),
        )
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(2 * 96, classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.body(x)
        return self.head(torch.cat([h.mean(dim=2), h.amax(dim=2)], dim=1))


def _random_rotations(n: int, rng: np.random.Generator, max_deg: float) -> np.ndarray:
    """Random rotation matrices: small tilts of the watch on the wrist."""
    a = np.radians(rng.uniform(-max_deg, max_deg, (n, 3)))
    out = np.empty((n, 3, 3))
    for i, (x, y, z) in enumerate(a):
        cx, sx, cy, sy, cz, sz = np.cos(x), np.sin(x), np.cos(y), np.sin(y), np.cos(z), np.sin(z)
        rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
        ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
        rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
        out[i] = rz @ ry @ rx
    return out


def augment(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Simulate other ways of wearing a watch: tilt, inside of the wrist, the other wrist, effort."""
    n = len(x)
    rot = _random_rotations(n, rng, 20)
    flip = rng.random(n) < 0.15  # face on the inside of the wrist: 180 degrees about the forearm
    rot[flip] = rot[flip] @ np.diag([1.0, -1.0, -1.0])
    acc = np.einsum("nij,njt->nit", rot, x[:, :3])
    gyro = np.einsum("nij,njt->nit", rot, x[:, 3:])
    mirror = rng.random(n) < 0.25  # the other wrist
    acc[mirror, 1] *= -1
    gyro[mirror, 0] *= -1
    gyro[mirror, 2] *= -1
    out = np.concatenate([acc, gyro], axis=1) * rng.uniform(0.85, 1.15, (n, 1, 1))
    return (out + rng.normal(0, 0.01, out.shape)).astype(np.float32)


@dataclass
class TrainResult:
    model: HARNet
    mean: np.ndarray
    std: np.ndarray
    history: list[dict]


def train_cnn(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = 18,
    seed: int = 0,
    use_augmentation: bool = True,
    log=print,
) -> TrainResult:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    torch.set_num_threads(max(torch.get_num_threads(), 1))
    mean = x_train.mean(axis=(0, 2), keepdims=True)
    std = x_train.std(axis=(0, 2), keepdims=True) + 1e-6
    model = HARNet()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-3)
    steps = epochs * int(np.ceil(len(x_train) / 128))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=steps)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    xv = torch.from_numpy(((x_val - mean) / std).astype(np.float32))
    best, best_state, history = -1.0, None, []
    for epoch in range(epochs):
        model.train()
        order = rng.permutation(len(x_train))
        t0, total = time.time(), 0.0
        for i in range(0, len(order), 128):
            idx = order[i : i + 128]
            xb = augment(x_train[idx], rng) if use_augmentation else x_train[idx]
            xb = torch.from_numpy(((xb - mean) / std).astype(np.float32))
            loss = loss_fn(model(xb), torch.from_numpy(y_train[idx]).long())
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += float(loss.detach()) * len(idx)
        model.eval()
        with torch.no_grad():
            val_acc = float((model(xv).argmax(1).numpy() == y_val).mean())
        history.append({"epoch": epoch + 1, "loss": round(total / len(order), 4), "val_accuracy": round(val_acc, 4)})
        log(f"  epoch {epoch + 1:2d}  loss {total / len(order):.3f}  val acc {val_acc:.3f}  ({time.time() - t0:.1f}s)")
        if val_acc >= best:
            best, best_state = val_acc, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    return TrainResult(model, mean.astype(np.float32), std.astype(np.float32), history)


# Inference, smoothing and reps -------------------------------------------------------------


def viterbi(log_probs: np.ndarray, switch_prob: float = 0.01) -> np.ndarray:
    """Most likely activity sequence given per-window probabilities and a penalty for switching.

    People don't change activity every second, so a short blip of 'stairs' inside a long walk is
    almost always a misclassification. This is a hidden Markov model with sticky transitions.
    """
    n, k = log_probs.shape
    trans = np.full((k, k), np.log(switch_prob / (k - 1)))
    np.fill_diagonal(trans, np.log(1 - switch_prob))
    score = log_probs[0].copy()
    back = np.zeros((n, k), dtype=int)
    for t in range(1, n):
        cand = score[:, None] + trans
        back[t] = cand.argmax(axis=0)
        score = cand.max(axis=0) + log_probs[t]
    path = np.empty(n, dtype=int)
    path[-1] = score.argmax()
    for t in range(n - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return path


def count_reps(x: np.ndarray) -> dict:
    """Count repetitions in a strength-exercise segment.

    Band-pass the motion to the rep tempo, take its dominant direction (first principal component),
    estimate the rep period from the autocorrelation, then count peaks at least ~0.6 periods apart.
    """
    if len(x) < 2 * FS:
        return {"reps": 0, "period_s": None}
    b, a = sps.butter(2, [0.2, 2.5], btype="band", fs=FS)
    z = (x - x.mean(axis=0)) / (x.std(axis=0) + 1e-6)
    f = sps.filtfilt(b, a, z, axis=0)
    _, _, vt = np.linalg.svd(f - f.mean(axis=0), full_matrices=False)
    pc = f @ vt[0]
    ac = np.correlate(pc, pc, mode="full")[len(pc) - 1 :]
    ac /= ac[0] + 1e-9
    lo, hi = int(0.6 * FS), min(int(5 * FS), len(ac) - 1)
    if hi <= lo:
        return {"reps": 0, "period_s": None}
    peaks, _ = sps.find_peaks(ac[lo:hi])
    lag = lo + (peaks[np.argmax(ac[lo:hi][peaks])] if len(peaks) else int(np.argmax(ac[lo:hi])))
    best = 0
    for sign in (1, -1):  # count on whichever side of the cycle has the clearer peaks
        p, _ = sps.find_peaks(sign * pc, distance=max(int(0.6 * lag), 1), prominence=0.5 * pc.std())
        best = max(best, len(p))
    return {"reps": int(best), "period_s": round(lag / FS, 2)}


class Recognizer:
    """Serving-time wrapper: normalise, predict, smooth and summarise a recording."""

    def __init__(self, model: HARNet, mean: np.ndarray, std: np.ndarray):
        self.model = model.eval()
        self.mean, self.std = mean, std

    @classmethod
    def load(cls, artifacts: Path) -> Recognizer:
        meta = json.loads((artifacts / "har_meta.json").read_text())
        model = HARNet()
        model.load_state_dict(torch.load(artifacts / "har_cnn.pt", weights_only=True))
        return cls(model, np.array(meta["mean"], np.float32), np.array(meta["std"], np.float32))

    def save(self, artifacts: Path) -> None:
        artifacts.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), artifacts / "har_cnn.pt")
        meta = {
            "activities": ACTIVITIES,
            "window": WINDOW,
            "fs": FS,
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
        }
        (artifacts / "har_meta.json").write_text(json.dumps(meta))

    @torch.no_grad()
    def predict_proba(self, w: np.ndarray) -> np.ndarray:
        if len(w) == 0:
            return np.empty((0, K))
        xb = torch.from_numpy(((w - self.mean) / self.std).astype(np.float32))
        return torch.softmax(self.model(xb), dim=1).numpy()

    def analyse(self, x: np.ndarray, step: int = 25, smooth: bool = True) -> dict:
        """Segments a recording into activities. Window i covers samples [i*step, i*step + 128)."""
        w = windows(x, WINDOW, step)
        proba = self.predict_proba(w)
        if len(proba) == 0:
            return {"segments": [], "windows": []}
        raw = proba.argmax(1)
        path = viterbi(np.log(proba + 1e-6)) if smooth else raw
        centre = lambda i: (i * step + WINDOW / 2) / FS  # noqa: E731
        segments, start = [], 0
        for i in range(1, len(path) + 1):
            if i == len(path) or path[i] != path[start]:
                activity = ACTIVITIES[path[start]]
                t0 = 0.0 if start == 0 else centre(start) - step / FS / 2
                t1 = len(x) / FS if i == len(path) else centre(i) - step / FS / 2
                seg = {
                    "activity": activity,
                    "start": round(t0, 2),
                    "end": round(t1, 2),
                    "confidence": round(float(proba[start:i, path[start]].mean()), 3),
                    "reps": None,
                }
                if activity in REP_ACTIVITIES:
                    seg["reps"] = count_reps(x[int(t0 * FS) : int(t1 * FS)])["reps"]
                segments.append(seg)
                start = i
        return {
            "segments": segments,
            "windows": [
                {
                    "t": round(centre(i), 2),
                    "raw": ACTIVITIES[r],
                    "smoothed": ACTIVITIES[p],
                    "confidence": round(float(proba[i].max()), 3),
                }
                for i, (r, p) in enumerate(zip(raw, path, strict=True))
            ],
        }


def frame_accuracy(segments: list[dict], truth: list[dict], duration: float) -> float:
    """Share of seconds labelled with the true activity."""
    ts = np.arange(0, duration, 0.1)

    def label_at(segs):
        out = np.empty(len(ts), dtype=object)
        for s in segs:
            out[(ts >= s["start"]) & (ts < s["end"])] = s["activity"]
        return out

    return float((label_at(segments) == label_at(truth)).mean())
