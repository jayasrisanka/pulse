"""Train and evaluate every Pulse model, then write artifacts/ and metrics.json.

python -m app.train              # about two minutes on a laptop CPU
python -m app.train --ablation   # also trains the CNN without augmentation, for comparison
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    roc_auc_score,
)

from . import athletes as A
from . import recovery as R
from .har import Recognizer, count_reps, features, frame_accuracy, train_cnn
from .sensors import ACTIVITIES, REP_ACTIVITIES, WORKOUTS, dataset, make_subject, simulate, windows, workout

ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts"
N_SUBJECTS, TRAIN_SUBJECTS, VAL_SUBJECTS = 40, 26, 6  # remaining 8 subjects are the test set
N_ATHLETES, TEST_ATHLETES = 500, 100


def _r(x: float, d: int = 4) -> float:
    return round(float(x), d)


def train_har(ablation: bool, log, quick: bool = False) -> tuple[Recognizer, dict]:
    log("Activity recognition")
    n_sub, n_tr, n_va = (12, 7, 2) if quick else (N_SUBJECTS, TRAIN_SUBJECTS, VAL_SUBJECTS)
    x, y, g = dataset(n_sub, 60 if quick else 150, seed=0)
    tr, va = g < n_tr, (g >= n_tr) & (g < n_tr + n_va)
    te = g >= n_tr + n_va
    log(
        f"  {len(x):,} windows from {n_sub} simulated people; "
        f"testing on {te.sum():,} windows from {n_sub - n_tr - n_va} unseen people"
    )

    t0 = time.time()
    baseline = HistGradientBoostingClassifier(max_iter=60 if quick else 300, random_state=0).fit(
        features(x[tr | va]), y[tr | va]
    )
    pb = baseline.predict(features(x[te]))
    log(f"  feature baseline: accuracy {accuracy_score(y[te], pb):.3f} ({time.time() - t0:.0f}s)")

    t0 = time.time()
    result = train_cnn(x[tr], y[tr], x[va], y[va], epochs=3 if quick else 18, seed=0, log=log)
    rec = Recognizer(result.model, result.mean, result.std)
    pc = rec.predict_proba(x[te]).argmax(1)
    log(f"  CNN: accuracy {accuracy_score(y[te], pc):.3f} ({time.time() - t0:.0f}s)")

    report = {
        "windows": {"train": int(tr.sum()), "validation": int(va.sum()), "test": int(te.sum())},
        "subjects": {"train": n_tr, "validation": n_va, "test": n_sub - n_tr - n_va},
        "cnn": {"accuracy": _r(accuracy_score(y[te], pc)), "macro_f1": _r(f1_score(y[te], pc, average="macro"))},
        "baseline": {"accuracy": _r(accuracy_score(y[te], pb)), "macro_f1": _r(f1_score(y[te], pb, average="macro"))},
        "per_class_f1": {a: _r(v) for a, v in zip(ACTIVITIES, f1_score(y[te], pc, average=None), strict=True)},
        "confusion": confusion_matrix(y[te], pc).tolist(),
        "history": result.history,
        "parameters": int(sum(p.numel() for p in result.model.parameters())),
    }
    if ablation:
        t0 = time.time()
        plain = train_cnn(x[tr], y[tr], x[va], y[va], epochs=18, seed=0, use_augmentation=False, log=lambda s: None)
        pp = Recognizer(plain.model, plain.mean, plain.std).predict_proba(x[te]).argmax(1)
        report["cnn_no_augmentation"] = {
            "accuracy": _r(accuracy_score(y[te], pp)),
            "macro_f1": _r(f1_score(y[te], pp, average="macro")),
        }
        log(f"  CNN without augmentation: accuracy {accuracy_score(y[te], pp):.3f} ({time.time() - t0:.0f}s)")

    # Whole workouts from unseen people: raw per-window labels vs. HMM-smoothed segments.
    raw_acc, smooth_acc, seg_err = [], [], []
    for key in WORKOUTS:
        for sid in range(500, 502 if quick else 510):
            rec_x, truth = workout(key, sid)
            dur = len(rec_x) / 50
            raw = rec.analyse(rec_x, smooth=False)["segments"]
            smooth = rec.analyse(rec_x)["segments"]
            raw_acc.append(frame_accuracy(raw, truth, dur))
            smooth_acc.append(frame_accuracy(smooth, truth, dur))
            seg_err.append(abs(len(smooth) - len(truth)))
    report["workouts"] = {
        "recordings": len(raw_acc),
        "second_accuracy_raw": _r(np.mean(raw_acc)),
        "second_accuracy_smoothed": _r(np.mean(smooth_acc)),
        "exact_segment_count": _r(np.mean(np.array(seg_err) == 0)),
    }
    log(f"  workouts: {np.mean(raw_acc):.3f} of seconds correct raw, {np.mean(smooth_acc):.3f} after smoothing")

    # Rep counting on held-out people.
    errors = {a: [] for a in REP_ACTIVITIES}
    for sid in range(600, 605 if quick else 640):
        subject, rng = make_subject(sid), np.random.default_rng(sid)
        for activity in sorted(REP_ACTIVITIES):
            sig, reps = simulate(activity, float(rng.uniform(20, 45)), subject, rng)
            errors[activity].append(count_reps(sig)["reps"] - reps)
    allerr = np.abs(np.concatenate([np.array(v) for v in errors.values()]))
    report["reps"] = {
        "sets": int(len(allerr)),
        "mae": _r(allerr.mean(), 2),
        "exact": _r((allerr == 0).mean(), 3),
        "within_one": _r((allerr <= 1).mean(), 3),
        "mae_by_exercise": {a: _r(np.abs(v).mean(), 2) for a, v in errors.items()},
    }
    log(f"  reps: MAE {allerr.mean():.2f}, within one rep {(allerr <= 1).mean():.1%}")

    # Latency of one 2.56 s window on CPU.
    w = windows(simulate("walking", 10, make_subject(999), np.random.default_rng(0))[0])[:1]
    torch.set_num_threads(1)
    for _ in range(5):
        rec.predict_proba(w)
    t0 = time.perf_counter()
    for _ in range(200):
        rec.predict_proba(w)
    report["latency_ms"] = _r((time.perf_counter() - t0) / 200 * 1000, 2)
    return rec, report


def train_recovery(log, quick: bool = False) -> tuple[R.RecoveryModels, dict]:
    log("Recovery models")
    t0 = time.time()
    n_ath, n_test = (80, 20) if quick else (N_ATHLETES, TEST_ATHLETES)
    pop = A.population(n_ath, 240, seed=1)
    rows = R.build_rows(pop)
    test = rows["athlete"] >= n_ath - n_test
    tr, te = np.flatnonzero(~test), np.flatnonzero(test)
    log(f"  {len(rows['y_next']):,} athlete-days from {n_ath} simulated athletes ({time.time() - t0:.0f}s)")
    models = R.RecoveryModels.fit(rows, tr)

    feats_te = [{c: rows["X"][c][i] for c in R.FORECAST_FEATURES} for i in te]
    q = models.forecast(feats_te)
    y = rows["y_next"][te]
    forecast = {
        "test_days": int(len(te)),
        "mae": _r(mean_absolute_error(y, q[:, 1]), 2),
        "mae_persistence": _r(mean_absolute_error(y, rows["persistence"][te]), 2),
        "mae_7day_mean": _r(mean_absolute_error(y, rows["mean7"][te]), 2),
        "interval_coverage_80": _r(((y >= q[:, 0]) & (y <= q[:, 2])).mean(), 3),
        "interval_width": _r(np.mean(q[:, 2] - q[:, 0]), 1),
    }
    log(
        f"  forecast MAE {forecast['mae']} vs persistence {forecast['mae_persistence']}, "
        f"80% interval covers {forecast['interval_coverage_80']:.1%}"
    )

    ok = te[~rows["injured_now"][te]]
    yi = rows["y_injury"][ok]
    p = models.injury_risk([{c: rows["X"][c][i] for c in R.INJURY_FEATURES} for i in ok])
    acwr = np.nan_to_num(rows["X"]["acwr_after"][ok])
    top = p >= np.quantile(p, 0.9)
    rule = acwr > 1.5
    deciles = np.quantile(p, np.linspace(0, 1, 11))
    bins = np.clip(np.searchsorted(deciles, p, side="right") - 1, 0, 9)
    injury = {
        "test_days": int(len(ok)),
        "base_rate_7d": _r(yi.mean()),
        "roc_auc": _r(roc_auc_score(yi, p), 3),
        "roc_auc_acwr": _r(roc_auc_score(yi, acwr), 3),
        "pr_auc": _r(average_precision_score(yi, p), 3),
        "pr_auc_acwr": _r(average_precision_score(yi, acwr), 3),
        "top_decile_lift": _r(yi[top].mean() / yi.mean(), 2),
        "acwr_rule_lift": _r(yi[rule].mean() / yi.mean(), 2) if rule.any() else None,
        "acwr_rule_share_flagged": _r(rule.mean(), 3),
        "calibration": [
            {"decile": int(d + 1), "predicted": _r(p[bins == d].mean()), "observed": _r(yi[bins == d].mean())}
            for d in range(10)
            if (bins == d).any()
        ],
        "coefficients": {
            c: _r(w, 3)
            for c, w in zip(R.INJURY_FEATURES, models.injury.named_steps["logisticregression"].coef_[0], strict=True)
        },
    }
    log(
        f"  injury ROC-AUC {injury['roc_auc']} (ACWR alone {injury['roc_auc_acwr']}), "
        f"top-decile lift {injury['top_decile_lift']}x"
    )

    illness = R.illness_report(pop[n_ath - n_test :])
    sweep = [
        {"threshold": th, **R.illness_report(pop[n_ath - n_test :], threshold=th)} for th in (1.8, 2.2, 2.5, 2.8, 3.2)
    ]
    log(
        f"  illness warning: {illness['caught_before_symptoms']:.0%} caught before symptoms, "
        f"{illness['false_alarms_per_athlete_month']:.2f} false alarms per athlete-month"
    )
    return models, {
        "forecast": forecast,
        "injury": injury,
        "illness": {
            **{k: _r(v, 3) if isinstance(v, float) else v for k, v in illness.items()},
            "threshold": R.ILLNESS_THRESHOLD,
            "sweep": [{k: _r(v, 3) if isinstance(v, float) else v for k, v in s.items()} for s in sweep],
        },
        "athletes": {"train": n_ath - n_test, "test": n_test, "days_each": 240},
    }


def main(argv=None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ablation", action="store_true")
    parser.add_argument("--quick", action="store_true", help="tiny models for tests and smoke checks")
    parser.add_argument("--out", type=Path, default=ARTIFACTS)
    args = parser.parse_args(argv)
    t0 = time.time()
    rec, har_report = train_har(args.ablation, print, quick=args.quick)
    models, rec_report = train_recovery(print, quick=args.quick)
    args.out.mkdir(parents=True, exist_ok=True)
    rec.save(args.out)
    with open(args.out / "recovery.pkl", "wb") as fh:
        pickle.dump(models, fh)
    metrics = {
        "activity": har_report,
        "recovery": rec_report,
        "activities": ACTIVITIES,
        "quick": args.quick,
        "trained_in_seconds": round(time.time() - t0),
    }
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    print(f"Done in {time.time() - t0:.0f}s; artifacts in {args.out}")
    return metrics


if __name__ == "__main__":
    main()
