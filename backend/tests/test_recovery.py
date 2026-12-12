import numpy as np
import pytest

from app import athletes as A
from app import recovery as R
from tests.conftest import END


@pytest.fixture(scope="module")
def personas():
    return {p.key: A.simulate(p, 240, seed=7, end=END) for p in A.PERSONAS}


def test_readiness_scale():
    assert R.readiness_from_z(0, 0, 0) == pytest.approx(100 / (1 + np.exp(-0.35)))
    assert R.readiness_from_z(2, 2, 2) > 85
    assert R.readiness_from_z(-2, -2, -2) < 15
    assert R.zone(70) == "ready" and R.zone(50) == "moderate" and R.zone(10) == "recover"


def test_no_look_ahead(personas):
    """Changing anything after day t must not change the features for day t."""
    a = personas["maya"]
    t = 150
    before = R.features_at(a, R.daily_frame(a), t, 300)
    b = {
        **a,
        "ln_hrv": a["ln_hrv"].copy(),
        "rhr": a["rhr"].copy(),
        "load": a["load"].copy(),
        "sleep": a["sleep"].copy(),
    }
    b["ln_hrv"][t + 1 :] += 1
    b["rhr"][t + 1 :] -= 10
    b["load"][t:] *= 5  # today's actual training is replaced by the hypothetical load
    b["sleep"][t + 1 :] = 4
    after = R.features_at(b, R.daily_frame(b), t, 300)
    for k, v in before.items():
        assert v == pytest.approx(after[k], nan_ok=True), k


def test_demo_stories(personas):
    frames = {k: R.daily_frame(a) for k, a in personas.items()}
    assert frames["maya"]["readiness"][-1] >= 67
    assert frames["sam"]["acwr"][-1] > 1.5
    assert R.illness_flags(personas["priya"], frames["priya"])[-1]
    assert personas["dev"]["sleep"][-3:].mean() < 5.5
    for key in ("maya", "dev", "sam", "leo"):
        assert not R.illness_flags(personas[key], frames[key])[-1]


def test_simulated_population_has_plausible_rates():
    pop = A.population(60, 240, seed=3, end=END)
    years = 60 * 240 / 365  # athlete-years
    injuries = sum(a["injury_onset"].sum() for a in pop) / years
    illnesses = sum(a["illness_onset"].sum() for a in pop) / years
    assert 0.3 < injuries < 2.0
    assert 0.8 < illnesses < 4.0
    hrv = np.mean([a["hrv"].mean() for a in pop])
    assert 30 < hrv < 90


def test_models_beat_baselines():
    pop = A.population(80, 240, seed=5, end=END)
    rows = R.build_rows(pop)
    test = rows["athlete"] >= 60
    m = R.RecoveryModels.fit(rows, np.flatnonzero(~test))
    te = np.flatnonzero(test)
    q = m.forecast([{c: rows["X"][c][i] for c in R.FORECAST_FEATURES} for i in te])
    mae = np.abs(q[:, 1] - rows["y_next"][te]).mean()
    assert mae < 0.6 * np.abs(rows["persistence"][te] - rows["y_next"][te]).mean()
    assert (q[:, 0] <= q[:, 1]).all() and (q[:, 1] <= q[:, 2]).all()
    risk = m.injury_risk([{c: rows["X"][c][i] for c in R.INJURY_FEATURES} for i in te])
    assert ((risk > 0) & (risk < 1)).all()
