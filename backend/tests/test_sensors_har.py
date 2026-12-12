import numpy as np

from app.har import HARNet, Recognizer, augment, count_reps, features, frame_accuracy, viterbi
from app.sensors import ACTIVITIES, FS, REP_ACTIVITIES, dataset, make_subject, simulate, windows, workout


def test_simulator_is_reproducible_and_physical():
    s = make_subject(3)
    a, _ = simulate("rest", 10, s, np.random.default_rng(1))
    b, _ = simulate("rest", 10, s, np.random.default_rng(1))
    assert np.array_equal(a, b)
    assert a.shape == (10 * FS, 6)
    # At rest the accelerometer mostly measures gravity: about 1 g.
    assert abs(np.median(np.linalg.norm(a[:, :3], axis=1)) - 1.0) < 0.15
    run, _ = simulate("running", 10, s, np.random.default_rng(2))
    assert run[:, :3].std(axis=0).mean() > 3 * a[:, :3].std(axis=0).mean()


def test_windows_and_dataset_shapes():
    x = np.zeros((500, 6), np.float32)
    w = windows(x, 128, 64)
    assert w.shape == (6, 6, 128)
    X, y, g = dataset(n_subjects=2, seconds=30)
    assert X.shape[1:] == (6, 128)
    assert set(y) == set(range(len(ACTIVITIES)))
    assert set(g) == {0, 1}
    assert features(X[:5]).shape[0] == 5


def test_rep_counter_is_close_to_truth():
    errors = []
    for sid in range(20):
        subject, rng = make_subject(700 + sid), np.random.default_rng(sid)
        for activity in sorted(REP_ACTIVITIES):
            x, reps = simulate(activity, 30, subject, rng)
            errors.append(abs(count_reps(x)["reps"] - reps))
    assert np.mean(errors) < 1.0
    assert np.mean(np.array(errors) <= 1) > 0.9


def test_viterbi_removes_short_blips():
    p = np.full((30, 3), 0.05)
    p[:, 0] = 0.9
    p[14, :] = [0.2, 0.75, 0.05]  # one confident-ish wrong window
    assert (viterbi(np.log(p)) == 0).all()


def test_augmentation_keeps_shape_and_gravity():
    s = make_subject(1)
    w = windows(simulate("rest", 10, s, np.random.default_rng(0))[0])
    out = augment(w, np.random.default_rng(0))
    assert out.shape == w.shape
    g = np.linalg.norm(out[:, :3], axis=1).mean()
    assert 0.8 < g < 1.2  # rotations don't change gravity's size


def test_model_forward_and_save_load(tmp_path):
    model = HARNet()
    rec = Recognizer(model, np.zeros((1, 6, 1), np.float32), np.ones((1, 6, 1), np.float32))
    rec.save(tmp_path)
    again = Recognizer.load(tmp_path)
    x = np.random.default_rng(0).normal(size=(4, 6, 128)).astype(np.float32)
    assert np.allclose(rec.predict_proba(x), again.predict_proba(x), atol=1e-6)
    assert np.allclose(rec.predict_proba(x).sum(1), 1)


def test_frame_accuracy():
    truth = [{"activity": "rest", "start": 0, "end": 10}, {"activity": "walking", "start": 10, "end": 20}]
    pred = [{"activity": "rest", "start": 0, "end": 12}, {"activity": "walking", "start": 12, "end": 20}]
    assert abs(frame_accuracy(pred, truth, 20) - 0.9) < 0.01


def test_trained_model_segments_a_workout(artifacts):
    rec = Recognizer.load(artifacts)
    x, truth = workout("run_commute", 101)
    out = rec.analyse(x)
    assert out["segments"][0]["start"] == 0
    assert abs(out["segments"][-1]["end"] - len(x) / FS) < 0.1
    assert all(s["activity"] in ACTIVITIES for s in out["segments"])
