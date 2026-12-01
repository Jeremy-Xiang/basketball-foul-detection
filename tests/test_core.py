import numpy as np
import pytest

from foulvision import contact, features, pack, skeleton as sk, synth
from foulvision.smooth import interp_nan, smooth_deriv
from foulvision.track import Tracker


def test_center_stays_close_when_torso_keypoints_go_missing():
    k = synth.TEMPLATE * 200 + 500           # body height = 200 px
    full = sk.center(k)
    for miss in sk.TORSO:                     # one missing: a diagonal is used, within 2.5% of body height
        k2 = k.copy()
        k2[miss] = np.nan
        assert np.linalg.norm(sk.center(k2) - full) < 0.025 * 200
        naive = np.nanmean(k2[sk.TORSO], axis=0)
        assert np.linalg.norm(sk.center(k2) - full) < np.linalg.norm(naive - full)
    k3 = k.copy()
    k3[[sk.LSHO, sk.LHIP]] = np.nan           # side-on: same-side pair, flagged by its mode
    c, mode = sk.center(k3, return_mode=True)
    assert mode == 4 and np.linalg.norm(c - full) < 0.1 * 200
    k4 = k.copy()
    k4[[sk.LSHO, sk.RSHO]] = np.nan           # hips only: refuse rather than return a badly biased centre
    assert np.isnan(sk.center(k4)).all()


def test_interp_respects_max_gap():
    x = np.array([0, np.nan, 2, np.nan, np.nan, np.nan, 6.0])
    assert np.allclose(interp_nan(x), np.arange(7))
    out = interp_nan(x, max_gap=1)
    assert out[1] == 1 and np.isnan(out[3:6]).all()


def test_smooth_deriv_recovers_constant_acceleration():
    fps = 60
    t = np.arange(120) / fps
    x = np.stack([3 * t + 0.5 * 4 * t ** 2, -2 * t], 1)
    _, v, a = smooth_deriv(x, fps)
    assert np.allclose(a[20:-20, 0], 4, atol=1e-6) and np.allclose(v[20:-20, 1], -2, atol=1e-6)


def test_hinge_fit_finds_time_and_size_of_velocity_change():
    fps, t_c = 30, 60.0
    t = np.arange(120)
    tau = (t - t_c) / fps
    x = np.stack([1.0 * tau + 2.0 * np.clip(tau - 0.1, 0, None), 0.3 * tau], 1)
    x += np.random.default_rng(0).normal(0, 0.003, x.shape)
    fit = features.hinge_fit(x, t_c, fps)
    assert abs((fit["t0"] - t_c) / fps - 0.1) < 0.012
    assert np.allclose(fit["dv"], [2.0, 0.0], atol=0.08) and fit["gain"] > 0.9


def test_no_event_when_players_never_touch():
    rng = np.random.default_rng(1)
    sim = synth.simulate(rng, n_bystanders=0)
    kp = synth.to_tracks(sim)["kp"].copy()
    kp[1] += 3 * sim["truth"]["S"]  # move the second player three body heights away
    assert contact.find_events(kp, 30) == []


@pytest.mark.parametrize("fps", [30, 60])
def test_features_match_ground_truth_on_synthetic_plays(fps):
    rng = np.random.default_rng(42)
    lat, sign, mag, found = [], [], [], 0
    n = 60
    for _ in range(n):
        sim = synth.simulate(rng, fps=fps)
        rows = features.analyse(synth.to_tracks(sim))
        if not rows:
            continue
        r, t = rows[0], sim["truth"]
        if r["reactor_track"] != 0:
            continue
        found += 1
        lat.append(abs(r["latency_ms"] - t["latency_ms"]))
        sign.append(np.sign(r["initiator_index"]) == np.sign(t["initiator_index"]))
        mag.append(abs(r["mag_ratio"] - t["mag_ratio"]))
    assert found >= 0.88 * n
    assert np.median(lat) < 15 and np.mean(sign) > 0.95 and np.median(mag) < 0.1


def test_tracker_keeps_identities_through_a_crossing():
    T = 60
    trk = Tracker()
    red, white = np.zeros(32, np.float32), np.zeros(32, np.float32)
    red[0], white[5] = 1, 1
    for t in range(T):
        dets = []
        for x0, v, hist in ((300.0, 6.0, red), (660.0, -6.0, white)):  # they pass through each other at t=30
            k = synth.TEMPLATE * 180 + [x0 + v * t, 400.0]
            dets.append(dict(kp=k, raw=k, sc=np.full(17, 0.9), hist=hist))
        trk.step(dets[::-1] if t % 2 else dets, t)
    out = trk.export(T)
    assert out["kp"].shape[0] == 2
    x = sk.center(out["kp"])[:, :, 0]
    assert all(np.all(np.diff(x[n]) > 0) or np.all(np.diff(x[n]) < 0) for n in range(2))


def test_edited_clip_repair_removes_freeze_and_rejoins_tracks():
    """A freeze before the contact, during which every track dies and is reborn under a new identity."""
    from foulvision import edited
    rng = np.random.default_rng(3)
    sim = synth.simulate(rng, cls=0, n_bystanders=2, camera=False)
    tr = synth.to_tracks(sim)
    fps, t_c = 30, int(sim["truth"]["t_c"])
    f0, n_fz = t_c - 12, 45                      # freeze 0.4 s before first touch, 1.5 s long
    N, T = tr["kp"].shape[:2]

    def freeze(x):
        return np.concatenate([x[:, :f0], np.repeat(x[:, f0 - 1:f0], n_fz, axis=1), x[:, f0:]], axis=1)
    raw, sc = freeze(tr["raw"]), freeze(tr["sc"])
    # identities change across the freeze: frames after it belong to new track rows
    raw2 = np.full((2 * N,) + raw.shape[1:], np.nan)
    sc2 = np.zeros((2 * N,) + sc.shape[1:])
    raw2[:N, :f0 + 5], sc2[:N, :f0 + 5] = raw[:, :f0 + 5], sc[:, :f0 + 5]
    raw2[N:, f0 + n_fz:], sc2[N:, f0 + n_fz:] = raw[:, f0 + n_fz:], sc[:, f0 + n_fz:]
    Tn = raw2.shape[1]
    broken = dict(kp=raw2.copy(), raw=raw2, sc=sc2, fps=float(fps), shot=np.zeros(Tn, int), inlier=np.ones(Tn),
                  cam=np.tile(np.eye(3), (Tn, 1, 1)))
    r, info = edited.repair(broken)
    assert info["freeze_frame"] == f0 and info["n_frozen"] >= n_fz - 2
    assert r["kp"].shape[0] == N and info["n_stitched"] == N and r["kp"].shape[1] == T + n_fz - info["n_frozen"]
    row, _, _ = features.analyse_edited(broken)
    assert row["selection"] == "after_freeze" and {row["reactor_track"], row["other_track"]} == {0, 1}
    assert abs(row["latency_ms"] - sim["truth"]["latency_ms"]) < 40
    assert np.sign(row["initiator_index"]) == np.sign(sim["truth"]["initiator_index"])


def test_pack_round_trip_keeps_the_measurement(tmp_path):
    from foulvision import edited
    sim = synth.simulate(np.random.default_rng(5), cls=0, n_bystanders=2, camera=False)
    r, info = edited.repair(synth.to_tracks(sim))
    a = features.analyse_repaired(r, info)
    pack.save(tmp_path / "x.npz", r, info)
    b = features.analyse_repaired(*pack.load(tmp_path / "x.npz"))
    assert abs(a["latency_ms"] - b["latency_ms"]) < 10 and abs(a["initiator_index"] - b["initiator_index"]) < 0.05


def test_limb_features_see_a_thrown_head_and_arms():
    fps, T, i_c = 30, 60, 30
    k = np.zeros((T, 17, 2))
    k[:, [sk.LSHO, sk.RSHO]] = [[-0.1, -0.25], [0.1, -0.25]]
    k[:, [sk.LHIP, sk.RHIP]] = [[-0.08, 0.05], [0.08, 0.05]]
    k[:, [sk.NOSE, sk.LEYE, sk.REYE, sk.LEAR, sk.REAR]] = [0.0, -0.4]
    k[:, [sk.LWRI, sk.RWRI]] = [[-0.15, 0.0], [0.15, 0.0]]
    still = features.limb_features(k, sk.center(k), i_c, fps)
    t = np.clip(np.arange(T) - i_c, 0, 6)[:, None] / 6.0
    k[:, sk.NOSE] += t * [0.15, 0.0]                       # head goes back
    k[:, sk.LWRI] += t * [0.0, -0.5]                       # one arm goes up past the shoulder
    thrown = features.limb_features(k, sk.center(k), i_c, fps)
    assert abs(still["head_snap"]) < 1e-6 and abs(still["arm_fling"]) < 1e-6
    assert thrown["head_snap"] > 0.1 and thrown["arm_fling"] > 1.0 and thrown["arms_up"] > 0.4


def test_tiled_backend_merges_a_person_seen_in_both_tiles():
    from foulvision import pose

    def backend(tile):   # one person at x = 900..940 of the full 1920 frame, visible in both 1080-wide tiles
        x0 = 0 if tile[0, 0, 0] == 0 else 840
        k = np.zeros((1, 17, 2))
        k[0, :, 0] = np.linspace(900, 940, 17) - x0
        k[0, :, 1] = np.linspace(300, 460, 17)
        return k, np.full((1, 17), 0.9 if x0 == 0 else 0.8)
    frame = np.zeros((1080, 1920, 3), np.uint8)
    frame[:, 840:] = 1
    K, S = pose.tiled(backend, 2)(frame)
    assert K.shape == (1, 17, 2) and abs(K[0, 0, 0] - 900) < 1e-6 and S[0, 0] == 0.9
