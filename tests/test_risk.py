"""Unit tests for the zone maths and the decision logic.

    python -m pytest tests -q
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from crowd_risk import RiskEstimator, ZoneGrid, zone_stats  # noqa: E402


def one_zone(px_per_m=10.0):
    return ZoneGrid(100, 100, 1, 1, px_per_m)            # 10 m x 10 m


def test_units_are_metres_per_second():
    grid = one_zone(px_per_m=10.0)
    flow = np.zeros((35, 35, 2), np.float32)
    flow[..., 0] = 0.35        # 0.35 small-image px = 1 full px = 0.1 m
    pts = np.array([[20, 20], [50, 50], [80, 80]], np.float32)
    rho, mean, var, P, n = zone_stats(grid, pts, flow, dt=0.1, flow_scale=0.35)
    assert np.isclose(mean[0], 1.0)                      # 0.1 m in 0.1 s
    assert np.isclose(rho[0], 3 / 100.0)
    assert np.isclose(var[0], 0.0)                       # all move alike


def test_counterflow_has_velocity_variance():
    """Same speed, opposite directions: speed variance would be 0."""
    grid = one_zone()
    flow = np.zeros((35, 35, 2), np.float32)
    flow[:, :17, 0] = 0.35                               # left half -> right
    flow[:, 18:, 0] = -0.35                              # right half -> left
    pts = np.array([[10, 50], [20, 50], [80, 50], [90, 50]], np.float32)
    _, mean, var, _, _ = zone_stats(grid, pts, flow, dt=0.1, flow_scale=0.35)
    assert np.isclose(mean[0], 1.0)
    assert np.isclose(var[0], 1.0)                       # Var(vx) = 1 (m/s)^2


def feed(est, t0, frames, dt, speed, count, var=0.01, rho=0.5):
    t = t0
    for _ in range(frames):
        est.update(t, np.array([rho]), np.array([var]),
                   np.array([speed]), np.array([count], float))
        t += dt
    return t


def test_persistence_is_in_seconds_not_frames():
    for fps in (6, 15):
        est = RiskEstimator(1, tau_v=0.01, persist_s=1.0, stall_speed=0.7)
        t = 0.0
        for _ in range(10 * fps):
            t = feed(est, t, 1, 1 / fps, speed=1.3, count=8)
            est.add_baseline()
        est.calibrate()
        seen = []
        for i in range(3 * fps):
            t = feed(est, t, 1, 1 / fps, speed=0.3, count=8)  # sudden stop
            seen.append(est.states()[0])
        first = seen.index("STALLED") + 1
        assert abs(first / fps - 1.0) <= 1.0 / fps + 1e-9, (fps, first)


def test_zone_empty_during_calibration_can_still_stall():
    """The old rule compared with a baseline speed of 0 and never fired."""
    est = RiskEstimator(2, tau_v=0.01, persist_s=0.5, min_people=4)
    t = 0.0
    for _ in range(150):
        est.update(t, np.array([0.5, 0.0]), np.array([0.01, 0.0]),
                   np.array([1.3, 0.0]), np.array([8.0, 0.0]))
        est.add_baseline()
        t += 1 / 15
    est.calibrate()
    assert est.borrowed == 1 and np.isclose(est.base_speed[1], 1.3)
    for _ in range(30):      # zone 1 fills with a stationary jam
        est.update(t, np.array([0.5, 1.0]), np.array([0.01, 0.0]),
                   np.array([1.3, 0.05]), np.array([8.0, 20.0]))
        st = est.states()
        t += 1 / 15
    assert st[0] == "SAFE" and st[1] in ("STALLED", "CRITICAL")


def test_calm_noise_stays_safe():
    rng = np.random.default_rng(0)
    est = RiskEstimator(4)
    t = 0.0
    for i in range(60 * 15):
        var = 0.03 * rng.lognormal(0, 0.3, 4)
        est.update(t, np.full(4, 0.3), var, 1.3 + 0.05 * rng.normal(size=4),
                   np.full(4, 8.0))
        if i < 15 * 15:
            est.add_baseline()
        elif not est.calibrated:
            est.calibrate()
        else:
            assert set(est.states()) == {"SAFE"}
        t += 1 / 15


def test_half_empty_calibration_does_not_flag_normal_traffic():
    """Seed 33: one zone among many was quiet for most of calibration
    (velocity variance is 0 below 3 people), learned a near-zero 'normal'
    pressure, and alarmed once ordinary traffic arrived."""
    rng = np.random.default_rng(1)
    Z = 8
    est = RiskEstimator(Z, tau_v=0.01)
    t = 0.0
    for i in range(190):
        var = 0.03 * rng.lognormal(0, 0.2, Z)
        n = np.full(Z, 8.0)
        if i < 120:                       # zone 7 quiet for the first 8 s
            var[7], n[7] = 0.0, 2.0
        est.update(t, np.full(Z, 0.3), var, np.full(Z, 1.3), n)
        est.add_baseline()
        t += 1 / 15
    est.calibrate()
    for _ in range(60):                   # ordinary traffic everywhere
        est.update(t, np.full(Z, 0.3), 0.03 * rng.lognormal(0, 0.2, Z),
                   np.full(Z, 1.3), np.full(Z, 8.0))
        assert set(est.states()) == {"SAFE"}
        t += 1 / 15


def test_scale_only_homography_matches_single_scale():
    """An overhead camera's homography is a pure scale: same zones, same
    densities, same velocities as --px-per-m."""
    from crowd_risk import parse_homography
    Hm = parse_homography("0,0,0,0;960,0,16,0;960,540,16,9;0,540,0,9")
    a = ZoneGrid(960, 540, 8, 4, 60.0)
    b = ZoneGrid(960, 540, 8, 4, 60.0, homography=Hm)
    pts = np.array([[10, 10], [500, 300], [955, 535], [130, 400]], np.float32)
    assert (a.index(pts) == b.index(pts)).all()
    assert np.allclose(b.area_m2, 2.0 * 2.25)
    disp = np.array([[6.0, 0.0]] * 4)             # 6 px = 0.1 m
    assert np.allclose(b.velocity(pts, disp, 0.1), [[1.0, 0.0]] * 4, atol=1e-6)


def test_tilted_homography_measures_ground_speed():
    """Far side of the floor squeezed to half width: one pixel there is two
    pixels' worth of ground. The same 1 m/s walk must read 1 m/s near and far."""
    from crowd_risk import parse_homography
    Hm = parse_homography("240,0,0,0;720,0,16,0;960,540,16,9;0,540,0,9")
    g = ZoneGrid(960, 540, 4, 3, 60.0, homography=Hm)
    near = g.to_ground([[480, 530]])[0]
    far = g.to_ground([[480, 10]])[0]
    pts = np.array([[480, 530], [480, 10]], np.float64)
    # where each point is after 1 m along x, mapped back into the image
    import cv2
    ahead = cv2.perspectiveTransform(np.array([[near + (1, 0)], [far + (1, 0)]]),
                                     g.Hinv).reshape(-1, 2)
    v = g.velocity(ahead, ahead - pts, 1.0)
    assert np.allclose(v, [[1, 0], [1, 0]], atol=1e-3)
    # the image also shows floor beyond the 16 x 9 m rectangle: its corners
    # look out to x = -8 m and 24 m, a 32 / 16 m trapezoid of 216 m^2
    assert np.isclose(np.sum(g.area_m2[np.isfinite(g.area_m2)]), (32 + 16) / 2 * 9, rtol=1e-3)


def test_uneven_edges_put_small_zones_at_the_gate():
    g = ZoneGrid(960, 540, 6, 4, 60.0, x_edges=np.array([0, 8, 10, 11, 12, 16.0]),
                 y_edges=np.array([0, 4.5, 9.0]))
    assert g.gx == 5 and g.gy == 2
    assert np.allclose(g.area_m2.reshape(2, 5)[0], [36, 9, 4.5, 4.5, 18])
    assert g.index(np.array([[10.5 * 60, 1.0]]))[0] == 2
