import importlib.util
import math
import os

import numpy as np

from visual_servo import servo_core as sc

spec = importlib.util.spec_from_file_location(
    'calibrate_mount', os.path.join(os.path.dirname(__file__), '..', 'tools', 'calibrate_mount.py'))
cm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cm)

TRUE = [0.0915, 0.0062, math.radians(1.5), math.radians(0.6), math.radians(-0.4)]


def synthetic(noise, seed=0, poses=8):
    rng = np.random.default_rng(seed)
    samples = []
    for k, bearing in enumerate((0.0, 1.0, -1.0), start=1):
        marker = np.array([0.42 * math.cos(bearing), 0.42 * math.sin(bearing), 0.20])
        while sum(s['placement'] == k for s in samples) < poses:
            q = np.array([bearing + rng.uniform(-1.6, 1.6), rng.uniform(-2.2, 2.2)])
            p = cm.predict(TRUE, sc.CAM_BOTTOM_Z, q, marker)
            if not (0.15 < p[2] < 0.5 and abs(math.atan2(p[0], p[2])) < 0.4):
                continue
            r = p / np.linalg.norm(p)
            sigma_t = cm.SIGMA_PX * p[2] / cm.FOCAL_PX
            sigma_d = cm.SIGMA_RANGE * (p[2] / cm.SIGMA_RANGE_AT) ** 2
            e = rng.normal(0, sigma_t, 3)
            p = p + noise * (e - (e @ r) * r + rng.normal(0, sigma_d) * r)
            samples.append(dict(placement=k, q=q.tolist(), p=p.tolist()))
    return samples


def test_mount_transform_default_is_unchanged():
    assert np.allclose(sc.mount_transform(), sc.mount_transform(sc.CAM_CENTER_Y, sc.CAM_BOTTOM_Z, sc.CAM_BACK_X, 0, 0, 0))
    assert np.allclose(sc.mount_transform()[:3, 3], [0.1085, 0.0323, 0.0286], atol=2e-4)


def test_fit_recovers_the_mount_without_noise():
    res = cm.fit(synthetic(0.0))
    assert np.allclose(res['mount'], TRUE, atol=1e-6)
    assert res['rms_across'] < 1e-6


def test_fit_with_noise_is_within_a_millimetre():
    errors = []
    for seed in range(5):
        res = cm.fit(synthetic(1.0, seed))
        errors.append(np.abs(np.array(res['mount']) - TRUE))
    errors = np.array(errors)
    assert errors[:, 0].max() < 0.001 and errors[:, 1].max() < 0.002
    assert math.degrees(errors[:, 2].max()) < 0.15


def test_report_runs_and_reduces_base_frame_scatter():
    samples = synthetic(1.0)
    text, res = cm.report(samples, True, sc.CAM_BOTTOM_Z)
    before = cm.base_scatter(samples, cm.NOMINAL, sc.CAM_BOTTOM_Z)
    after = cm.base_scatter(samples, res['mount'], sc.CAM_BOTTOM_Z)
    assert all(after[k] < before[k] for k in before)
    assert 'cam_center_y' in text and 'left out' in text
