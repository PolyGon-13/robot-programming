import cv2
import numpy as np
import pytest

from marker_detection import marker_pose as mp

K = np.array([[649.37, 0.0, 644.55], [0.0, 649.37, 367.51], [0.0, 0.0, 1.0]])
D = np.zeros(5)
SIZE = (1280, 720)
LENGTH = 0.06
DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)


def render(rvec, tvec, marker_id=0, noise=0.0, seed=0):
    cells = 6
    scale = 40
    tex = np.full((cells * scale + 2 * scale, cells * scale + 2 * scale), 255, np.uint8)
    tex[scale:-scale, scale:-scale] = cv2.aruco.drawMarker(DICT, marker_id, cells * scale)
    half = LENGTH / 2 * (cells + 2) / cells
    obj = np.array([[-half, half, 0], [half, half, 0], [half, -half, 0], [-half, -half, 0]], np.float32)
    img_pts, _ = cv2.projectPoints(obj, np.asarray(rvec, float), np.asarray(tvec, float), K, D)
    n = tex.shape[0]
    src = np.array([[0, 0], [n - 1, 0], [n - 1, n - 1], [0, n - 1]], np.float32)
    h = cv2.getPerspectiveTransform(src, img_pts.reshape(4, 2).astype(np.float32))
    img = cv2.warpPerspective(tex, h, SIZE, flags=cv2.INTER_AREA, borderValue=128)
    img = cv2.GaussianBlur(img, (3, 3), 0.7).astype(float)
    if noise:
        img += np.random.default_rng(seed).normal(0, noise, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def detect(img, marker_id=-1):
    corners, ids, _ = cv2.aruco.detectMarkers(img, DICT, parameters=mp.detector_parameters())
    index, count = mp.pick_marker(corners, ids, marker_id)
    return (None if index is None else mp.refine_corners(img, corners[index][0])), count


def facing(tilt_x=0.0, tilt_y=0.0):
    rot = cv2.Rodrigues(np.array([np.pi, 0.0, 0.0]))[0]
    rot = cv2.Rodrigues(np.array([tilt_x, tilt_y, 0.0]))[0] @ rot
    return cv2.Rodrigues(rot)[0].ravel()


@pytest.mark.parametrize('tvec, tilt', [((0.0, 0.0, 0.20), (0.0, 0.3)), ((0.08, -0.02, 0.25), (0.2, -0.4)),
                                         ((-0.10, 0.03, 0.40), (-0.3, 0.2)), ((0.15, 0.0, 0.22), (0.0, 0.35))])
def test_pose_is_recovered(tvec, tilt):
    rvec = facing(*tilt)
    corner, count = detect(render(rvec, tvec, noise=2.0))
    assert count == 1
    out = mp.PoseSolver(LENGTH).solve(corner, K, D)
    assert out is not None
    r, t, err, _ = out
    assert np.allclose(t, tvec, atol=0.002 * (tvec[2] / 0.2) ** 2)
    assert float(mp.normal_of(r) @ mp.normal_of(rvec)) > np.cos(np.radians(2.0))
    assert err < 1.0


def test_adaptive_window_follows_marker_size():
    assert mp.refine_window(30) == mp.REFINE_WINDOW_MIN
    assert mp.refine_window(100) == 5
    assert mp.refine_window(400) == mp.REFINE_WINDOW_MAX


def test_refinement_improves_corners():
    rvec, tvec = facing(0.1, 0.3), (0.03, 0.01, 0.2)
    truth, _ = cv2.projectPoints(mp.object_points(LENGTH), rvec, np.array(tvec), K, D)
    raw_err, fine_err = [], []
    for seed in range(5):
        img = render(rvec, tvec, noise=3.0, seed=seed)
        corners, ids, _ = cv2.aruco.detectMarkers(img, DICT, parameters=mp.detector_parameters())
        raw_err.append(np.abs(corners[0][0] - truth.reshape(4, 2)).mean())
        fine_err.append(np.abs(mp.refine_corners(img, corners[0][0]) - truth.reshape(4, 2)).mean())
    assert np.mean(fine_err) < np.mean(raw_err)
    assert np.mean(fine_err) < 0.25


def test_marker_cut_by_the_edge_is_flagged():
    inside = np.array([[100, 100], [200, 100], [200, 200], [100, 200]], float)
    assert not mp.touches_border(inside, *SIZE)
    assert mp.touches_border(inside + [1085, 0], *SIZE)
    assert mp.touches_border(inside - [99, 0], *SIZE)
    assert mp.touches_border(inside + [0, 520], *SIZE)


def test_pick_marker_needs_exactly_one_candidate():
    ids = np.array([[3], [7]])
    assert mp.pick_marker([0, 1], ids, -1) == (None, 2)
    assert mp.pick_marker([0, 1], ids, 7) == (1, 1)
    assert mp.pick_marker([0, 1], ids, 5) == (None, 0)
    assert mp.pick_marker([], None, -1) == (None, 0)


def test_ambiguous_view_keeps_the_previous_side():
    rng = np.random.default_rng(1)
    tvec = np.array([0.0, 0.0, 0.6])
    obj = mp.object_points(LENGTH)
    plain, tracked = [], []
    solver = mp.PoseSolver(LENGTH)
    fresh_flips = 0
    for i in range(300):
        rvec = facing(0.0, 0.12)
        pts, _ = cv2.projectPoints(obj, rvec, tvec, K, D)
        pts = pts.reshape(4, 2) + rng.normal(0, 0.25, (4, 2))
        one = mp.PoseSolver(LENGTH).solve(pts, K, D)
        out = solver.solve(pts, K, D, stamp=i / 30)
        plain.append(mp.normal_of(one[0])[0])
        tracked.append(mp.normal_of(out[0])[0])
    plain, tracked = np.sign(plain), np.sign(tracked)
    truth = np.sign(mp.normal_of(facing(0.0, 0.12))[0])
    assert np.mean(tracked == truth) > 0.9          # few flips is only good if it is the right side
    assert np.sum(plain[1:] != plain[:-1]) > 5
    # AMBIGUITY_RATIO 1.2 favours 0.2 m accuracy over far-range flip suppression (was < plain / 3 at 2.0)
    assert np.sum(tracked[1:] != tracked[:-1]) < 0.8 * np.sum(plain[1:] != plain[:-1])
    assert solver.flips_avoided > 0


def test_stale_history_is_not_used():
    solver = mp.PoseSolver(LENGTH)
    pts, _ = cv2.projectPoints(mp.object_points(LENGTH), facing(0.0, 0.3), np.array([0.0, 0.0, 0.2]), K, D)
    solver.solve(pts.reshape(4, 2), K, D, stamp=0.0)
    solver.normal = -solver.normal
    r = solver.solve(pts.reshape(4, 2), K, D, stamp=5.0)[0]
    assert float(mp.normal_of(r) @ mp.normal_of(facing(0.0, 0.3))) > 0.999


def test_bad_corners_give_no_pose():
    solver = mp.PoseSolver(LENGTH)
    assert solver.solve(np.full((4, 2), np.nan), K, D) is None
    assert solver.solve(np.array([[0, 0], [900, 10], [20, 700], [400, 300]], float), K, D) is None


def test_quaternion_matches_rotation():
    rvec = facing(0.2, -0.3)
    q = mp.rvec_to_quat(rvec)
    x, y, z, w = q
    rot = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                    [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                    [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    assert np.allclose(rot, cv2.Rodrigues(rvec)[0], atol=1e-9)
    assert np.allclose(mp.rvec_to_quat(np.zeros(3)), [0, 0, 0, 1])


def ambiguous_view(seed):
    """Noisy near-frontal corners whose two IPPE candidates are within the ambiguity ratio."""
    rng = np.random.default_rng(seed)
    obj = mp.object_points(LENGTH)
    for _ in range(500):
        pts, _ = cv2.projectPoints(obj, facing(0.0, 0.05), np.array([0.0, 0.0, 0.6]), K, D)
        pts = pts.reshape(4, 2) + rng.normal(0, 0.4, (4, 2))
        _, rvecs, _, errs = cv2.solvePnPGeneric(obj, pts.reshape(4, 1, 2).astype(np.float64), K, D,
                                                flags=cv2.SOLVEPNP_IPPE_SQUARE)
        e = np.asarray(errs).reshape(-1)
        order = np.argsort(e)
        if len(e) > 1 and e[order[0]] < e[order[1]] < mp.AMBIGUITY_RATIO * e[order[0]]:
            return pts, rvecs[order[0]], rvecs[order[1]], e[order[0]], e[order[1]]
    raise AssertionError('no ambiguous view found')


def test_history_does_not_drop_a_frame_whose_best_candidate_passes():
    pts, r_best, r_other, e_best, e_other = ambiguous_view(3)
    solver = mp.PoseSolver(LENGTH, max_reprojection=(e_best + e_other) / 2)
    solver.normal, solver.stamp = mp.normal_of(r_other), 0.0   # history prefers the failing candidate
    out = solver.solve(pts, K, D, stamp=0.03)
    assert out is not None
    assert float(mp.normal_of(out[0]) @ mp.normal_of(r_best)) > 0.999


def test_history_from_the_future_is_not_used():
    pts, r_best, r_other, _, _ = ambiguous_view(4)
    solver = mp.PoseSolver(LENGTH)
    solver.normal, solver.stamp = mp.normal_of(r_other), 1.0
    out = solver.solve(pts, K, D, stamp=0.9)                    # older than the history
    assert float(mp.normal_of(out[0]) @ mp.normal_of(r_best)) > 0.999
