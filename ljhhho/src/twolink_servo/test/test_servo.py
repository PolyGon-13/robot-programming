import math

import numpy as np
import pytest

from twolink_servo import kinematics as kin
from twolink_servo.servo_core import ServoController

MOUNT = kin.Mount()


def test_cam_base_roundtrip():
    q = (0.3, 1.2)
    p = (0.05, 0.0, 0.25)
    m = kin.cam_to_base(p, q, MOUNT)
    x, z = kin.base_to_cam(m, q, MOUNT)
    assert x == pytest.approx(p[0], abs=1e-12)
    assert z == pytest.approx(p[2], abs=1e-12)


@pytest.mark.parametrize('d', [0.15, 0.20, 0.30])
@pytest.mark.parametrize('q_true', [(0.0, math.pi / 2), (0.5, 1.0), (-0.8, 2.0), (1.2, 0.4)])
def test_ik_centers_and_keeps_distance(d, q_true):
    # q_true 자세의 카메라 앞 d 지점에 마커를 두면 IK 가 그 자세를 되찾아야 한다
    l2, alpha = kin.virtual_link(MOUNT, d)
    cam, h = kin.camera_pose(q_true, MOUNT)
    m = cam + d * np.array([math.cos(h), math.sin(h)])
    q, ok, _ = kin.ik(m, l2, alpha, elbow=1.0)
    assert ok
    x, z = kin.base_to_cam(m, q, MOUNT)
    assert x == pytest.approx(0.0, abs=1e-9)        # 좌우 중앙
    assert z == pytest.approx(d, abs=1e-9)          # 거리 유지
    assert q == pytest.approx(np.array(q_true), abs=1e-9)


@pytest.mark.parametrize('r_scale', [0.3, 1.6])
def test_center_only_when_unreachable(r_scale):
    l2, alpha = kin.virtual_link(MOUNT, 0.2)
    r_lo, r_hi = kin.reach_range(l2)
    r = r_lo * r_scale if r_scale < 1 else r_hi * r_scale
    m = r * np.array([math.cos(0.7), math.sin(0.7)])
    q, ok, _ = kin.ik(m, l2, alpha)
    assert not ok
    res = kin.center_only(m, q[1], MOUNT)
    if res is None:
        pytest.skip('너무 가까워 광축으로 지날 수 없음')
    q1, t = res
    x, z = kin.base_to_cam(m, (q1, q[1]), MOUNT)
    assert x == pytest.approx(0.0, abs=1e-9)
    assert z == pytest.approx(t, abs=1e-9)


def run_loop(path, seconds=8.0, dt=1 / 30, tau=0.12, noise=0.0, seed=0):
    """간단한 폐루프: 로봇 1차 지연 + 명령 10 Hz 반영."""
    rng = np.random.default_rng(seed)
    q = np.array([0.0, math.pi / 2])
    ctrl = ServoController(MOUNT, d_goal=0.2)
    ctrl.reset(q)
    target = q.copy()
    errs = []
    t = 0.0
    k = 0
    while t < seconds:
        m = path(t)
        x, z = kin.base_to_cam(m, q, MOUNT)
        if z > 0.05 and abs(math.atan2(x, z)) < math.radians(27.8):
            ctrl.update_marker((x + rng.normal(0, noise), 0.0, z + rng.normal(0, 3 * noise)), q.copy(), t)
        q_cmd, info = ctrl.step(t, dt)
        if k % 3 == 0:
            target = q_cmd.copy()
        for _ in range(10):
            q = q + (target - q) * (1 - math.exp(-(dt / 10) / tau))
        errs.append((t, math.degrees(math.atan2(x, z)), z - 0.2))
        t += dt
        k += 1
    return np.array(errs)


def home_center():
    cam, h = kin.camera_pose((0.0, math.pi / 2), MOUNT)
    return cam, np.array([math.cos(h), math.sin(h)])


def test_closed_loop_step_converges():
    cam, u = home_center()
    w = np.array([-u[1], u[0]])
    goal = cam + 0.2 * u + 0.06 * w             # 시작 시 6 cm 옆, 화각 안
    errs = run_loop(lambda t: goal)
    tail = errs[errs[:, 0] > 4.0]
    assert np.max(np.abs(tail[:, 1])) < 0.5      # deg
    assert np.max(np.abs(tail[:, 2])) < 0.003    # m


def test_closed_loop_moving_marker_tracks():
    cam, u = home_center()
    w = np.array([-u[1], u[0]])
    errs = run_loop(lambda t: cam + 0.2 * u + 0.08 * math.sin(2 * math.pi * 0.1 * t) * w,
                    seconds=20.0, noise=0.001)
    tail = errs[errs[:, 0] > 3.0]
    assert np.sqrt(np.mean(tail[:, 1] ** 2)) < 6.0
    assert np.max(np.abs(tail[:, 1])) < 20.0     # 화각(±27.8) 안에 유지


# ---------------------------------------------------------------- 정면(평행) + 좌우 중앙
def facing_marker(q, t):
    """자세 q 에서 카메라 광축 위 t 거리에, 카메라를 정면으로 보는 마커."""
    cam, h = kin.camera_pose(q, MOUNT)
    return cam + t * np.array([math.cos(h), math.sin(h)]), kin.wrap(h + math.pi)


@pytest.mark.parametrize('q_true', [(0.0, math.pi / 2), (0.5, 1.0), (-0.6, 1.8), (1.0, 0.6)])
@pytest.mark.parametrize('t', [0.2, 0.3, 0.45])
def test_parallel_exact_solution(q_true, t):
    m, n_yaw = facing_marker(q_true, t)
    res = kin.solve_parallel(m, n_yaw, MOUNT, q_ref=np.array(q_true) + 0.1)
    assert res is not None
    q, e_par, dist = res
    x, z = kin.base_to_cam(m, q, MOUNT)
    assert x == pytest.approx(0.0, abs=1e-9)                  # 좌우 중앙 (정확)
    assert abs(e_par) < math.radians(0.5)                     # 정면
    _, h = kin.camera_pose(q, MOUNT)
    assert abs(kin.wrap(h - (n_yaw + math.pi))) < math.radians(0.5)
    assert z == pytest.approx(dist, abs=1e-9)


@pytest.mark.parametrize('deg', [80, -80])
def test_parallel_limited_keeps_center(deg):
    # 마커가 크게 옆을 보고 있어 정면이 불가능해도 좌우 중앙은 정확히 맞추고, 평행은 지금보다 나빠지지 않는다.
    # 홈 자세 근처에서는 중앙을 유지한 채 만들 수 있는 카메라 방향의 최대값이 현재 방향(90도)이라
    # +쪽 회전은 따라갈 수 없고(구조적 한계), -쪽 회전은 따라가서 오차가 줄어든다.
    m, n_yaw = facing_marker((0.0, math.pi / 2), 0.2)
    res = kin.solve_parallel(m, n_yaw + math.radians(deg), MOUNT, q_ref=np.array([0.0, math.pi / 2]),
                             t_range=(0.10, 0.30))
    assert res is not None
    q, e_par, _ = res
    x, _ = kin.base_to_cam(m, q, MOUNT)
    assert x == pytest.approx(0.0, abs=1e-9)
    assert abs(e_par) <= math.radians(80) + 1e-6
    if deg < 0:
        assert abs(e_par) < math.radians(40)


def test_normal_yaw_roundtrip():
    q = (0.3, 1.4)
    _, h = kin.camera_pose(q, MOUNT)
    for rel in (-0.5, 0.0, 0.4):
        n_yaw = h + math.pi + rel
        # 광학 좌표계에서의 마커 자세 (x 오른쪽, y 위, z 법선)
        to_opt = np.array([[math.sin(h), -math.cos(h), 0.0], [0.0, 0.0, -1.0], [math.cos(h), math.sin(h), 0.0]])
        zb = np.array([math.cos(n_yaw), math.sin(n_yaw), 0.0])
        yb = np.array([0.0, 0.0, 1.0])
        rot = to_opt @ np.column_stack([np.cross(yb, zb), yb, zb])
        quat = kin.matrix_to_quat(rot)
        assert kin.normal_yaw_in_base(quat, q, MOUNT) == pytest.approx(kin.wrap(n_yaw), abs=1e-9)
        _, _, e_par = kin.marker_errors((0, 0, 0.2), quat)
        assert e_par == pytest.approx(-rel, abs=1e-9) or e_par == pytest.approx(rel, abs=1e-9)


# ---------------------------------------------------------------- 거리 우선 (balanced)
@pytest.mark.parametrize('q_true', [(0.0, math.pi / 2), (0.5, 1.0), (-0.6, 1.8)])
@pytest.mark.parametrize('d', [0.2, 0.3])
def test_weighted_distance_only_matches_ik(q_true, d):
    cam, h = kin.camera_pose(q_true, MOUNT)
    m = cam + d * np.array([math.cos(h), math.sin(h)])
    q, t, _ = kin.solve_weighted(m, MOUNT, q_ref=np.array(q_true) + 0.05, d_goal=d)
    x, z = kin.base_to_cam(m, q, MOUNT)
    assert x == pytest.approx(0.0, abs=1e-9)                  # 좌우 중앙
    assert z == pytest.approx(d, abs=1e-3)                     # 거리 유지
    assert q == pytest.approx(np.array(q_true), abs=0.02)


@pytest.mark.parametrize('deg', [-25, 25])
def test_weighted_keeps_distance_first(deg):
    # 마커가 돌아가 있어도 거리는 거의 유지하고(우선), 평행은 거리 모드보다 나빠지지 않는다
    q0 = np.array([0.4, 1.2])
    cam, h = kin.camera_pose(q0, MOUNT)
    m = cam + 0.2 * np.array([math.cos(h), math.sin(h)])
    n_yaw = kin.wrap(h + math.pi + math.radians(deg))
    q, t, e_par = kin.solve_weighted(m, MOUNT, q0, 0.2, normal_yaw=n_yaw, w_par=0.3)
    x, _ = kin.base_to_cam(m, q, MOUNT)
    assert x == pytest.approx(0.0, abs=1e-9)
    assert abs(t - 0.2) < 0.02                                # 거리 오차 2 cm 이내
    assert abs(e_par) <= math.radians(abs(deg)) + 1e-6       # 평행은 같거나 개선
