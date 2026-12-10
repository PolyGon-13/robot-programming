import math
import os
import shutil
import subprocess
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from visual_servo import servo_core as sc

XACRO = os.path.join(os.path.dirname(__file__), '..', '..', 'twolink_gazebo', 'urdf', 'twolinkbot.urdf.xacro')


def urdf_transform(joint, q=0.0):
    origin = joint.find('origin')
    if origin is None:
        origin = ET.Element('origin')
    xyz = [float(v) for v in (origin.get('xyz') or '0 0 0').split()]
    rpy = [float(v) for v in (origin.get('rpy') or '0 0 0').split()]
    t = sc.transform(xyz, rpy)
    if joint.get('type') in ('continuous', 'revolute'):
        t = t @ sc.transform(rpy=(0.0, 0.0, q))
    return t


@pytest.mark.skipif(shutil.which('xacro') is None, reason='xacro not available')
def test_constants_match_urdf():
    out = subprocess.run(['xacro', XACRO], capture_output=True, text=True, check=True).stdout
    joints = {j.get('name'): j for j in ET.fromstring(out).findall('joint')}
    chains = {'color': ['camera_color_joint', 'camera_color_optical_joint'], 'ir': ['camera_infra1_optical_joint']}
    for camera, chain in chains.items():
        for q in ([0.0, math.pi / 2], [0.7, -1.2], [-1.3, 2.1]):
            expected = (urdf_transform(joints['base_joint']) @ urdf_transform(joints['joint1'], q[0])
                        @ urdf_transform(joints['joint2'], q[1]) @ urdf_transform(joints['camera_joint']))
            for name in chain:
                expected = expected @ urdf_transform(joints[name])
            assert np.allclose(sc.camera_transform(q, sc.mount_transform(camera=camera)), expected, atol=1e-9)


def test_optical_axis_along_link2_at_start_pose():
    t = sc.camera_transform([0.0, math.pi / 2], sc.mount_transform())
    assert np.allclose(t[:3, 2], [0.0, 1.0, 0.0], atol=0.01)
    assert np.allclose(t[:3, 0], [1.0, 0.0, 0.0], atol=0.01)


def test_virtual_fk_matches_full_fk():
    mount = sc.mount_transform()
    l2, alpha = sc.virtual_link(mount, sc.D_GOAL)
    for q in ([0.0, math.pi / 2], [0.4, -0.8], [-1.0, 2.0]):
        tip = sc.camera_transform(q, mount) @ np.array([0.0, 0.0, sc.D_GOAL, 1.0])
        assert np.allclose(sc.virtual_fk(q, l2, alpha), tip[:2], atol=2e-3)


def test_ik_round_trip():
    servo = sc.VisualServo()
    rng = np.random.default_rng(0)
    checked = 0
    for _ in range(500):
        q = rng.uniform(sc.Q_MIN, sc.Q_MAX)
        branch = 1.0 if math.sin(q[1] + servo.alpha) >= 0 else -1.0
        m = sc.virtual_fk(q, servo.l2, servo.alpha)
        r_lo, r_hi = sc.reach_ring(servo.l2, servo.alpha, branch)
        if not r_lo <= math.hypot(m[0], m[1]) <= r_hi:
            continue
        q_ik = sc.ik_branch(m, servo.l2, servo.alpha, branch)
        assert np.allclose(sc.virtual_fk(q_ik, servo.l2, servo.alpha), m, atol=1e-6)
        checked += 1
    assert checked > 300


def test_jacobian_matches_finite_difference():
    servo = sc.VisualServo()
    q = np.array([0.3, 1.1])
    eps = 1e-6
    numeric = np.column_stack([
        (sc.virtual_fk(q + eps * np.eye(2)[i], servo.l2, servo.alpha)
         - sc.virtual_fk(q - eps * np.eye(2)[i], servo.l2, servo.alpha)) / (2 * eps) for i in range(2)])
    assert np.allclose(sc.jacobian(q, servo.l2, servo.alpha), numeric, atol=1e-6)


def test_converges_on_static_marker():
    servo = sc.VisualServo()
    q = np.array([0.0, math.pi / 2])
    target_q = np.array([0.3, 1.2])
    marker = sc.camera_transform(target_q, servo.mount) @ np.array([0.0, 0.0, sc.D_GOAL, 1.0])
    servo.reset(q)
    for _ in range(100):
        p_cam = (np.linalg.inv(sc.camera_transform(q, servo.mount)) @ marker)[:3]
        _, info = servo.step(p_cam, q)
        q = info['q_ref']
    p_cam = (np.linalg.inv(sc.camera_transform(q, servo.mount)) @ marker)[:3]
    e_theta, e_d, _ = sc.marker_errors(p_cam, d_goal=servo.d_goal)
    assert abs(e_theta) < math.radians(1.0)
    assert abs(e_d) < 0.005


def test_motion_is_velocity_and_acceleration_limited():
    servo = sc.VisualServo()
    q = np.array([0.0, math.pi / 2])
    servo.reset(q)
    far = sc.camera_transform([1.2, 0.5], servo.mount) @ np.array([0.0, 0.0, sc.D_GOAL, 1.0])
    dt = 1 / 30
    prev_ref, prev_v = q.copy(), np.zeros(2)
    for _ in range(60):
        p_cam = (np.linalg.inv(sc.camera_transform(q, servo.mount)) @ far)[:3]
        out, info = servo.step(p_cam, q, dt=dt)
        v = (info['q_ref'] - prev_ref) / dt
        assert np.all(np.abs(v) <= sc.V_MAX + 1e-6)
        assert np.all(np.abs(v - prev_v) / dt <= sc.A_MAX * 1.01 + 1e-6)
        assert np.all(np.abs(out - info['q_ref']) <= sc.LEAD_MAX + 1e-9)
        prev_ref, prev_v, q = info['q_ref'], v, info['q_ref']


def test_holds_before_first_marker_and_keeps_going_after_loss():
    servo = sc.VisualServo()
    q = np.array([0.0, math.pi / 2])
    servo.reset(q)
    out, info = servo.step(None, q)
    assert info['held'] and np.allclose(out, q)
    target_q = np.array([0.5, 1.2])
    marker = sc.camera_transform(target_q, servo.mount) @ np.array([0.0, 0.0, sc.D_GOAL, 1.0])
    p_cam = (np.linalg.inv(sc.camera_transform(q, servo.mount)) @ marker)[:3]
    servo.step(p_cam, q, dt=1 / 30)
    for _ in range(90):
        out, info = servo.step(None, q, dt=1 / 30)
    assert info['lost'] and not info['held']
    assert np.allclose(info['q_ref'], target_q, atol=0.02)


def test_unreachable_marker_stays_within_limits():
    servo = sc.VisualServo()
    q = np.array([0.0, math.pi / 2])
    servo.reset(q)
    for p_cam in ((0.0, 0.0, 0.05), (0.0, 0.0, 2.0), (0.5, 0.0, 0.1)):
        for _ in range(50):
            q_cmd, info = servo.step(p_cam, q)
            assert np.all(q_cmd >= sc.Q_MIN) and np.all(q_cmd <= sc.Q_MAX)


def test_marker_errors_signs():
    e_theta, e_d, e_psi = sc.marker_errors((0.05, 0.0, 0.20), (1.0, 0.0, 0.0, 0.0))
    assert e_theta > 0 and abs(e_d) < 1e-12 and abs(e_psi) < 1e-9


def run_static(servo, q, marker, steps=150):
    servo.reset(q)
    modes = []
    for _ in range(steps):
        p_cam = (np.linalg.inv(sc.camera_transform(q, servo.mount)) @ marker)[:3]
        _, info = servo.step(p_cam, q)
        q = info['q_ref']
        modes.append(info['mode'])
    p_cam = (np.linalg.inv(sc.camera_transform(q, servo.mount)) @ marker)[:3]
    return q, sc.marker_errors(p_cam, d_goal=servo.d_goal), modes


def marker_ahead(q, dist, lateral=0.0, mount=None):
    mount = sc.mount_transform() if mount is None else mount
    return sc.camera_transform(q, mount) @ np.array([lateral, 0.0, dist, 1.0])


def test_too_close_marker_keeps_centring_and_stays_off_limits():
    servo = sc.VisualServo()
    q0 = np.array([0.0, math.pi / 2])
    for dist in (0.12, 0.08):
        q, (e_theta, e_d, _), modes = run_static(servo, q0, marker_ahead(q0, dist, 0.02))
        assert abs(e_theta) < math.radians(1.5)
        assert np.all(np.abs(q) < np.array([1.55, 2.45]))


def test_far_marker_keeps_centring():
    servo = sc.VisualServo()
    q0 = np.array([0.0, math.pi / 2])
    q, (e_theta, e_d, _), modes = run_static(servo, q0, marker_ahead(q0, 0.70, 0.10))
    assert abs(e_theta) < math.radians(1.5)
    assert 'distance_limited' in modes


def test_tracker_follows_a_moving_marker_and_predicts_ahead():
    tr = sc.MarkerTracker()
    v = np.array([0.1, 0.0])
    for k in range(60):
        t = k / 30
        tr.update(np.array([0.3, 0.1]) + v * t, t)
    assert np.allclose(tr.v, v, atol=0.01)
    assert np.allclose(tr.predict(t, 0.0), np.array([0.3, 0.1]) + v * t, atol=0.003)
    assert tr.predict(t, 0.25)[0] > tr.predict(t, 0.0)[0] + 0.015


def test_joint1_limit_centres_with_joint2():
    servo = sc.VisualServo()
    q0 = np.array([sc.Q_MAX[0] - 0.15, 0.6])
    marker = marker_ahead(np.array([sc.Q_MAX[0] + 0.3, 0.4]), servo.d_goal)
    q, (e_theta, _, _), modes = run_static(servo, q0, marker)
    assert 'joint_limited' in modes
    assert abs(q[0] - sc.Q_MAX[0]) <= 0.01
    assert abs(e_theta) < math.radians(1.5)


def test_elbow_branch_never_flips():
    servo = sc.VisualServo()
    q = np.array([0.0, math.pi / 2])
    servo.reset(q)
    rng = np.random.default_rng(1)
    for _ in range(400):
        p_cam = (rng.uniform(-0.12, 0.12), rng.uniform(-0.02, 0.02), rng.uniform(0.06, 0.8))
        out, info = servo.step(p_cam, q)
        q = info['q_ref']
        assert math.sin(q[1] + servo.alpha) > 0 and math.sin(out[1] + servo.alpha) > 0
        assert np.all(q >= sc.Q_MIN) and np.all(q <= sc.Q_MAX)


def test_no_wrap_around_swing_past_the_limit():
    servo = sc.VisualServo()
    q = np.array([2.9, 1.0])
    servo.reset(q)
    marker = marker_ahead(np.array([3.4, 0.9]), servo.d_goal)
    for _ in range(80):
        p_cam = (np.linalg.inv(sc.camera_transform(q, servo.mount)) @ marker)[:3]
        q_new, _ = servo.step(p_cam, q)
        assert np.all(np.abs(q_new - q) <= sc.V_MAX * 0.1 + sc.LEAD_MAX + 1e-9)
        assert q_new[0] > 2.5
        q = q_new


def test_far_marker_with_stretched_arm_is_tracked_not_held():
    servo = sc.VisualServo()
    q = np.array([1.67892355, 0.24237344])
    servo.reset(q)
    marker = np.array([-0.17838204, 0.45846629, 0.18, 1.0])
    p_cam = (np.linalg.inv(sc.camera_transform(q, servo.mount)) @ marker)[:3]
    _, info = servo.step(p_cam, q)
    assert not info['held'] and info['mode'] == 'distance_limited'
    assert 0.2 < info['d_target'] < 0.3


def test_never_holds_a_visible_marker_in_front():
    servo = sc.VisualServo()
    rng = np.random.default_rng(3)
    for _ in range(300):
        q = rng.uniform(sc.Q_MIN * 0.9, sc.Q_MAX * 0.9)
        if math.sin(q[1] + servo.alpha) < 0.1:
            continue
        servo.reset(q)
        p_cam = (rng.uniform(-0.1, 0.1), 0.0, rng.uniform(0.1, 0.6))
        m = sc.camera_transform(q, servo.mount) @ np.array([p_cam[0], 0.0, p_cam[2], 1.0])
        if math.hypot(m[0], m[1]) > servo.ring(sc.D_RANGE[1])[1] or math.hypot(m[0], m[1]) < servo.ring(sc.D_RANGE[0])[0]:
            continue
        _, info = servo.step(p_cam, q)
        assert not info['held'], (q, p_cam)


Q_HOME = np.array([0.0, math.pi / 2])
P_GOAL = np.array([0.0, 0.0, sc.D_GOAL])
DT = 1.0 / 30.0


@pytest.mark.parametrize('bad', [
    (float('nan'), 0.0, 0.2), (0.0, float('nan'), 0.2), (0.0, 0.0, float('nan')),
    (0.0, 0.0, float('inf')), (float('inf'), 0.0, 0.2)])
def test_non_finite_marker_is_ignored(bad):
    servo = sc.VisualServo()
    servo.reset(Q_HOME)
    for _ in range(5):
        servo.step(P_GOAL, Q_HOME, dt=DT)
    servo.step(np.array(bad), Q_HOME, dt=DT)
    for _ in range(90):
        q_out, info = servo.step(P_GOAL, Q_HOME, dt=DT)
    assert np.all(np.isfinite(servo.tracker.p))
    assert np.all(np.isfinite(q_out))
    assert np.max(np.abs(q_out - Q_HOME)) < 0.02


def test_non_finite_joint_state_does_not_enter_the_tracker():
    servo = sc.VisualServo()
    servo.reset(Q_HOME)
    for _ in range(5):
        servo.step(P_GOAL, Q_HOME, dt=DT)
    q_out, _ = servo.step(P_GOAL, np.array([float('nan'), 1.0]), dt=DT)
    assert np.all(np.isfinite(servo.tracker.p)) and np.all(np.isfinite(q_out))


@pytest.mark.parametrize('quat', [(0.0, 0.0, 0.0, 0.0), (float('nan'), 0.0, 0.0, 1.0)])
def test_bad_quaternion_does_not_crash(quat):
    servo = sc.VisualServo()
    servo.reset(Q_HOME)
    q_out, info = servo.step(P_GOAL, Q_HOME, quat_cam=quat, dt=DT)
    assert math.isnan(info['e_psi']) and np.all(np.isfinite(q_out))
    assert sc.quat_to_matrix(0.0, 0.0, 0.0, 0.0) is None


def published_steps(poses, q0=Q_HOME):
    servo = sc.VisualServo()
    servo.reset(q0)
    prev, steps, ref_acc, v_prev = np.array(q0, dtype=float), [], [], np.zeros(2)
    for p in poses:
        q_out, info = servo.step(p, q0, dt=DT)
        steps.append(np.max(np.abs(q_out - prev)))
        ref_acc.append(np.max(np.abs(servo.qd - v_prev)) / DT)
        prev, v_prev = q_out.copy(), servo.qd.copy()
    return servo, max(steps), max(ref_acc)


def test_published_command_is_rate_limited():
    rng = np.random.default_rng(0)
    cases = [[np.array([0.25, 0.0, 0.30])] * 90,
             [np.array([0.1 * (-1) ** i, 0.0, 0.25]) for i in range(120)],
             [P_GOAL] * 10 + [np.array([0.25, 0.0, 0.2])] + [P_GOAL] * 60,
             [np.array([rng.uniform(-0.3, 0.3), 0.0, rng.uniform(0.04, 1.0)]) if rng.random() > 0.1 else None
              for _ in range(600)]]
    for poses in cases:
        servo, step, _ = published_steps(poses)
        assert step <= sc.V_OUT_MAX * DT + 1e-9


def test_reference_acceleration_holds_when_the_target_jumps():
    for poses in ([np.array([0.1 * (-1) ** i, 0.0, 0.25]) for i in range(120)],
                  [np.array([0.3, 0.0, 0.3])] * 15 + [P_GOAL] * 60):
        _, _, acc = published_steps(poses)
        assert acc <= sc.A_MAX * 1.05


def tracker_bias(half_width):
    servo = sc.VisualServo()
    a, b = np.array([-half_width, 0.0, 0.2]), np.array([half_width, 0.0, 0.2])
    mean = 0.5 * (servo.marker_in_base(a, Q_HOME) + servo.marker_in_base(b, Q_HOME))[:2]
    tracker, cam = sc.MarkerTracker(), sc.camera_transform(Q_HOME, servo.mount)[:2, 3]
    ps = []
    for i in range(300):
        m = servo.marker_in_base(a if i % 2 else b, Q_HOME)[:2]
        ref = tracker.p if tracker.p is not None else m
        tracker.update(m, i * DT, ref - cam)
        ps.append(tracker.p.copy())
    return float(np.linalg.norm(np.mean(ps[100:], axis=0) - mean))


def test_lateral_jitter_does_not_bias_the_tracker_range():
    assert tracker_bias(0.005) < 0.001
    assert tracker_bias(0.05) < 0.05


def test_follow_watchdog():
    dog = sc.FollowWatchdog(delay=0.4, limit=0.8, hold=1.0)
    t, tripped = 0.0, False
    for i in range(150):
        t = i * DT
        q_ref = np.array([min(2.5 * t, 2.0), 0.0])
        q_meas = np.array([min(2.5 * max(0.0, t - 0.6), 2.0), 0.0])
        tripped = tripped or dog.update(t, q_ref, q_meas)
    assert not tripped
    dog.reset()
    times = [i * DT for i in range(150) if dog.update(i * DT, [0.2 * i * DT + 1.0, 0.0], [0.0, 0.0])]
    assert times and 0.9 < times[0] < 1.2
    dog.reset()
    assert any(dog.update(i * DT, [0.0, 0.0], [float('nan'), 0.0]) for i in range(60))
    dog.reset()
    times = [i * DT for i in range(150) if dog.update(i * DT, [0.4, 0.0], [0.0, 0.0])]
    assert times and 1.4 < times[0] < 1.8
    dog.reset()
    assert not any(dog.update(i * DT, [0.4 + 0.3 * i * DT, 0.0], [0.3 * i * DT, 0.0]) for i in range(150))
    dog.reset()
    assert not any(dog.update(i * DT, [0.15, 0.1], [0.0, 0.0]) for i in range(150))


def test_state_fault():
    assert sc.state_fault([0.0, 1.5]) is None
    assert sc.state_fault([0.0, 3.04]) is None
    assert sc.state_fault([0.0, 3.2]) is not None
    assert sc.state_fault([4.34, 0.0]) is None
    assert sc.state_fault([4.4, 0.0]) is not None
    assert sc.state_fault([-6.04, 0.0]) is None
    assert sc.state_fault([-6.1, 0.0]) is not None
    assert sc.state_fault([2.2e23, 0.0]) is not None
    assert sc.state_fault([float('nan'), 0.0]) is not None
    assert sc.state_fault([0.0, 1.0], [0.0, 0.4]) is not None
    assert sc.state_fault([0.0, 0.5], [0.0, 0.4]) is None


def test_joint2_limit_must_stay_off_the_folded_crossing():
    with pytest.raises(ValueError):
        sc.VisualServo(q_max=[3.0, math.pi])
    sc.VisualServo(q_max=[3.0, 3.0])


def test_turn_offset_finds_full_turns():
    assert list(sc.turn_offset([1.626, -0.307], [7.9109, -6.5870])) == [1, -1]
    assert list(sc.turn_offset([1.917, -1.284], [1.9205, -1.2858])) == [0, 0]
    assert list(sc.turn_offset([3.10, -3.12], [-3.17, 3.15])) == [-1, 1]
    assert sc.turn_offset([0.0, 0.0], [1.5, 0.0]) is None
    assert list(sc.turn_offset([0.293, 2.172], [-5.990, 1.618])) == [-1, 0]
    assert sc.turn_offset([0.0, 0.0], [float('nan'), 0.0]) is None


def test_wrap_angle_keeps_small_errors():
    assert np.allclose(sc.wrap_angle([0.1, -0.2, 2 * math.pi + 0.3, -2 * math.pi - 0.3]), [0.1, -0.2, 0.3, -0.3])


def test_continuous_angles_follow_past_pi():
    q = np.array([3.05, 1.0])
    for raw in ([3.12, 1.0], [-3.10, 1.0], [-2.90, 1.05]):
        q = sc.continuous_angles(raw, q)
    assert np.allclose(q, [-2.90 + 2 * math.pi, 1.05])
    q = sc.continuous_angles([2.9, 1.0], [-3.1 + 2 * math.pi, 1.0])
    assert abs(q[0] - 2.9) < 1e-9


def test_state_fault_uses_the_given_limits():
    wide_min, wide_max = [-6.0, -3.0], [6.0, 3.0]
    assert sc.state_fault([5.5, 1.0], q_min=wide_min, q_max=wide_max) is None
    assert sc.state_fault([6.2, 1.0], q_min=wide_min, q_max=wide_max) is not None
    assert sc.state_fault([1.0, 3.2], q_min=wide_min, q_max=wide_max) is not None


def test_output_filter_turns_a_step_into_a_ramp():
    servo = sc.VisualServo(output_taps=(2, 3))
    servo.reset([0.0, 1.0])
    outs = [servo.filter_output(np.array([0.0, 1.0])) for _ in range(3)]
    outs += [servo.filter_output(np.array([0.3, 1.0])) for _ in range(5)]
    steps = np.diff([o[0] for o in outs])
    assert outs[-1][0] == pytest.approx(0.3)
    assert steps.max() < 0.3 * 0.6 and np.all(steps >= -1e-12)


def test_target_jump_at_a_mode_switch_is_smoothed():
    servo = sc.VisualServo()
    servo.reset([0.0, 1.5])
    servo.t = 1.0
    first = servo.smooth_target(np.array([0.0, 1.5]), 'track', True, 1 / 30)
    servo.t += 1 / 30
    jumped = servo.smooth_target(np.array([0.5, 1.5]), 'joint_limited', True, 1 / 30)
    assert first[0] == 0.0 and 0.0 < jumped[0] < 0.2
    for _ in range(30):
        servo.t += 1 / 30
        out = servo.smooth_target(np.array([0.5, 1.5]), 'track', True, 1 / 30)
    assert out[0] == pytest.approx(0.5, abs=0.02)


def test_tracker_does_not_learn_a_velocity_from_a_reacquisition_jump():
    tracker = sc.MarkerTracker()
    for k in range(10):
        tracker.update([0.3, 0.0], k / 30)
    tracker.update([0.4, 0.0], 10 / 30 + 0.5)
    assert np.linalg.norm(tracker.v) < 1e-6
    assert tracker.p[0] > 0.3


def marker_pose(position, normal_yaw):
    """Marker 4x4 pose in base: front normal (z) horizontal at normal_yaw, y pointing down."""
    c, s = math.cos(normal_yaw), math.sin(normal_yaw)
    t = np.eye(4)
    t[:3, :3] = np.column_stack([[s, -c, 0.0], [0.0, 0.0, -1.0], [c, s, 0.0]])
    t[:3, 3] = position
    return t


def run_servo(servo, q, marker, steps=200):
    from scipy.spatial.transform import Rotation
    servo.reset(q)
    for _ in range(steps):
        rel = np.linalg.inv(sc.camera_transform(q, servo.mount)) @ marker
        _, info = servo.step(rel[:3, 3], q, Rotation.from_matrix(rel[:3, :3]).as_quat(), dt=DT)
        q = info['q_ref']
        assert servo.branch * math.sin(q[1] + servo.alpha) > 0
    rel = np.linalg.inv(sc.camera_transform(q, servo.mount)) @ marker
    return sc.marker_errors(rel[:3, 3], Rotation.from_matrix(rel[:3, :3]).as_quat(), servo.d_goal)


def test_spread_meets_all_three_goals_when_possible():
    servo = sc.VisualServo()
    cam = sc.camera_transform([0.3, 1.2], servo.mount)
    axis = cam[:3, 2]
    marker = marker_pose(cam[:3, 3] + sc.D_GOAL * axis, math.atan2(-axis[1], -axis[0]))
    e_theta, e_d, e_psi = run_servo(servo, np.array([0.0, math.pi / 2]), marker)
    assert abs(e_theta) < math.radians(1.0)
    assert abs(e_d) < 0.005
    assert abs(e_psi) < math.radians(1.0)


def worst(e):
    return max(abs(e[0]) / sc.TOL_CENTRE, abs(e[1]) / sc.TOL_DIST, abs(e[2]) / sc.TOL_PARALLEL)


@pytest.mark.parametrize('turn', [-0.2, 0.1, 0.3])
def test_spread_beats_centre_first_on_a_turned_marker(turn):
    cam = sc.camera_transform([0.3, 1.2], sc.mount_transform())
    axis = cam[:3, 2]
    marker = marker_pose(cam[:3, 3] + sc.D_GOAL * axis, math.atan2(-axis[1], -axis[0]) + turn)
    plain = run_servo(sc.VisualServo(spread=False), np.array([0.0, math.pi / 2]), marker)
    mixed = run_servo(sc.VisualServo(), np.array([0.0, math.pi / 2]), marker)
    assert abs(plain[0]) < math.radians(1.0) and abs(plain[1]) < 0.005
    # inside every tolerance is good enough: PARALLEL_DEADBAND stops chasing small turns (normal noise)
    assert worst(mixed) < 1.0 or worst(mixed) < 0.8 * worst(plain)
    assert abs(mixed[0]) < sc.CENTRE_MAX


def moving_marker_run(ticks, age, steps=150, v=np.array([0.0, 0.05])):
    """Marker moving at v [m/s] in front of a fixed arm; images arrive `age` s after capture."""
    servo = sc.VisualServo()
    q = np.array([0.0, math.pi / 2])
    servo.reset(q)
    servo.advance = lambda q_target, dt: None          # keep the arm still: isolate the estimator
    start = marker_ahead(q, sc.D_GOAL)
    cam = sc.camera_transform(q, servo.mount)
    t = 0.0
    for i in range(steps):
        dt = ticks[i % len(ticks)]
        t += dt
        p_base = np.append(start[:2] + v * (t - age), start[2])
        p_cam = (np.linalg.inv(cam) @ np.append(p_base, 1.0))[:3]
        servo.step(p_cam, q, dt=dt, age=age)
    return servo.tracker.v


def test_slow_or_irregular_ticks_do_not_bias_marker_velocity():
    for ticks in ([0.050], [0.020, 0.047]):           # 20 Hz timer would read 75 mm/s with a fixed dt
        assert np.allclose(moving_marker_run(ticks, age=0.0), [0.0, 0.05], atol=0.002)


def test_delayed_images_are_placed_at_capture_time():
    servo = sc.VisualServo()
    q = np.array([0.0, math.pi / 2])
    servo.reset(q)
    servo.step(np.array([0.0, 0.0, sc.D_GOAL]), q, dt=0.033, age=0.05)
    assert servo.tracker.t == pytest.approx(servo.t - 0.05)
    assert np.allclose(moving_marker_run([0.033], age=0.05), [0.0, 0.05], atol=0.005)


def test_long_tick_gap_is_not_one_big_command_step():
    servo = sc.VisualServo()
    q = np.array([0.0, math.pi / 2])
    servo.reset(q)
    marker = np.array([0.15, 0.0, sc.D_GOAL])
    for _ in range(5):
        prev = servo.q_out.copy()
        q_out, _ = servo.step(marker, q, dt=0.5)
        assert np.all(np.abs(q_out - prev) <= sc.V_OUT_MAX * 2 * servo.period + 1e-9)


def settled_tracker(view=np.array([0.0, 1.0])):
    tr = sc.MarkerTracker()
    for k in range(60):
        tr.update(np.zeros(2), k / 30, view)
    return tr


def test_single_wild_frame_does_not_move_the_target():
    tr = settled_tracker()
    tr.update(np.array([0.03, 0.0]) * 1.5, 60 / 30, np.array([0.0, 1.0]))
    tr.update(np.zeros(2), 61 / 30, np.array([0.0, 1.0]))
    assert np.linalg.norm(tr.predict(61 / 30, 0.4)) < 0.001
    assert tr.rejected == 1


def test_a_real_jump_is_accepted_after_it_repeats():
    tr = settled_tracker()
    for k in range(60, 75):
        tr.update(np.array([0.06, 0.0]), k / 30, np.array([0.0, 1.0]))
    assert tr.rejected == 1                          # only the first frame was held back
    assert np.linalg.norm(tr.predict(75 / 30, 0.0) - [0.06, 0.0]) < 0.005


def test_fast_marker_is_not_rejected():
    tr = sc.MarkerTracker()
    for k in range(90):
        tr.update(np.array([0.5 * k / 30, 0.0]), k / 30)      # 0.5 m/s straight away
    assert tr.rejected <= 1
    assert np.allclose(tr.v, [0.5, 0.0], atol=0.03)


def test_unrelated_normal_flips_never_confirm():
    f = sc.AngleFilter()
    f.update(0.0, 0.0)
    for k, a in enumerate([2.0, -2.5, 1.2, 3.0, -1.0, 2.2, -2.0]):
        f.update(a, (k + 1) / 30)
    assert abs(f.a) < 1e-9
    for k in range(sc.NORMAL_CONFIRM):                         # a real turn repeats
        f.update(1.0 + 0.01 * k, (10 + k) / 30)
    assert f.a == pytest.approx(1.0 + 0.01 * (sc.NORMAL_CONFIRM - 1))


@pytest.mark.parametrize('far', [True, False])
def test_turned_marker_crossing_the_reach_limit_does_not_jump(far):
    servo = sc.VisualServo()
    servo.reset(np.array([0.0, math.pi / 2]))
    prev, worst = None, 0.0
    for k in range(400):
        s = math.sin(math.pi * k / 400)
        m = np.array([0.05, 0.30 + 0.25 * s if far else 0.25 - 0.13 * s])
        servo.normal.reset()
        servo.normal.update(math.atan2(-m[1], -m[0]) + math.radians(20), servo.t)
        q, _, _, _ = servo.joint_target(m)
        if prev is not None:
            worst = max(worst, float(np.abs(q - prev).max()))
        prev = servo.q_cmd = q.copy()
    assert worst < math.radians(8)          # was ~27 deg when spreading stopped at the limit


def test_far_turned_marker_does_not_hop_between_compromises():
    servo = sc.VisualServo(spread_hysteresis=sc.SPREAD_HYST)
    servo.reset(np.array([0.0, math.pi / 2]))
    prev, worst = None, 0.0
    for k in range(400):
        m = np.array([0.05, 0.30 + 0.25 * math.sin(math.pi * k / 400)])
        servo.normal.reset()
        servo.normal.update(math.radians(200), servo.t)      # ~70 deg off the line of sight: two near-equal minima
        q, _, _, _ = servo.joint_target(m)
        if prev is not None:
            worst = max(worst, float(np.abs(q - prev).max()))
        prev = servo.q_cmd = q.copy()
    assert worst < math.radians(5)          # was 28 deg without hysteresis


def test_marker_normal_noise_does_not_move_a_facing_target():
    q = np.array([0.3, 1.2])
    servo = sc.VisualServo()
    servo.reset(q)
    m = marker_ahead(q, sc.D_GOAL)[:2]
    facing = q[0] + q[1] + math.atan2(servo.mount[1, 2], servo.mount[0, 2]) + math.pi
    targets = []
    for noise in np.radians([-2.0, -1.0, 0.0, 1.0, 2.0]):
        servo.q_spread = None
        servo.normal.reset()
        servo.normal.update(facing + noise, servo.t)
        targets.append(servo.joint_target(m)[0])
    assert np.ptp(np.array(targets), axis=0).max() < 0.01     # was ~0.1 rad without the deadband
