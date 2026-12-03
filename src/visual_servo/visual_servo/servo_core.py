import math

import numpy as np

L1 = 0.143
JOINT1_Z = 0.128
JOINT2_Z = 0.052
D_GOAL = 0.20
Q_MIN = np.array([-6.0, -3.0])
Q_MAX = np.array([4.3, 3.0])
V_MAX = 2.5
A_MAX = 15.0
OMEGA = 14.0
LAG_TAU = 0.20
LEAD_MAX = 0.3
V_OUT_MAX = 3.5
FOLLOW_DELAY = 0.4
FOLLOW_LIMIT = 0.8
FOLLOW_TIME = 1.0
STALL_LIMIT = 0.25
STALL_MOTION = 0.02
STALL_TIME = 1.5
STATE_JUMP_MAX = 0.5
START_MARGIN = 0.05
BRANCH_LIMIT_MARGIN = 0.02
LEAD_TIME = 0.35
SMOOTH_TAU = 0.15
SMOOTH_WINDOW = 0.4
REACQUIRE_GAP = 0.15
OUTPUT_TAPS = (2, 3)
COAST_TIME = 1.0
COAST_TAU = 0.4
TRACK_TAU = 0.12
RANGE_TAU = 0.3
TARGET_V_MAX = 0.6
DEADBAND = 0.003
BRANCH_MARGIN = 0.05
D_RANGE = (0.12, 0.80)
TOL_CENTRE = math.radians(5.0)
TOL_DIST = 0.02
TOL_PARALLEL = math.radians(5.0)
PARALLEL_DEADBAND = math.radians(2.5)  # marker-normal noise (~0.6 deg std, ~4 deg p2p measured) must not move the arm
CENTRE_MAX = math.radians(30.0)
SPREAD_WINDOW = 0.4
SPREAD_STEP = 0.01
SPREAD_HYST = 2.0  # suggested hysteresis (off by default): cost units (1 = one tolerance squared) a new basin must win by before we switch
SPREAD_TRACK = 0.05  # rad: window that follows the current basin from tick to tick
NORMAL_TAU = 0.15
NORMAL_GATE = 0.6
NORMAL_CONFIRM = 5
NORMAL_AGREE = 0.2       # rad: big-jump candidates must agree with each other to count
OUTLIER_GATE = 0.03      # m: a marker this far from its prediction is held back as a candidate
OUTLIER_CONFIRM = 2      # agreeing candidates in a row that make it a real move

CAM_BACK_X = 0.0895
CAM_CENTER_Y = 0.0
CAM_YAW = 0.00925
CAM_BOTTOM_Z = 0.016
CAM_WIDTH = 0.090
CAM_HEIGHT = 0.025
CAM_DEPTH = 0.02505
CAM_ORIGIN_BEHIND_FRONT = 0.0043
CAM_ORIGIN_FROM_CENTER_Y = 0.0175
COLOR_XYZ = (-0.00022, 0.01483, 0.00014)
COLOR_RPY = (0.0084, -0.0010, 0.0045)
CAMERA = 'ir'
IMAGE_DELAY = 0.028


def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def transform(xyz=(0.0, 0.0, 0.0), rpy=(0.0, 0.0, 0.0)):
    t = np.eye(4)
    t[:3, :3] = rot_z(rpy[2]) @ rot_y(rpy[1]) @ rot_x(rpy[0])
    t[:3, 3] = xyz
    return t


def quat_to_matrix(x, y, z, w):
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if not (math.isfinite(n) and n > 1e-9):
        return None
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def mount_transform(cam_center_y=CAM_CENTER_Y, cam_bottom_z=CAM_BOTTOM_Z, cam_back_x=CAM_BACK_X,
                    cam_yaw=CAM_YAW, cam_pitch=0.0, cam_roll=0.0, camera=CAMERA):
    if camera not in ('ir', 'color'):
        raise ValueError(f"camera must be 'ir' or 'color', not {camera!r}")
    camera_link = transform((
        cam_back_x + CAM_DEPTH - CAM_ORIGIN_BEHIND_FRONT,
        cam_center_y + CAM_ORIGIN_FROM_CENTER_Y,
        cam_bottom_z + CAM_HEIGHT / 2), (cam_roll, cam_pitch, cam_yaw))
    sensor = transform(COLOR_XYZ, COLOR_RPY) if camera == 'color' else np.eye(4)
    optical = transform(rpy=(-math.pi / 2, 0.0, -math.pi / 2))
    return camera_link @ sensor @ optical


def link2_transform(q):
    return (transform((0.0, 0.0, JOINT1_Z), (0.0, 0.0, q[0]))
            @ transform((L1, 0.0, JOINT2_Z), (0.0, 0.0, q[1])))


def camera_transform(q, mount):
    return link2_transform(q) @ mount


def virtual_link(mount, d_goal):
    tip = mount[:3, 3] + d_goal * mount[:3, 2]
    return math.hypot(tip[0], tip[1]), math.atan2(tip[1], tip[0])


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def virtual_fk(q, l2, alpha):
    a1, a12 = q[0], q[0] + q[1] + alpha
    return np.array([L1 * math.cos(a1) + l2 * math.cos(a12), L1 * math.sin(a1) + l2 * math.sin(a12)])


def jacobian(q, l2, alpha):
    a1, a12 = q[0], q[0] + q[1] + alpha
    return np.array([
        [-L1 * math.sin(a1) - l2 * math.sin(a12), -l2 * math.sin(a12)],
        [L1 * math.cos(a1) + l2 * math.cos(a12), l2 * math.cos(a12)]])


def reach_ring(l2, alpha, branch, q_min=Q_MIN, q_max=Q_MAX):
    if branch > 0:
        lo, hi = BRANCH_MARGIN, min(q_max[1] + alpha, math.pi)
    else:
        lo, hi = max(q_min[1] + alpha, -math.pi), -BRANCH_MARGIN
    radius = [math.sqrt(L1 * L1 + l2 * l2 + 2 * L1 * l2 * math.cos(a)) for a in (lo, hi)]
    return min(radius), max(radius)


def ik_branch(target_xy, l2, alpha, branch):
    mx, my = float(target_xy[0]), float(target_xy[1])
    r = math.hypot(mx, my)
    c2 = min(1.0, max(-1.0, (r * r - L1 * L1 - l2 * l2) / (2 * L1 * l2)))
    q2p = branch * math.acos(c2)
    q1 = math.atan2(my, mx) - math.atan2(l2 * math.sin(q2p), L1 + l2 * math.cos(q2p))
    return np.array([wrap(q1), wrap(q2p - alpha)])


def inverse_kinematics(target_xy, l2, alpha, q_ref, q_min=Q_MIN, q_max=Q_MAX):
    branch = 1.0 if math.sin(q_ref[1] + alpha) >= 0 else -1.0
    r_lo, r_hi = reach_ring(l2, alpha, branch, q_min, q_max)
    r = math.hypot(target_xy[0], target_xy[1])
    reachable = r_lo <= r <= r_hi
    q = ik_branch(target_xy, l2, alpha, branch)
    inside = bool(np.all(q >= q_min) and np.all(q <= q_max))
    return np.clip(q, q_min, q_max), reachable, inside


def center_with_q2(target_xy, q1, mount):
    v = np.asarray(target_xy, dtype=float) - L1 * np.array([math.cos(q1), math.sin(q1)])
    o = mount[:2, 3]
    z = mount[:2, 2] / np.linalg.norm(mount[:2, 2])
    b = float(o @ z)
    disc = b * b - float(o @ o) + float(v @ v)
    if disc < 0:
        return None
    dist = -b + math.sqrt(disc)
    if dist <= 0:
        return None
    tip = o + dist * z
    return wrap(math.atan2(v[1], v[0]) - math.atan2(tip[1], tip[0]) - q1)


def marker_errors(p_cam, quat_cam=None, d_goal=D_GOAL):
    x, y, z = p_cam
    e_theta = math.atan2(x, z)
    e_d = z - d_goal
    e_psi = float('nan')
    if quat_cam is not None:
        r = quat_to_matrix(*quat_cam)
        if r is not None:
            e_psi = math.atan2(r[0, 2], -r[2, 2])
    return e_theta, e_d, e_psi


def normal_yaw_in_base(quat_cam, q, mount, min_horizontal=0.3):
    """Base-frame yaw of the marker front normal, or None if the normal is nearly vertical."""
    r = quat_to_matrix(*quat_cam)
    if r is None:
        return None
    n = camera_transform(q, mount)[:3, :3] @ r[:, 2]
    if math.hypot(n[0], n[1]) < min_horizontal:
        return None
    return math.atan2(n[1], n[0])


class AngleFilter:
    """Low-pass for an angle; a jump larger than gate is accepted only after confirm samples in a row
    (planar marker poses sometimes flip to the mirrored solution for a frame or two)."""

    def __init__(self, tau=NORMAL_TAU, gate=NORMAL_GATE, confirm=NORMAL_CONFIRM):
        self.tau, self.gate, self.confirm = tau, gate, confirm
        self.reset()

    def reset(self):
        self.a = None
        self.t = None
        self.pending = 0
        self.cand = None

    def update(self, angle, t):
        if self.a is None:
            self.a, self.t, self.pending = angle, t, 0
            return
        d = wrap(angle - self.a)
        if abs(d) > self.gate:
            agree = self.cand is not None and abs(wrap(angle - self.cand)) <= NORMAL_AGREE
            self.pending = self.pending + 1 if agree else 1
            self.cand = angle
            if self.pending >= self.confirm:
                self.a, self.t, self.pending = angle, t, 0
            return
        self.pending = 0
        k = 1.0 - math.exp(-max(t - self.t, 0.0) / self.tau) if self.tau > 0 else 1.0
        self.a = wrap(self.a + k * d)
        self.t = t


class MarkerTracker:
    def __init__(self, tau=TRACK_TAU, range_tau=RANGE_TAU, v_max=TARGET_V_MAX, coast_tau=COAST_TAU, reset_gap=1.5):
        self.tau = tau
        self.range_tau = range_tau
        self.v_max = v_max
        self.coast_tau = coast_tau
        self.reset_gap = reset_gap
        self.soft_reacquire = True
        self.gate = OUTLIER_GATE
        self.reset()

    def reset(self):
        self.p = None
        self.v = np.zeros(2)
        self.t = None
        self.cand = None
        self.cand_t = None
        self.pending = 0
        self.rejected = 0

    def update(self, m_xy, t, view_dir=None):
        m_xy = np.asarray(m_xy, dtype=float)
        if not (np.all(np.isfinite(m_xy)) and math.isfinite(t)):
            return
        if self.p is None or t - self.t > self.reset_gap:
            self.p, self.v, self.t = m_xy.copy(), np.zeros(2), t
            return
        dt = t - self.t
        if dt <= 0:
            return
        reacquired = self.soft_reacquire and dt > REACQUIRE_GAP
        if not reacquired and self.gate > 0 and np.linalg.norm(m_xy - self.predict(t, 0.0)) > self.gate:
            # One wild frame must not drag the target (and, through the velocity, the lead) with it;
            # a marker that really moved shows up at the same new place again.
            # (the candidate survives accepted frames, so a reading that alternates between two places
            # is not locked to whichever came first)
            agree = (self.cand is not None and t - self.cand_t <= REACQUIRE_GAP
                     and np.linalg.norm(m_xy - self.cand) <= self.gate)
            self.pending = self.pending + 1 if agree else 1
            self.cand, self.cand_t = m_xy.copy(), t
            if self.pending < OUTLIER_CONFIRM:
                self.rejected += 1
                return
        if dt > 0.15:
            self.p, self.v = self.predict(t, 0.0), self.v * math.exp(-dt / self.coast_tau)
        else:
            self.p = self.p + self.v * dt
        r = m_xy - self.p
        parts = [(r, self.tau)]
        if view_dir is not None and np.all(np.isfinite(view_dir)) and np.linalg.norm(view_dir) > 1e-6:
            u = np.asarray(view_dir, dtype=float)
            u = u / np.linalg.norm(u)
            along = float(r @ u) * u
            parts = [(r - along, self.tau), (along, self.range_tau)]
        for part, tau in parts:
            theta = math.exp(-dt / tau)
            self.p = self.p + (1 - theta * theta) * part
            if not reacquired:
                self.v = self.v + (1 - theta) ** 2 / dt * part
        speed = float(np.linalg.norm(self.v))
        if speed > self.v_max:
            self.v *= self.v_max / speed
        self.t = t

    def age(self, t):
        return float('inf') if self.t is None else t - self.t

    def predict(self, t, lead):
        dt = max(0.0, t - self.t + lead)
        return self.p + self.v * self.coast_tau * (1 - math.exp(-dt / self.coast_tau))


class FollowWatchdog:
    def __init__(self, delay=FOLLOW_DELAY, limit=FOLLOW_LIMIT, hold=FOLLOW_TIME,
                 stall_limit=STALL_LIMIT, stall_motion=STALL_MOTION, stall_time=STALL_TIME):
        self.delay = delay
        self.limit = limit
        self.hold = hold
        self.stall_limit = stall_limit
        self.stall_motion = stall_motion
        self.stall_time = stall_time
        self.reset()

    def reset(self):
        self.history = []
        self.bad_since = None
        self.stall_since = None
        self.stall_q = None
        self.reason = None

    def update(self, t, q_ref, q_meas):
        q_meas = np.asarray(q_meas, dtype=float)
        self.history.append((t, np.array(q_ref, dtype=float)))
        while len(self.history) > 1 and self.history[1][0] <= t - self.delay:
            self.history.pop(0)
        error = np.abs(q_meas - self.history[0][1])
        if not float(np.max(error)) <= self.limit:
            if self.bad_since is None:
                self.bad_since = t
            if t - self.bad_since >= self.hold:
                self.reason = f'error > {self.limit} rad for {self.hold} s'
                return True
        else:
            self.bad_since = None
        if float(np.max(error)) > self.stall_limit:
            if self.stall_since is None:
                self.stall_since, self.stall_q = t, q_meas.copy()
            elif np.any((error > self.stall_limit) & (np.abs(q_meas - self.stall_q) > self.stall_motion)):
                self.stall_since, self.stall_q = t, q_meas.copy()
            elif t - self.stall_since >= self.stall_time:
                self.reason = (f'error > {self.stall_limit} rad and no motion for {self.stall_time} s')
                return True
        else:
            self.stall_since = None
        return False


def wrap_angle(a):
    return (np.asarray(a, dtype=float) + math.pi) % (2 * math.pi) - math.pi


def continuous_angles(q_raw, q_prev):
    return np.asarray(q_prev, dtype=float) + wrap_angle(np.asarray(q_raw, dtype=float) - np.asarray(q_prev, dtype=float))


def turn_offset(q_meas, q_applied, tolerance=1.2):
    diff = np.asarray(q_applied, dtype=float) - np.asarray(q_meas, dtype=float)
    if not np.all(np.isfinite(diff)):
        return None
    turns = np.round(diff / (2 * math.pi))
    if np.max(np.abs(diff - 2 * math.pi * turns)) > tolerance:
        return None
    return turns.astype(int)


def state_fault(q, q_prev=None, q_min=Q_MIN, q_max=Q_MAX, margin=START_MARGIN, jump=STATE_JUMP_MAX):
    q = np.asarray(q, dtype=float)
    if not np.all(np.isfinite(q)):
        return 'not finite'
    if np.any(q < np.asarray(q_min) - margin) or np.any(q > np.asarray(q_max) + margin):
        return 'outside the joint limits'
    if q_prev is not None and np.max(np.abs(q - np.asarray(q_prev, dtype=float))) > jump:
        return f'jumped by more than {jump} rad between two samples'
    return None


class VisualServo:
    CONTROL_RATE = 30.0

    def __init__(self, d_goal=D_GOAL, v_max=V_MAX, a_max=A_MAX, omega=OMEGA, lag_tau=LAG_TAU,
                 lead_time=LEAD_TIME, coast_time=COAST_TIME, deadband=DEADBAND,
                 q_min=Q_MIN, q_max=Q_MAX, mount=None, v_out_max=V_OUT_MAX, smooth_tau=SMOOTH_TAU,
                 smooth_window=SMOOTH_WINDOW, output_taps=OUTPUT_TAPS, spread=True, spread_hysteresis=0.0, parallel_deadband=PARALLEL_DEADBAND,
                 tol_centre=TOL_CENTRE,
                 tol_dist=TOL_DIST, tol_parallel=TOL_PARALLEL):
        self.d_goal = d_goal
        self.v_max = v_max
        self.a_max = a_max
        self.omega = omega
        self.lag_tau = lag_tau
        self.lead_time = lead_time
        self.coast_time = coast_time
        self.deadband = deadband
        self.v_out_max = v_out_max
        self.smooth_tau = smooth_tau
        self.smooth_window = smooth_window
        self.output_taps = tuple(int(n) for n in output_taps)
        self.q_min = np.asarray(q_min, dtype=float)
        self.q_max = np.asarray(q_max, dtype=float)
        self.mount = mount_transform() if mount is None else np.asarray(mount, dtype=float)
        self.l2, self.alpha = virtual_link(self.mount, d_goal)
        self.cam_z = float(link2_transform((0.0, 0.0))[2, 3] + self.mount[2, 3])
        if (self.q_max[1] > math.pi - self.alpha - BRANCH_LIMIT_MARGIN
                or self.q_min[1] < -math.pi - self.alpha + BRANCH_LIMIT_MARGIN):
            raise ValueError('joint 2 limits reach the folded elbow crossing; keep them inside '
                             f'[{-math.pi - self.alpha + BRANCH_LIMIT_MARGIN:.3f}, '
                             f'{math.pi - self.alpha - BRANCH_LIMIT_MARGIN:.3f}] rad')
        self.spread = spread
        self.parallel_deadband = parallel_deadband
        self.spread_hysteresis = spread_hysteresis  # <= 0 disables; SPREAD_HYST is a tested value
        self.tol_centre, self.tol_dist, self.tol_parallel = tol_centre, tol_dist, tol_parallel
        self.q_spread = None
        self.tracker = MarkerTracker()
        self.normal = AngleFilter()
        self.q_cmd = None
        self.q_out = None
        self.qd = np.zeros(2)
        self.branch = 1.0
        self.t = 0.0
        self.period = 1.0 / self.CONTROL_RATE  # nominal tick; the node sets it from its rate
        self.reset_smoothing()

    def reset_smoothing(self):
        self.q_s = None
        self.smooth_until = -1.0
        self.last_mode = None
        self.last_seen = None
        self.taps = [[] for _ in self.output_taps]

    def output_delay(self, dt):
        return sum((n - 1) / 2 * dt for n in self.output_taps)

    def smooth_target(self, q_target, mode, seen, dt):
        if seen and self.last_seen is not None and self.t - self.last_seen > REACQUIRE_GAP:
            self.smooth_until = self.t + self.smooth_window
        if seen:
            self.last_seen = self.t
        if q_target is None:
            self.last_mode = mode
            return None
        if self.last_mode is not None and mode != self.last_mode:
            self.smooth_until = self.t + self.smooth_window
        self.last_mode = mode
        if self.q_s is None or self.smooth_tau <= 0:
            self.q_s = np.array(q_target, dtype=float)
        elif self.t < self.smooth_until or mode != 'track':
            self.q_s = self.q_s + (1 - math.exp(-dt / self.smooth_tau)) * (np.asarray(q_target) - self.q_s)
        else:
            self.q_s = np.array(q_target, dtype=float)
        return self.q_s.copy()

    def filter_output(self, q):
        for n, buf in zip(self.output_taps, self.taps):
            buf.append(np.array(q, dtype=float))
            del buf[:-n]
            q = np.mean(buf, axis=0)
        return q

    def reset(self, q):
        self.q_cmd = np.clip(np.asarray(q, dtype=float), self.q_min, self.q_max)
        self.q_out = self.q_cmd.copy()
        self.qd = np.zeros(2)
        self.branch = 1.0 if math.sin(self.q_cmd[1] + self.alpha) >= 0 else -1.0
        self.tracker.reset()
        self.normal.reset()
        self.q_spread = None
        self.t = 0.0
        self.reset_smoothing()

    def marker_in_base(self, p_cam, q):
        p = camera_transform(q, self.mount) @ np.array([p_cam[0], p_cam[1], p_cam[2], 1.0])
        return p[:3]

    def ring(self, d):
        l2, alpha = virtual_link(self.mount, d)
        return reach_ring(l2, alpha, self.branch, self.q_min, self.q_max)

    def feasible_distance(self, r, d):
        r_lo, r_hi = self.ring(d)
        if r_lo <= r <= r_hi:
            return d, True
        if r < r_lo:
            lo, hi = D_RANGE[0], d
            if r < self.ring(lo)[0]:
                return None, False
            for _ in range(30):
                mid = 0.5 * (lo + hi)
                if r >= self.ring(mid)[0]:
                    lo = mid
                else:
                    hi = mid
            return lo, False
        lo, hi = d, D_RANGE[1]
        if r > self.ring(hi)[1]:
            return None, False
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            if r <= self.ring(mid)[1]:
                hi = mid
            else:
                lo = mid
        return hi, False

    def plane_errors(self, q1, q2, m_xy, normal_yaw, d_ref=None):
        """Centring angle, distance error and parallel error of the camera for joint arrays q1, q2."""
        o = self.mount[:2, 3]
        z = self.mount[:2, 2]
        h = q1 + q2
        c, s = np.cos(h), np.sin(h)
        cx = L1 * np.cos(q1) + c * o[0] - s * o[1]
        cy = L1 * np.sin(q1) + s * o[0] + c * o[1]
        head = h + math.atan2(z[1], z[0])
        dx, dy = m_xy[0] - cx, m_xy[1] - cy
        depth = dx * np.cos(head) + dy * np.sin(head)
        lateral = dy * np.cos(head) - dx * np.sin(head)
        e_par = wrap_angle(head - normal_yaw - math.pi) if normal_yaw is not None else np.zeros_like(h)
        return np.arctan2(lateral, depth), depth - (self.d_goal if d_ref is None else d_ref), e_par, depth

    def spread_target(self, m_xy, normal_yaw, seed, d_ref=None):
        """Spread the unavoidable error over centring, distance and parallelism.

        Two joints cannot meet three goals, so minimise
          (centre/tol_centre)^2 + (dist/tol_dist)^2 + (parallel/tol_parallel)^2 + (|q - q_prev| / 0.5)^2
        in a +/-SPREAD_WINDOW box around seed (the exact centre + distance IK solution), on the current elbow
        branch, with the marker kept inside +/-CENTRE_MAX of the image. The proximal last term only damps
        jumps between nearly equal minima; it does not move a fixed point.
        Returns (q, (e_centre, e_dist, e_parallel)) or None.
        """
        prev = self.q_spread if self.q_spread is not None else seed

        def evaluate(q1, q2):
            e_c, e_d, e_p, depth = self.plane_errors(q1, q2, m_xy, normal_yaw, d_ref)
            e_p_eff = np.maximum(np.abs(e_p) - self.parallel_deadband, 0.0)
            cost = ((e_c / self.tol_centre) ** 2 + (e_d / self.tol_dist) ** 2 + (e_p_eff / self.tol_parallel) ** 2
                    + ((q1 - prev[0]) ** 2 + (q2 - prev[1]) ** 2) / 0.25)
            bad = ((depth < D_RANGE[0]) | (depth > D_RANGE[1]) | (np.abs(e_c) > CENTRE_MAX)
                   | (q1 < self.q_min[0]) | (q1 > self.q_max[0]) | (q2 < self.q_min[1]) | (q2 > self.q_max[1])
                   | (self.branch * np.sin(q2 + self.alpha) < BRANCH_MARGIN))
            return np.where(bad, np.inf, cost), (e_c, e_d, e_p)

        def search(centre, half, step):
            for h, st in ((half, step), (step, step / 10)):
                grid = np.arange(-h, h + 1e-9, st)
                q1, q2 = np.meshgrid(centre[0] + grid, centre[1] + grid)
                q1, q2 = q1.ravel(), q2.ravel()
                cost, errs = evaluate(q1, q2)
                i = int(np.argmin(cost))
                if not np.isfinite(cost[i]):
                    return None
                centre = np.array([q1[i], q2[i]])
            return centre, float(cost[i]), tuple(float(e[i]) for e in errs)

        best = search(seed, SPREAD_WINDOW, SPREAD_STEP)
        if self.q_spread is not None and self.spread_hysteresis > 0:
            # Hysteresis: when two compromises are nearly as good (marker turned far from the line of
            # sight), stay in the current one instead of hopping between them.
            kept = search(self.q_spread, SPREAD_TRACK, SPREAD_STEP / 2)
            if kept is not None and (best is None or kept[1] <= best[1] + self.spread_hysteresis):
                best = kept
        if best is None:
            self.q_spread = None
            return None
        self.q_spread = best[0]
        return best[0], best[2]

    def joint_target(self, m_xy):
        m = np.array([m_xy[0], m_xy[1], self.cam_z, 1.0])
        d_target = self.d_goal
        d_target, reachable = self.feasible_distance(math.hypot(m[0], m[1]), d_target)
        if d_target is None:
            return None, 'hold', False, float('nan')
        l2, alpha = virtual_link(self.mount, d_target)
        q_ik = ik_branch(m[:2], l2, alpha, self.branch)
        q_ik = self.q_cmd + np.array([wrap(q_ik[0] - self.q_cmd[0]), wrap(q_ik[1] - self.q_cmd[1])])
        mode = 'track' if reachable else 'distance_limited'
        if not self.q_min[0] <= q_ik[0] <= self.q_max[0]:
            q1 = float(np.clip(q_ik[0], self.q_min[0], self.q_max[0]))
            q2 = center_with_q2(m[:2], q1, self.mount)
            if q2 is None:
                return None, 'hold', reachable, d_target
            q_ik = np.array([q1, self.q_cmd[1] + wrap(q2 - self.q_cmd[1])])
            mode = 'joint_limited'
        if self.spread:  # every mode: one cost on both sides of a reach/joint boundary, no jump at the switch
            fresh = self.normal.a is not None and self.t - self.normal.t <= self.coast_time
            # distance error is measured to the reachable distance, which equals d_goal at the boundary
            res = self.spread_target(m[:2], self.normal.a if fresh else None, q_ik, d_target)
            if res is not None:
                return res[0], mode, reachable, d_target + res[1][1]
        return q_ik, mode, reachable, d_target

    def advance(self, q_target, dt):
        n = max(1, int(math.ceil(dt / 0.02)))
        for _ in range(n):
            self.advance_once(q_target, dt / n)

    def advance_once(self, q_target, dt):
        for j in range(2):
            e = (q_target[j] - self.q_cmd[j]) if q_target is not None else 0.0
            if abs(e) < self.deadband and abs(self.qd[j]) < 0.05:
                e = 0.0
            a = self.omega * self.omega * e - 2 * self.omega * self.qd[j]
            a = min(self.a_max, max(-self.a_max, a))
            v = self.qd[j] + a * dt
            v = min(self.v_max, max(-self.v_max, v))
            brake = math.sqrt(2 * self.a_max * abs(e))
            sign = math.copysign(1.0, e)
            if e != 0.0 and v * sign > brake:
                v = sign * max(brake, self.qd[j] * sign - self.a_max * dt)
            q = self.q_cmd[j] + v * dt
            if q <= self.q_min[j] or q >= self.q_max[j]:
                q = min(self.q_max[j], max(self.q_min[j], q))
                v = 0.0
            if j == 1 and self.branch * math.sin(q + self.alpha) < 0.02 and abs(q + self.alpha) < 1.0:
                q = self.branch * 0.02 - self.alpha
                v = 0.0
            self.q_cmd[j], self.qd[j] = q, v

    def step(self, p_cam, q_meas, quat_cam=None, dt=0.1, age=0.0):
        """dt: real time since the previous step. age: how long before this step the image was captured."""
        q_meas = np.asarray(q_meas, dtype=float)
        q_ok = bool(np.all(np.isfinite(q_meas)))
        if self.q_cmd is None:
            if not q_ok:
                raise ValueError('first joint measurement is not finite')
            self.reset(q_meas)
        if p_cam is not None:
            p_cam = np.asarray(p_cam, dtype=float)
            if not (q_ok and p_cam.shape == (3,) and np.all(np.isfinite(p_cam))):
                p_cam = None
        if quat_cam is not None and not np.all(np.isfinite(np.asarray(quat_cam, dtype=float))):
            quat_cam = None
        self.t += dt
        t_obs = self.t - max(float(age), 0.0) if math.isfinite(age) else self.t
        dt = min(dt, 2 * self.period)  # a long scheduling gap must not become one big command step
        info = {'held': True, 'mode': 'hold', 'seen': p_cam is not None, 'lost': True, 'reachable': None,
                'inside_limits': None, 'q_ik': None, 'marker_base': None, 'target': None, 'd_target': float('nan'),
                'e_theta': float('nan'), 'e_d': float('nan'), 'e_psi': float('nan')}
        if p_cam is not None:
            info['e_theta'], info['e_d'], info['e_psi'] = marker_errors(p_cam, quat_cam, self.d_goal)
            if p_cam[2] > 0.03:
                m = self.marker_in_base(p_cam, q_meas)
                info['marker_base'] = m
                cam = camera_transform(q_meas, self.mount)[:2, 3]
                fresh = self.tracker.p is not None and self.tracker.age(t_obs) <= self.tracker.reset_gap
                ref = self.tracker.predict(t_obs, 0.0) if fresh else m[:2]
                self.tracker.update(m[:2], t_obs, ref - cam)
                if quat_cam is not None:
                    yaw = normal_yaw_in_base(quat_cam, q_meas, self.mount)
                    if yaw is not None:
                        self.normal.update(yaw, t_obs)
        q_target = None
        if self.tracker.p is not None:
            age = self.tracker.age(self.t)
            info['lost'] = age > self.coast_time
            lead = self.lead_time + self.output_delay(self.period)
            target = self.tracker.predict(self.t, lead if age <= self.coast_time else 0.0)
            if info['lost']:
                target = self.tracker.predict(self.tracker.t + self.coast_time, 0.0)
            info['target'] = target
            q_target, mode, reachable, d_target = self.joint_target(target)
            if q_target is not None and not np.all(np.isfinite(q_target)):
                q_target, mode = None, 'hold'
            if q_target is not None:
                inside = bool(np.all(q_target >= self.q_min) and np.all(q_target <= self.q_max))
                q_target = np.clip(q_target, self.q_min, self.q_max)
                info.update(held=False, mode=mode, reachable=reachable, inside_limits=inside, q_ik=q_target,
                            d_target=d_target)
            q_target = self.smooth_target(q_target, info['mode'], p_cam is not None, dt)
        self.advance(q_target, dt)
        lead = np.clip(self.lag_tau * self.qd, -LEAD_MAX, LEAD_MAX)
        q_out = np.clip(self.q_cmd + lead, self.q_min, self.q_max)
        if self.branch * math.sin(q_out[1] + self.alpha) < 0.02 and abs(q_out[1] + self.alpha) < 1.0:
            q_out[1] = self.q_cmd[1]
        q_out = np.clip(self.filter_output(q_out), self.q_min, self.q_max)
        step_max = self.v_out_max * dt
        q_out = np.clip(self.q_out + np.clip(q_out - self.q_out, -step_max, step_max), self.q_min, self.q_max)
        self.q_out = q_out.copy()
        info['q_ref'] = self.q_cmd.copy()
        return q_out, info


_default = None


def controller(p_cam, quat_cam, q, dt=0.1):
    global _default
    if _default is None:
        _default = VisualServo()
    q_cmd, _ = _default.step(p_cam, q, quat_cam, dt)
    return q_cmd
