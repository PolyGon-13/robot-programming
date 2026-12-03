"""비주얼 서보 제어기 (ROS 의존성 없음).

흐름 (매 제어 주기)
 1. 마커 측정(카메라 좌표 위치 + 자세) + 촬영 시점 관절각 → 정기구학으로 base 좌표 마커 위치·법선 방향
 2. 필터: 위치는 저역통과 + 속도 예측, 법선 방향은 저역통과 + 튀는 값(자세 추정 뒤집힘) 거르기
 3. 목표 관절각 q_goal
    - mode='balanced' (기본): 좌우 중앙(필수) + 거리 유지(우선) + 평행(거리를 조금 양보해서 가능한 만큼).
        가중치 w_parallel=0 이면 순수 거리 유지.
    - mode='parallel': 카메라가 마커를 정면으로(광축 = 마커 법선) + 좌우 중앙. 거리는 자유.
        완전 평행이 불가능하면 중앙은 유지하고 평행은 최대한.
    - mode='distance': 좌우 중앙 + 거리 d_goal 유지 (가상 링크 IK).
        거리 목표가 작업공간 밖이면 좌우 중앙만.
 4. 궤적 생성: 목표 관절각을 속도·가속도 제한을 두고 부드럽게 따라가는 기준각 q_ref
 5. q_ref 를 /des_value 로 전송
"""
import math

import numpy as np

from . import kinematics as kin


class MarkerFilter:
    """base 좌표 마커 위치 필터.

    - 위치: 1차 저역통과 (시간상수 tau)
    - 속도: 위치 변화율을 다시 저역통과 (tau_v), v_max 로 제한
    - predict(lead): 지연(시리얼 10 Hz + 모터 + 영상)을 메우기 위해 lead 초 앞 위치를 예측
    """

    def __init__(self, tau=0.06, tau_v=0.25, v_max=0.5, reset_gap=0.5):
        self.tau = tau
        self.tau_v = tau_v
        self.v_max = v_max
        self.reset_gap = reset_gap
        self.p = None
        self.v = np.zeros(2)
        self.t = None

    def update(self, m_xy, t):
        m_xy = np.asarray(m_xy, dtype=float)
        if self.p is None or t - self.t > self.reset_gap:
            self.p, self.v = m_xy.copy(), np.zeros(2)
            self.t = t
            return
        dt = t - self.t
        if dt <= 0:
            return
        a = 1.0 - math.exp(-dt / self.tau) if self.tau > 0 else 1.0
        p_new = self.p + a * (m_xy - self.p)
        av = 1.0 - math.exp(-dt / self.tau_v) if self.tau_v > 0 else 1.0
        self.v = self.v + av * ((p_new - self.p) / dt - self.v)
        speed = float(np.linalg.norm(self.v))
        if speed > self.v_max:
            self.v *= self.v_max / speed
        self.p, self.t = p_new, t

    def predict(self, lead):
        return self.p + self.v * lead


class AngleFilter:
    """각도 저역통과 필터 + 튀는 값 거르기.

    평면 마커의 자세 추정은 노이즈가 크고 가끔 기울기 부호가 뒤집힌 해로 튄다.
    현재 값과 gate 이상 차이 나는 측정은 confirm 번 연속으로 나올 때만 받아들인다.
    """

    def __init__(self, tau=0.15, gate=0.6, confirm=5, reset_gap=0.5):
        self.tau = tau
        self.gate = gate
        self.confirm = confirm
        self.reset_gap = reset_gap
        self.a = None
        self.t = None
        self.pending = 0

    def update(self, angle, t):
        if self.a is None or t - self.t > self.reset_gap:
            self.a, self.t, self.pending = angle, t, 0
            return
        d = kin.wrap(angle - self.a)
        if abs(d) > self.gate:
            self.pending += 1
            if self.pending < self.confirm:
                return
            self.a, self.t, self.pending = angle, t, 0      # 계속 그 값이면 진짜로 바뀐 것
            return
        self.pending = 0
        dt = max(t - self.t, 0.0)
        k = 1.0 - math.exp(-dt / self.tau) if self.tau > 0 else 1.0
        self.a = kin.wrap(self.a + k * d)
        self.t = t


class ServoController:
    MODES = ('wait', 'track', 'distance_limited', 'parallel', 'parallel_limited', 'center_only',
             'joint_limit', 'lost')

    def __init__(self, mount=None, d_goal=0.20, filter_tau=0.06, kp=6.0, v_max=5.0, a_max=10.0,
                 lost_timeout=0.5, q_limit=kin.Q_LIMIT, lead_time=0.2, mode='balanced',
                 dist_range=(0.15, 0.50), normal_tau=0.15, w_parallel=0.3):
        if mode not in ('balanced', 'parallel', 'distance'):
            raise ValueError("mode 는 'balanced', 'parallel', 'distance' 중 하나")
        self.w_parallel = w_parallel
        self.mount = mount or kin.Mount()
        self.mode = mode
        self.d_goal = d_goal
        self.dist_range = tuple(dist_range)
        self.kp = kp
        self.v_max = v_max
        self.a_max = a_max
        self.lost_timeout = lost_timeout
        self.q_limit = q_limit
        self.lead_time = lead_time
        self.l2, self.alpha = kin.virtual_link(self.mount, d_goal)
        gap = max(0.5, lost_timeout)
        self.filter = MarkerFilter(filter_tau, reset_gap=gap)
        self.normal = AngleFilter(normal_tau, reset_gap=gap)
        self.q_ref = None
        self.q_goal_prev = None
        self.v = np.zeros(2)
        self.elbow = 1.0

    # ------------------------------------------------------------------
    def reset(self, q):
        self.q_ref = np.clip(np.asarray(q, dtype=float), -self.q_limit, self.q_limit)
        self.q_goal_prev = None
        self.v = np.zeros(2)
        # 현재 자세의 팔꿈치 방향 유지 (반대쪽 해로 넘어가면 특이점을 지나며 크게 움직임)
        self.elbow = 1.0 if math.sin(self.q_ref[1] + self.alpha) >= 0 else -1.0

    def reach(self):
        return kin.reach_range(self.l2)

    def update_marker(self, p_cam, q_capture, t, quat=None):
        """마커 측정 1회. p_cam: 광학 좌표 (x, y, z) [m], quat: 마커 자세 (x, y, z, w), q_capture: 촬영 시점 관절각."""
        if p_cam[2] <= 0.03:
            return None
        m = kin.cam_to_base(p_cam, q_capture, self.mount)
        self.filter.update(m, t)
        if quat is not None:
            yaw = kin.normal_yaw_in_base(quat, q_capture, self.mount)
            if yaw is not None:
                self.normal.update(yaw, t)
        return m

    # ------------------------------------------------------------------
    def solve_distance(self, m_xy):
        """좌우 중앙 + 거리 유지 (가상 링크 IK)."""
        q, ok, _ = kin.ik(m_xy, self.l2, self.alpha, self.elbow)
        mode, dist = 'track', self.d_goal
        if not ok:
            # 거리 목표 불가: phi 를 한계에 둔 q2 로 고정하고 q1 으로 좌우 중앙만 맞춘다
            res = kin.center_only(m_xy, q[1], self.mount)
            mode = 'center_only'
            if res is not None:
                q = np.array([res[0], q[1]])
                dist = res[1]
            else:
                dist = float('nan')
        return q, mode, dist

    def solve(self, m_xy, t):
        """목표 관절각, 모드, 예상 거리, 예상 평행오차."""
        e_par = float('nan')
        q_near = self.q_goal_prev if self.q_goal_prev is not None else self.q_ref
        res = None
        normal_ok = self.normal.a is not None and t - self.normal.t <= self.lost_timeout
        if self.mode == 'balanced':
            r = kin.solve_weighted(m_xy, self.mount, q_near, self.d_goal,
                                   self.normal.a if normal_ok else None, w_par=self.w_parallel,
                                   q_limit=self.q_limit, t_range=(0.10, self.dist_range[1]))
            if r is not None:
                q, dist, e_par = r
                mode = 'track' if abs(dist - self.d_goal) < 0.01 else 'distance_limited'
                return self.finish(q, mode, dist, e_par)
        if self.mode == 'parallel' and normal_ok:
            res = kin.solve_parallel(m_xy, self.normal.a, self.mount, q_near, self.q_limit, self.dist_range,
                                     d_pref=self.d_goal)
        if res is not None:
            q, e_par, dist = res
            mode = 'parallel' if abs(e_par) < math.radians(2.0) else 'parallel_limited'
        else:
            q, mode, dist = self.solve_distance(m_xy)
        return self.finish(q, mode, dist, e_par)

    def finish(self, q, mode, dist, e_par):
        # 현재 기준각에서 가장 가까운 등가각 (2pi 주기)
        q = self.q_ref + np.array([kin.wrap(q[0] - self.q_ref[0]), kin.wrap(q[1] - self.q_ref[1])])
        if np.any(np.abs(q) > self.q_limit):
            q = np.clip(q, -self.q_limit, self.q_limit)
            mode = 'joint_limit'
        return q, mode, dist, e_par

    def step(self, t, dt):
        """제어 1주기. 반환: 명령 관절각 q_ref, info."""
        info = {'mode': 'wait', 'q_goal': None, 'dist': float('nan'), 'e_par': float('nan'),
                'marker': self.filter.p, 'target': None,
                'normal_yaw': self.normal.a if self.normal.a is not None else None}
        if self.q_ref is None:
            return None, info
        q_goal = None
        if self.filter.p is not None:
            if t - self.filter.t <= self.lost_timeout:
                target = self.filter.predict(self.lead_time + (t - self.filter.t))
                info['target'] = target
                q_goal, info['mode'], info['dist'], info['e_par'] = self.solve(target, t)
                info['q_goal'] = q_goal
                self.q_goal_prev = q_goal
            else:
                info['mode'] = 'lost'           # 마커를 놓치면 감속 후 정지
        dt = min(max(dt, 1e-3), 0.1)
        for j in range(2):
            if q_goal is None:
                v_des = 0.0
            else:
                e = q_goal[j] - self.q_ref[j]
                # P 속도 명령 + 남은 거리 안에 멈출 수 있는 속도로 제한(오버슈트 방지)
                v_des = self.kp * e
                v_des = math.copysign(min(abs(v_des), self.v_max, math.sqrt(2.0 * self.a_max * abs(e))), e)
            dv = min(max(v_des - self.v[j], -self.a_max * dt), self.a_max * dt)
            self.v[j] += dv
            self.q_ref[j] += self.v[j] * dt
            if abs(self.q_ref[j]) > self.q_limit:
                self.q_ref[j] = math.copysign(self.q_limit, self.q_ref[j])
                self.v[j] = 0.0
        return self.q_ref.copy(), info
