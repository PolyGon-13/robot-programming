"""twolink 평면 기구학 / 가상 링크 역기구학 (ROS 의존성 없음).

좌표계
- base: URDF base_link. 두 관절 모두 +Z축 회전이므로 수평면(x, y)만 다룬다.
- link2: joint2 위치가 원점, link2 의 +x 가 팔 방향.
- 카메라 광학 좌표계(OpenCV): x 오른쪽, y 아래, z 앞(광축).
  카메라는 link2 끝에 link2 +x 방향(cam_yaw=0)을 보도록 달려 있다.

목표: 마커 중심이 영상 좌우 중앙(p_cam.x = 0)에 오고, 광축 거리(p_cam.z)가 d 가 되도록 한다.
→ "카메라 앞 d 지점"을 끝단으로 하는 가상 2링크 팔을 만들고, 그 끝단이 마커 (x, y)에 오도록
  평면 2링크 IK 를 푼다.
"""
import math

import numpy as np

# URDF (twolinkbot.urdf.xacro)
L1 = 0.143          # joint1 -> joint2 수평 거리 [m]
JOINT1_Z = 0.128    # base -> joint1 높이 [m]
JOINT2_Z = 0.052    # joint1 -> joint2 높이 [m]

# 카메라(D435 컬러 광학 중심) 장착 위치, link2 좌표계 [m]
# (polygon 브랜치 URDF 의 실측값: camera_link + color 오프셋)
CAM_X = 0.10853
CAM_Y = 0.03233
CAM_Z = 0.02864
CAM_YAW = 0.0

Q_LIMIT = 3.0       # 관절 한계 [rad] (±pi 근처 각도 보고는 검증 안 됨)
PHI_MIN = 0.15      # 가상 링크가 완전히 펴지는 특이점 회피 [rad]
PHI_MAX = 2.80      # 완전히 접히는 자세 회피 [rad]


def wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def rot2(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s], [s, c]])


class Mount:
    """link2 좌표계에서 카메라 광학 중심 위치와 광축 방향."""

    def __init__(self, x=CAM_X, y=CAM_Y, z=CAM_Z, yaw=CAM_YAW):
        self.x, self.y, self.z, self.yaw = float(x), float(y), float(z), float(yaw)

    @property
    def height(self):
        """base 기준 카메라 높이 [m]."""
        return JOINT1_Z + JOINT2_Z + self.z


def joint2_position(q):
    return np.array([L1 * math.cos(q[0]), L1 * math.sin(q[0])])


def camera_pose(q, mount):
    """정기구학: base 기준 카메라 위치 (x, y)와 광축 방향각."""
    heading = q[0] + q[1]
    pos = joint2_position(q) + rot2(heading) @ np.array([mount.x, mount.y])
    return pos, heading + mount.yaw


def cam_to_base(p_cam, q, mount):
    """카메라 광학 좌표계의 점 → base 수평면 (x, y).

    광학 z(앞) = 카메라 전방, 광학 x(오른쪽) = 카메라 왼쪽의 반대.
    """
    pos, heading = camera_pose(q, mount)
    return pos + rot2(heading) @ np.array([p_cam[2], -p_cam[0]])


def base_to_cam(m_xy, q, mount):
    """base 수평면 점 → 카메라 광학 좌표계 (x, z). (시뮬레이션·테스트용)"""
    pos, heading = camera_pose(q, mount)
    f, left = rot2(heading).T @ (np.asarray(m_xy, dtype=float) - pos)
    return -left, f


def virtual_link(mount, d):
    """joint2 → '카메라 앞 d 지점' 을 잇는 가상 링크의 길이 l2 와 link2 대비 각도 alpha."""
    tip = np.array([mount.x, mount.y]) + rot2(mount.yaw) @ np.array([d, 0.0])
    return math.hypot(tip[0], tip[1]), math.atan2(tip[1], tip[0])


def reach_range(l2, phi_min=PHI_MIN, phi_max=PHI_MAX):
    """가상 끝단이 닿을 수 있는 base 원점 기준 반경 [r_min, r_max]."""
    def r(phi):
        return math.sqrt(L1 * L1 + l2 * l2 + 2 * L1 * l2 * math.cos(phi))
    return r(phi_max), r(phi_min)


def ik(m_xy, l2, alpha, elbow=1.0, phi_min=PHI_MIN, phi_max=PHI_MAX):
    """평면 2링크 IK.

    가상 끝단 = 마커 (x, y).  phi = q2 + alpha (link1 과 가상 링크 사이 각).
      cos(phi) = (r^2 - L1^2 - l2^2) / (2 L1 l2)
      q1 = atan2(y, x) - atan2(l2 sin(phi), L1 + l2 cos(phi))
      q2 = phi - alpha
    도달 불가능하면 phi 를 [phi_min, phi_max] 로 자르고 ok=False.
    반환: (q1, q2), ok, |phi|
    """
    mx, my = float(m_xy[0]), float(m_xy[1])
    c = (mx * mx + my * my - L1 * L1 - l2 * l2) / (2.0 * L1 * l2)
    phi = math.acos(min(1.0, max(-1.0, c)))
    ok = phi_min <= phi <= phi_max
    phi = min(phi_max, max(phi_min, phi))
    p = elbow * phi
    q1 = math.atan2(my, mx) - math.atan2(l2 * math.sin(p), L1 + l2 * math.cos(p))
    return np.array([wrap(q1), wrap(p - alpha)]), ok, phi


def center_only(m_xy, q2, mount):
    """q2 를 고정한 채 q1 만으로 마커를 광축 위(좌우 중앙)에 놓는다.

    q1=0 일 때 카메라 위치 c0, 광축 u0. q1 회전 후 c0 + t*u0 가 마커와 같은 반경이면 된다:
      |c0 + t u0| = |m|  →  t^2 + 2(c0·u0) t + |c0|^2 - |m|^2 = 0
    반환: (q1, t[=그때의 거리]) 또는 None
    """
    c0, h0 = camera_pose((0.0, q2), mount)
    u0 = np.array([math.cos(h0), math.sin(h0)])
    m = np.asarray(m_xy, dtype=float)
    b = float(c0 @ u0)
    disc = b * b - float(c0 @ c0) + float(m @ m)
    if disc < 0.0:
        return None
    t = -b + math.sqrt(disc)
    if t <= 0.03:
        return None
    p = c0 + t * u0
    return wrap(math.atan2(m[1], m[0]) - math.atan2(p[1], p[0])), t


def center_only_many(m_xy, q2s, mount):
    """center_only 를 q2 배열에 대해 한꺼번에 계산. 반환: q1[], t[] (불가능한 곳은 nan)."""
    q2s = np.asarray(q2s, dtype=float)
    h0 = q2s + mount.yaw
    c0x = L1 + np.cos(q2s) * mount.x - np.sin(q2s) * mount.y
    c0y = np.sin(q2s) * mount.x + np.cos(q2s) * mount.y
    ux, uy = np.cos(h0), np.sin(h0)
    b = c0x * ux + c0y * uy
    m = np.asarray(m_xy, dtype=float)
    disc = b * b - (c0x * c0x + c0y * c0y) + float(m @ m)
    with np.errstate(invalid='ignore'):
        t = -b + np.sqrt(disc)
    t = np.where((disc >= 0) & (t > 0.03), t, np.nan)
    px, py = c0x + t * ux, c0y + t * uy
    q1 = math.atan2(m[1], m[0]) - np.arctan2(py, px)
    return (q1 + math.pi) % (2 * math.pi) - math.pi, t


def solve_parallel(m_xy, normal_yaw, mount, q_ref, q_limit=Q_LIMIT, t_range=(0.15, 0.50),
                   w_move=0.01, d_pref=0.20, w_dist=0.01, step=0.01):
    """평행 + 좌우 중앙.

    목표: 카메라 광축 = 마커 법선 (카메라가 마커를 정면으로 봄) 이고, 마커가 광축 위(좌우 중앙).
    조건 2개 / 관절 2개 → 보통 정확한 해가 있고, 거리는 그 결과로 정해진다.

    방법: q2 를 훑으면서 각 q2 에서 q1 으로 좌우 중앙을 '정확히' 맞추고(center_only),
          그중 평행 오차 e_par = (q1+q2+yaw) - (법선 반대 방향) 가 가장 작은 해를 고른다.
          → 완전 평행이 불가능해도 중앙은 유지하고 평행은 최대한 맞춘다.
          거리가 t_range 밖인 해는 제외, w_move 로 현재 자세에서 가까운 해를 선호(갑작스러운 자세 전환 방지),
          w_dist 로 d_pref 보다 가까운 해를 불리하게(평행을 조금 더 맞추려고 마커에 바짝 붙는 것 방지).
      비용 = e_par^2 + w_move*|dq|^2 + w_dist*(max(0, d_pref - t)/0.1)^2
    반환: (q, e_par, t) 또는 None
    """
    h_des = normal_yaw + math.pi
    q_ref = np.asarray(q_ref, dtype=float)

    def evaluate(q2s):
        q1, t = center_only_many(m_xy, q2s, mount)
        with np.errstate(invalid='ignore'):
            q1 = q_ref[0] + (q1 - q_ref[0] + math.pi) % (2 * math.pi) - math.pi
            e_par = (q1 + q2s + mount.yaw - h_des + math.pi) % (2 * math.pi) - math.pi
            # 평행 오차 + 움직임 크기 정규화: 평행이 거의 안 좋아지는데 관절을 크게 움직이는 해는 피한다
            cost = (e_par ** 2 + w_move * ((q1 - q_ref[0]) ** 2 + (q2s - q_ref[1]) ** 2)
                    + w_dist * (np.maximum(0.0, d_pref - t) / 0.1) ** 2)
            bad = np.isnan(t) | (t < t_range[0]) | (t > t_range[1]) | (np.abs(q1) > q_limit)
        return np.where(bad, np.inf, cost), q1, e_par, t

    grid = np.arange(-q_limit, q_limit + 1e-9, step)
    cost, q1, e_par, t = evaluate(grid)
    i = int(np.argmin(cost))
    if not np.isfinite(cost[i]):
        return None
    # 격자 주변을 잘게 다시 탐색
    fine = np.clip(grid[i] + np.linspace(-step, step, 41), -q_limit, q_limit)
    cost, q1, e_par, t = evaluate(fine)
    j = int(np.argmin(cost))
    return np.array([q1[j], fine[j]]), float(e_par[j]), float(t[j])


def solve_weighted(m_xy, mount, q_ref, d_goal, normal_yaw=None, w_dist=1.0, w_par=0.3, w_move=0.01,
                   q_limit=Q_LIMIT, t_range=(0.10, 0.60), step=0.01):
    """좌우 중앙(필수) + 거리 유지(우선) + 평행(가능한 만큼).

    좌우 중앙과 거리를 둘 다 정확히 맞추면 2자유도를 다 쓰므로 평행에 쓸 자유도가 없다.
    그래서 q2 를 훑으며 각 q2 에서 q1 으로 좌우 중앙을 정확히 맞추고(center_only), 아래 비용이 최소인 해를 고른다.
      비용 = w_dist*((t - d_goal)/0.1)^2 + w_par*e_par^2 + w_move*|dq|^2
    - w_dist 가 크므로 거리 오차가 우선 줄어든다(거리 1 cm = 0.01, 평행 10도 = w_par*0.03).
    - normal_yaw 가 없거나 w_par=0 이면 순수 거리 유지.
    - 거리 목표가 작업공간 밖이면 자연스럽게 '중앙 유지 + 가능한 가장 가까운 거리' 가 된다.
    반환: (q, t, e_par) 또는 None
    """
    q_ref = np.asarray(q_ref, dtype=float)
    use_par = normal_yaw is not None and w_par > 0
    h_des = (normal_yaw + math.pi) if use_par else 0.0

    def evaluate(q2s):
        q1, t = center_only_many(m_xy, q2s, mount)
        with np.errstate(invalid='ignore'):
            q1 = q_ref[0] + (q1 - q_ref[0] + math.pi) % (2 * math.pi) - math.pi
            e_par = (q1 + q2s + mount.yaw - h_des + math.pi) % (2 * math.pi) - math.pi
            cost = w_dist * ((t - d_goal) / 0.1) ** 2 + w_move * ((q1 - q_ref[0]) ** 2 + (q2s - q_ref[1]) ** 2)
            if use_par:
                cost = cost + w_par * e_par ** 2
            bad = np.isnan(t) | (t < t_range[0]) | (t > t_range[1]) | (np.abs(q1) > q_limit)
        return np.where(bad, np.inf, cost), q1, e_par, t

    grid = np.arange(-q_limit, q_limit + 1e-9, step)
    cost, q1, e_par, t = evaluate(grid)
    i = int(np.argmin(cost))
    if not np.isfinite(cost[i]):
        return None
    fine = np.clip(grid[i] + np.linspace(-step, step, 41), -q_limit, q_limit)
    cost, q1, e_par, t = evaluate(fine)
    j = int(np.argmin(cost))
    return np.array([q1[j], fine[j]]), float(t[j]), (float(e_par[j]) if use_par else float('nan'))


def normal_yaw_in_base(quat, q, mount, min_horizontal=0.3):
    """마커 법선(앞면 방향)의 base 수평 방향각. 법선이 거의 수직(위/아래)이면 None."""
    n = quat_to_matrix(*quat)[:, 2]            # 광학 좌표계: x 오른쪽, z 앞
    if math.hypot(n[0], n[2]) < min_horizontal:
        return None
    _, heading = camera_pose(q, mount)
    v = rot2(heading) @ np.array([n[2], -n[0]])
    return math.atan2(v[1], v[0])


def quat_to_matrix(x, y, z, w):
    n = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def matrix_to_quat(r):
    t = r[0, 0] + r[1, 1] + r[2, 2]
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        return np.array([(r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s, 0.25 * s])
    i = int(np.argmax([r[0, 0], r[1, 1], r[2, 2]]))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = math.sqrt(1.0 + r[i, i] - r[j, j] - r[k, k]) * 2
    q = np.zeros(4)
    q[i] = 0.25 * s
    q[j] = (r[j, i] + r[i, j]) / s
    q[k] = (r[k, i] + r[i, k]) / s
    q[3] = (r[k, j] - r[j, k]) / s
    return q


def marker_errors(p_cam, quat=None, d_goal=0.2):
    """표시용 오차: 좌우 각도 [rad], 거리 [m], 평행(마커 법선 vs 광축) [rad]."""
    e_center = math.atan2(p_cam[0], p_cam[2])
    e_dist = p_cam[2] - d_goal
    e_par = float('nan')
    if quat is not None:
        n = quat_to_matrix(*quat)[:, 2]      # 마커 z 축 = 마커 앞면 법선 (카메라 쪽)
        e_par = math.atan2(n[0], -n[2])
    return e_center, e_dist, e_par
