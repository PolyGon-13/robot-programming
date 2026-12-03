#!/usr/bin/env python3
"""시뮬레이션: 가상 로봇 + 가상 카메라 + 움직이는 가상 마커.

실제 장비와 같은 토픽을 쓰므로 servo_node 는 실제와 똑같이 동작한다.
  구독: /des_value (CMD)
  발행: /robot_state (XYpos, 10 Hz, serial_node 대신)
        /aruco_detector/pose (Pose, 카메라 광학 좌표, detection 노드 대신. 화각 밖이면 발행 안 함)
        /joint_states (RViz 로봇 모델용), /sim/markers (가상 마커·화각 시각화)

로봇 모델: 명령은 cmd_rate(10 Hz)로만 반영(시리얼 주기), 모터는 1차 지연(robot_tau) + 속도 제한.
카메라 모델: image_rate, image_delay 만큼 늦게 도착, 가우시안 노이즈, 화각(fov_deg) 밖이면 미검출.

시나리오 (ros2 param set /sim_world scenario <이름> 으로 실행 중 변경 가능)
  static, lateral(좌우), depth(앞뒤), circle, figure8, step(좌우 점프), far(작업공간 밖까지 앞뒤),
  rotate(제자리에서 마커가 좌우로 돌아감), rotate_lateral(좌우로 움직이며 돌아감), turn_step(각도 점프)
마커 자세 측정: noise_yaw_deg 노이즈, flip_rate 확률로 기울기가 뒤집힌 해(평면 마커 PnP 모호성)
"""
import collections
import math

import numpy as np
import rclpy
from geometry_msgs.msg import Point, Pose
from rcl_interfaces.msg import SetParametersResult
from rclpy.node import Node
from sensor_msgs.msg import JointState
from twolink_msgs.msg import CMD, XYpos
from visualization_msgs.msg import Marker, MarkerArray

from . import kinematics as kin

SCENARIOS = ('static', 'lateral', 'depth', 'circle', 'figure8', 'step', 'far',
             'rotate', 'rotate_lateral', 'turn_step')
SIM_DT = 0.005


class SimWorld(Node):
    def __init__(self):
        super().__init__('sim_world')
        p = {x.name: x.value for x in self.declare_parameters('', [
            ('scenario', 'lateral'), ('speed', 1.0), ('amplitude', 0.08), ('d_center', 0.20),
            ('marker_yaw_deg', 0.0), ('yaw_amp_deg', 25.0), ('marker_dz', 0.0),
            ('noise_yaw_deg', 1.5), ('flip_rate', 0.02),
            ('q_init', [0.0, math.pi / 2]), ('robot_tau', 0.12), ('robot_v_max', 3.0),
            ('cmd_rate', 10.0), ('state_rate', 10.0),
            ('image_rate', 30.0), ('image_delay', 0.05), ('fov_deg', 55.6), ('z_range', [0.07, 1.0]),
            ('noise_xy', 0.001), ('noise_z', 0.003), ('drop_rate', 0.0), ('seed', 0),
            ('cam_x', kin.CAM_X), ('cam_y', kin.CAM_Y), ('cam_z', kin.CAM_Z), ('cam_yaw', kin.CAM_YAW)])}
        self.p = p
        if p['scenario'] not in SCENARIOS:
            raise ValueError(f"scenario 는 {SCENARIOS} 중 하나")
        self.mount = kin.Mount(p['cam_x'], p['cam_y'], p['cam_z'], p['cam_yaw'])
        self.rng = np.random.default_rng(p['seed'])
        self.q = np.array(p['q_init'], dtype=float)
        self.q_target = self.q.copy()
        self.qd = np.zeros(2)
        self.cmd_latest = None
        self.t = 0.0
        self.t_scenario = 0.0
        self.image_queue = collections.deque()
        self.trail = collections.deque(maxlen=200)

        # 시나리오 기준: 시작 자세에서 카메라 앞 d_center 지점
        cam, heading = kin.camera_pose(self.q, self.mount)
        self.u = np.array([math.cos(heading), math.sin(heading)])      # 앞(광축)
        self.w = np.array([-self.u[1], self.u[0]])                      # 왼쪽
        self.center = cam + p['d_center'] * self.u

        self.state_pub = self.create_publisher(XYpos, 'robot_state', 10)
        self.pose_pub = self.create_publisher(Pose, 'aruco_detector/pose', 10)
        self.js_pub = self.create_publisher(JointState, 'joint_states', 10)
        self.viz_pub = self.create_publisher(MarkerArray, 'sim/markers', 10)
        self.create_subscription(CMD, 'des_value', self.on_cmd, 10)
        self.add_on_set_parameters_callback(self.on_param)

        self.create_timer(SIM_DT, self.on_sim)
        self.create_timer(1.0 / p['cmd_rate'], self.on_cmd_tick)
        self.create_timer(1.0 / p['state_rate'], self.on_state_tick)
        self.create_timer(1.0 / p['image_rate'], self.on_image_tick)
        self.create_timer(0.02, self.on_viz_tick)
        self.get_logger().info(
            f"시뮬레이션 시작: scenario={p['scenario']}, speed={p['speed']}, amplitude={p['amplitude']} m, "
            f"화각 {p['fov_deg']} deg, 카메라 지연 {p['image_delay']} s")

    def on_param(self, params):
        for prm in params:
            if prm.name == 'scenario':
                if prm.value not in SCENARIOS:
                    return SetParametersResult(successful=False, reason=f'{SCENARIOS} 중 하나')
                self.t_scenario = 0.0
                self.get_logger().info(f'시나리오 변경: {prm.value}')
            if prm.name in self.p:
                self.p[prm.name] = prm.value
        return SetParametersResult(successful=True)

    # ------------------------------------------------------------------ 마커 궤적
    def marker_xy(self, t):
        s, a = self.p['scenario'], self.p['amplitude']
        wt = 2 * math.pi * 0.1 * self.p['speed'] * t       # 기본 주기 10 s
        c, u, w = self.center, self.u, self.w
        if s == 'static':
            return c.copy()
        if s == 'lateral':
            return c + a * math.sin(wt) * w
        if s == 'depth':
            return c + 0.75 * a * math.sin(wt) * u
        if s == 'circle':
            return c + a * (math.sin(wt) * w + 0.75 * (1 - math.cos(wt)) * u * 0.5)
        if s == 'figure8':
            return c + a * math.sin(wt) * w + 0.5 * a * math.sin(2 * wt) * u
        if s == 'step':
            k = int(t * self.p['speed'] / 3.0) % 4
            return c + a * (0.0, 1.0, 0.0, -1.0)[k] * w
        if s == 'far':
            return c + 3.0 * a * math.sin(wt) * u
        if s == 'rotate_lateral':
            return c + a * math.sin(wt) * w
        return c.copy()

    def marker_yaw_offset(self, t):
        """시작 자세 카메라를 정면으로 보는 방향 대비 마커 회전각 [rad]."""
        s, amp = self.p['scenario'], math.radians(self.p['yaw_amp_deg'])
        wt = 2 * math.pi * 0.1 * self.p['speed'] * t
        off = math.radians(self.p['marker_yaw_deg'])
        if s == 'rotate':
            off += amp * math.sin(wt)
        elif s == 'rotate_lateral':
            off += amp * math.sin(0.7 * wt)
        elif s == 'turn_step':
            off += amp * (0.0, 1.0, 0.0, -1.0)[int(t * self.p['speed'] / 3.0) % 4]
        return off

    def marker_normal(self, t=None):
        """마커 앞면이 향하는 방향 (base 수평)."""
        t = self.t_scenario if t is None else t
        yaw = math.atan2(-self.u[1], -self.u[0]) + self.marker_yaw_offset(t)
        return np.array([math.cos(yaw), math.sin(yaw)])

    # ------------------------------------------------------------------ 로봇
    def on_cmd(self, msg):
        if math.isfinite(msg.q1des) and math.isfinite(msg.q2des):
            self.cmd_latest = np.array([msg.q1des, msg.q2des])

    def on_cmd_tick(self):
        # 시리얼 노드처럼 명령은 cmd_rate 주기로만 로봇에 전달
        if self.cmd_latest is not None:
            self.q_target = self.cmd_latest.copy()

    def on_sim(self):
        self.t += SIM_DT
        self.t_scenario += SIM_DT
        tau, vmax = self.p['robot_tau'], self.p['robot_v_max']
        v = np.clip((self.q_target - self.q) / tau, -vmax, vmax)
        self.qd = v
        self.q = self.q + v * SIM_DT

    def on_state_tick(self):
        msg = XYpos()
        cam, _ = kin.camera_pose(self.q, self.mount)
        msg.xpos, msg.ypos = float(cam[0]), float(cam[1])
        msg.qpos1, msg.qpos2 = float(self.q[0]), float(self.q[1])
        msg.qvel1, msg.qvel2 = float(self.qd[0]), float(self.qd[1])
        self.state_pub.publish(msg)

    # ------------------------------------------------------------------ 카메라
    def camera_measurement(self, noisy=True):
        m = self.marker_xy(self.t_scenario)
        x, z = kin.base_to_cam(m, self.q, self.mount)
        y = -self.p['marker_dz']                      # 광학 y 는 아래 방향
        z_lo, z_hi = self.p['z_range']
        if not (z_lo < z < z_hi) or abs(math.atan2(x, z)) > math.radians(self.p['fov_deg']) / 2:
            return None
        # 마커 자세: 마커 좌표계 x 오른쪽, y 위, z 앞면 법선 (ArUco/solvePnP 와 같은 규약)
        _, heading = kin.camera_pose(self.q, self.mount)
        n = self.marker_normal()
        # 마커를 너무 비스듬히 보면(70도 이상) ArUco 가 검출하지 못함
        if abs(kin.wrap(math.atan2(n[1], n[0]) - (heading + math.pi))) > math.radians(70.0):
            return None
        if noisy:
            # 자세 노이즈 + 가끔 뒤집힌 해: 카메라를 향하는 방향을 기준으로 상대각 부호 반전
            rel = kin.wrap(math.atan2(n[1], n[0]) - (heading + math.pi))
            if self.rng.random() < self.p['flip_rate']:
                rel = -rel
            rel += math.radians(self.rng.normal(0.0, self.p['noise_yaw_deg']))
            a = heading + math.pi + rel
            n = np.array([math.cos(a), math.sin(a)])
        to_opt = np.array([[math.sin(heading), -math.cos(heading), 0.0],     # 광학 x (오른쪽)
                           [0.0, 0.0, -1.0],                                # 광학 y (아래)
                           [math.cos(heading), math.sin(heading), 0.0]])     # 광학 z (앞)
        zb = np.array([n[0], n[1], 0.0])
        yb = np.array([0.0, 0.0, 1.0])
        xb = np.cross(yb, zb)
        rot = to_opt @ np.column_stack([xb, yb, zb])
        quat = kin.matrix_to_quat(rot)
        noise = self.rng.normal(0.0, [self.p['noise_xy'], self.p['noise_xy'], self.p['noise_z']])
        if not noisy:
            noise = np.zeros(3)
        return np.array([x, y, z]) + noise, quat

    def on_image_tick(self):
        meas = None
        if self.rng.random() >= self.p['drop_rate']:
            meas = self.camera_measurement()
        if meas is not None:
            self.image_queue.append((self.t + self.p['image_delay'], meas))
        while self.image_queue and self.image_queue[0][0] <= self.t:
            _, (pc, quat) = self.image_queue.popleft()
            msg = Pose()
            msg.position.x, msg.position.y, msg.position.z = (float(v) for v in pc)
            msg.orientation.x, msg.orientation.y, msg.orientation.z, msg.orientation.w = (float(v) for v in quat)
            self.pose_pub.publish(msg)

    # ------------------------------------------------------------------ 시각화
    def on_viz_tick(self):
        js = JointState()
        js.header.stamp = self.get_clock().now().to_msg()
        js.name = ['joint1', 'joint2']
        js.position = [float(self.q[0]), float(self.q[1])]
        self.js_pub.publish(js)

        z = self.mount.height + self.p['marker_dz']
        m = self.marker_xy(self.t_scenario)
        self.trail.append(m)
        n = self.marker_normal()
        stamp = js.header.stamp
        arr = MarkerArray()

        def mk(i, typ, rgba, scale):
            k = Marker()
            k.header.frame_id = 'base_link'
            k.header.stamp = stamp
            k.ns = 'sim'
            k.id = i
            k.type = typ
            k.pose.orientation.w = 1.0
            k.scale.x, k.scale.y, k.scale.z = scale
            k.color.r, k.color.g, k.color.b, k.color.a = rgba
            arr.markers.append(k)
            return k

        visible = self.camera_measurement(noisy=False) is not None
        plate = mk(0, Marker.CUBE, (1.0, 1.0, 1.0, 1.0) if visible else (1.0, 0.3, 0.3, 1.0), (0.004, 0.06, 0.06))
        plate.pose.position = Point(x=m[0], y=m[1], z=z)
        yaw = math.atan2(n[1], n[0])
        plate.pose.orientation.z, plate.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        normal = mk(1, Marker.ARROW, (0.2, 1.0, 0.2, 1.0), (0.003, 0.006, 0.01))
        normal.points = [Point(x=m[0], y=m[1], z=z), Point(x=m[0] + 0.05 * n[0], y=m[1] + 0.05 * n[1], z=z)]
        trail = mk(2, Marker.LINE_STRIP, (1.0, 1.0, 1.0, 0.3), (0.002, 0.0, 0.0))
        trail.points = [Point(x=p[0], y=p[1], z=z) for p in self.trail]
        # 카메라 화각
        cam, heading = kin.camera_pose(self.q, self.mount)
        zc = self.mount.height
        half = math.radians(self.p['fov_deg']) / 2
        far = self.p['z_range'][1] * 0.6
        fov = mk(3, Marker.LINE_LIST, (0.3, 1.0, 0.3, 0.5) if visible else (1.0, 0.3, 0.3, 0.5), (0.002, 0.0, 0.0))
        for s in (-1, 1):
            a = heading + s * half
            end = cam + far / math.cos(half) * np.array([math.cos(a), math.sin(a)])
            fov.points += [Point(x=cam[0], y=cam[1], z=zc), Point(x=end[0], y=end[1], z=zc)]
        self.viz_pub.publish(arr)


def main(args=None):
    rclpy.init(args=args)
    node = SimWorld()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == '__main__':
    main()
