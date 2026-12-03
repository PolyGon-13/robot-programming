#!/usr/bin/env python3
"""비주얼 서보 노드.

구독: /robot_state (twolink_msgs/XYpos), /aruco_detector/pose (geometry_msgs/Pose, 카메라 광학 좌표)
발행: /des_value (twolink_msgs/CMD)      관절 목표각 q1des, q2des [rad]
      /servo/error (Vector3Stamped)    x: 좌우 각도오차 [deg], y: 거리오차 [mm], z: 평행오차 [deg]
      /servo/markers (MarkerArray)     RViz 시각화
"""
import bisect
import math
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Point, Pose, Vector3Stamped
from rclpy.node import Node
from twolink_msgs.msg import CMD, XYpos
from visualization_msgs.msg import Marker, MarkerArray

from . import kinematics as kin
from .servo_core import ServoController

MODE_TEXT = {
    'parallel': '정면(평행) + 좌우 중앙 추종 중',
    'parallel_limited': '완전 평행 불가: 좌우 중앙 유지, 평행은 최대한',
    'track': '좌우 중앙 + 거리 추종 중',
    'distance_limited': '거리 목표에서 1cm 이상 벗어남 (작업공간 한계 또는 평행과 절충)',
    'center_only': '거리 목표 도달 불가: 좌우 중앙만 맞춤',
    'joint_limit': '관절 한계: 한계에서 정지',
    'lost': '마커 놓침: 감속 정지',
    'wait': '마커 대기',
}


class ServoNode(Node):
    def __init__(self):
        super().__init__('twolink_servo')
        p = {x.name: x.value for x in self.declare_parameters('', [
            ('d_goal', 0.20), ('rate', 30.0), ('kp', 6.0), ('v_max', 5.0), ('a_max', 10.0),
            ('filter_tau', 0.06), ('lead_time', 0.2), ('lost_timeout', 0.5), ('image_delay', 0.05),
            ('q_limit', kin.Q_LIMIT), ('mode', 'balanced'), ('w_parallel', 0.3), ('dist_range', [0.15, 0.50]), ('normal_tau', 0.15),
            ('cam_x', kin.CAM_X), ('cam_y', kin.CAM_Y), ('cam_z', kin.CAM_Z), ('cam_yaw', kin.CAM_YAW),
            ('marker_topic', '/aruco_detector/pose'), ('frame_id', 'base_link')])}
        self.p = p
        self.mount = kin.Mount(p['cam_x'], p['cam_y'], p['cam_z'], p['cam_yaw'])
        self.ctrl = ServoController(self.mount, p['d_goal'], p['filter_tau'], p['kp'], p['v_max'],
                                    p['a_max'], p['lost_timeout'], p['q_limit'], p['lead_time'],
                                    p['mode'], p['dist_range'], p['normal_tau'], p['w_parallel'])
        self.dt = 1.0 / p['rate']
        self.state_t, self.state_q = [], []
        self.marker = None
        self.last_seen = None
        self.started = False
        self.last_mode = None
        self.last_tick = None

        self.cmd_pub = self.create_publisher(CMD, 'des_value', 10)
        self.err_pub = self.create_publisher(Vector3Stamped, 'servo/error', 10)
        self.viz_pub = self.create_publisher(MarkerArray, 'servo/markers', 10)
        self.create_subscription(XYpos, 'robot_state', self.on_state, 50)
        self.create_subscription(Pose, p['marker_topic'], self.on_marker, 10)
        self.create_timer(self.dt, self.on_timer)
        r_lo, r_hi = self.ctrl.reach()
        self.get_logger().info(
            f"mode={p['mode']}, d_goal {p['d_goal']:.2f} m, {p['rate']:.0f} Hz, kp {p['kp']}, v_max {p['v_max']} rad/s, "
            f"a_max {p['a_max']} rad/s^2, 거리 유지 가능 반경 {r_lo:.3f}~{r_hi:.3f} m. "
            '/robot_state 와 첫 마커를 기다리는 중.')

    # ------------------------------------------------------------------
    def on_state(self, msg):
        now = time.monotonic()
        self.state_t.append(now)
        self.state_q.append((msg.qpos1, msg.qpos2))
        cut = bisect.bisect_left(self.state_t, now - 2.0)
        if cut:
            del self.state_t[:cut], self.state_q[:cut]

    def on_marker(self, msg):
        self.marker = (time.monotonic(),
                       (msg.position.x, msg.position.y, msg.position.z),
                       (msg.orientation.x, msg.orientation.y, msg.orientation.z, msg.orientation.w))

    def q_at(self, t):
        """시각 t 의 관절각 (robot_state 기록 선형보간)."""
        i = bisect.bisect_left(self.state_t, t)
        if i <= 0:
            return np.array(self.state_q[0])
        if i >= len(self.state_t):
            return np.array(self.state_q[-1])
        t0, t1 = self.state_t[i - 1], self.state_t[i]
        w = (t - t0) / (t1 - t0) if t1 > t0 else 1.0
        return (1 - w) * np.array(self.state_q[i - 1]) + w * np.array(self.state_q[i])

    # ------------------------------------------------------------------
    def on_timer(self):
        now = time.monotonic()
        dt = self.dt if self.last_tick is None else now - self.last_tick
        self.last_tick = now
        if not self.state_t or now - self.state_t[-1] > 1.0:
            self.get_logger().warning('/robot_state 없음(또는 1초 이상 끊김): 명령 보내지 않음',
                                      throttle_duration_sec=2.0)
            self.marker = None
            return

        raw = None
        if self.marker is not None:
            t_m, p_cam, quat = self.marker
            self.marker = None
            raw = self.ctrl.update_marker(p_cam, self.q_at(t_m - self.p['image_delay']), t_m, quat)
            if raw is not None:
                self.last_seen = t_m
                self.publish_error(p_cam, quat)

        if not self.started:
            if raw is None:
                return
            if self.count_publishers('des_value') > 1:
                self.get_logger().error('/des_value 를 발행하는 다른 노드가 있음(키보드 노드?). 시작 안 함.',
                                        throttle_duration_sec=2.0)
                return
            self.ctrl.reset(self.state_q[-1])
            self.started = True
            self.get_logger().info('첫 마커 수신: 서보 시작')

        q_cmd, info = self.ctrl.step(now, dt)
        msg = CMD()
        msg.q1des, msg.q2des = float(q_cmd[0]), float(q_cmd[1])
        self.cmd_pub.publish(msg)

        if info['mode'] != self.last_mode:
            self.get_logger().info(f"[{info['mode']}] {MODE_TEXT[info['mode']]}")
            self.last_mode = info['mode']
        self.publish_viz(info, raw)

    # ------------------------------------------------------------------
    def publish_error(self, p_cam, quat):
        e_c, e_d, e_p = kin.marker_errors(p_cam, quat, self.ctrl.d_goal)
        m = Vector3Stamped()
        m.header.stamp = self.get_clock().now().to_msg()
        m.header.frame_id = 'camera_color_optical_frame'
        m.vector.x = math.degrees(e_c)
        m.vector.y = e_d * 1000.0
        m.vector.z = math.degrees(e_p)
        self.err_pub.publish(m)

    def publish_viz(self, info, raw):
        z = self.mount.height
        stamp = self.get_clock().now().to_msg()
        arr = MarkerArray()

        def mk(i, typ, rgba, scale):
            k = Marker()
            k.header.frame_id = self.p['frame_id']
            k.header.stamp = stamp
            k.ns = 'servo'
            k.id = i
            k.type = typ
            k.action = Marker.ADD
            k.pose.orientation.w = 1.0
            k.scale.x, k.scale.y, k.scale.z = scale
            k.color.r, k.color.g, k.color.b, k.color.a = rgba
            arr.markers.append(k)
            return k

        q_now = np.array(self.state_q[-1])
        cam, heading = kin.camera_pose(q_now, self.mount)
        length = info['dist'] if math.isfinite(info['dist']) else self.ctrl.d_goal
        goal = cam + length * np.array([math.cos(heading), math.sin(heading)])
        # 카메라 광축 (카메라 → 목표 거리 지점)
        axis = mk(0, Marker.LINE_STRIP, (0.2, 0.8, 1.0, 1.0), (0.004, 0.0, 0.0))
        axis.points = [Point(x=cam[0], y=cam[1], z=z), Point(x=goal[0], y=goal[1], z=z)]
        g = mk(1, Marker.SPHERE, (0.2, 0.8, 1.0, 0.8), (0.015, 0.015, 0.015))
        g.pose.position = Point(x=goal[0], y=goal[1], z=z)
        # 필터링된 마커 추정 위치
        est = mk(2, Marker.SPHERE, (1.0, 0.5, 0.0, 0.9), (0.02, 0.02, 0.02))
        if info['marker'] is not None:
            est.pose.position = Point(x=info['marker'][0], y=info['marker'][1], z=z)
        else:
            est.action = Marker.DELETE
        # 이번 측정 (카메라 → 마커)
        ray = mk(3, Marker.LINE_STRIP, (1.0, 1.0, 0.0, 0.8), (0.002, 0.0, 0.0))
        if raw is not None:
            ray.points = [Point(x=cam[0], y=cam[1], z=z), Point(x=raw[0], y=raw[1], z=z)]
        else:
            ray.action = Marker.DELETE
        # 추정한 마커 법선 (마커 앞면 방향)
        nrm = mk(5, Marker.ARROW, (0.8, 0.3, 1.0, 1.0), (0.004, 0.008, 0.012))
        if info['marker'] is not None and info['normal_yaw'] is not None:
            a = info['normal_yaw']
            mx, my = info['marker'][0], info['marker'][1]
            nrm.points = [Point(x=mx, y=my, z=z), Point(x=mx + 0.08 * math.cos(a), y=my + 0.08 * math.sin(a), z=z)]
        else:
            nrm.action = Marker.DELETE
        txt = mk(4, Marker.TEXT_VIEW_FACING, (1.0, 1.0, 1.0, 1.0), (0.0, 0.0, 0.025))
        txt.pose.position = Point(x=0.0, y=0.0, z=0.36)
        txt.text = f"{info['mode']}  dist={info['dist']:.2f}m (goal {self.ctrl.d_goal:.2f})"
        self.viz_pub.publish(arr)


def main(args=None):
    rclpy.init(args=args)
    node = ServoNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == '__main__':
    main()
