#!/usr/bin/env python3
"""RViz view of the visual servo, modelled on tools/rerun_viz.py.

Publishes
  /joint_states                 robot pose from /robot_state (drives the RViz robot model / TF)
  /visual_servo/viz             MarkerArray: frustum, goal, reach rings, marker square/normal/sight/trail,
                                predicted target, command ghost robot (no 3D text)
  /visual_servo/status          Image: side panel with mode, errors, joint angles and a colour legend
  /visual_servo/camera_plane    PointCloud2: the camera image drawn as a textured plane inside the frustum
  /visual_servo/camera_view     Image: annotated camera image for the RViz Image panel
"""
import math

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import Point, PoseStamped
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, JointState, PointCloud2, PointField
from std_msgs.msg import ColorRGBA, Float64MultiArray, Header
from twolink_msgs.msg import XYpos
from visualization_msgs.msg import Marker, MarkerArray

from visual_servo import servo_core as sc

DEBUG_FIELDS = ['e_theta', 'e_d', 'e_psi', 'm0', 'm1', 'q_ik0', 'q_ik1', 'q_cmd0', 'q_cmd1', 'q_now0', 'q_now1', 'held',
                'reachable', 'inside_limits', 'mode', 'd_target', 'seen', 'lost', 'target0', 'target1', 'q_ref0', 'q_ref1']
MODES = ['track', 'distance_limited', 'joint_limited', 'hold']
TOPICS = {'ir': ('/camera/camera/infra1/image_rect_raw', '/camera/camera/infra1/camera_info',
                 'camera_infra1_optical_frame'),
          'color': ('/camera/camera/color/image_raw', '/camera/camera/color/camera_info',
                    'camera_color_optical_frame')}
BASE = 'base_link'
MARKER_HALF = 0.03
TRAIL = 90
STATE_LAG = 0.015
MESH = 'package://twolink_gazebo/meshes/{}.STL'

YELLOW = (1.0, 0.86, 0.0, 1.0)
GREEN = (0.24, 0.78, 0.35, 1.0)
RED = (1.0, 0.31, 0.31, 1.0)
BLUE = (0.35, 0.55, 1.0, 0.6)
MAGENTA = (1.0, 0.24, 0.78, 1.0)
GHOST = (1.0, 0.59, 0.16, 0.35)
WHITE = (1.0, 1.0, 1.0, 1.0)


def rgba(c):
    return ColorRGBA(r=float(c[0]), g=float(c[1]), b=float(c[2]), a=float(c[3]))


def pt(p):
    return Point(x=float(p[0]), y=float(p[1]), z=float(p[2]))


def bgr(c):
    return tuple(int(255 * v) for v in (c[2], c[1], c[0]))


def matrix_to_quat(r):
    w = math.sqrt(max(0.0, 1.0 + r[0, 0] + r[1, 1] + r[2, 2])) / 2.0
    x = math.copysign(math.sqrt(max(0.0, 1.0 + r[0, 0] - r[1, 1] - r[2, 2])) / 2.0, r[2, 1] - r[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1.0 - r[0, 0] + r[1, 1] - r[2, 2])) / 2.0, r[0, 2] - r[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1.0 - r[0, 0] - r[1, 1] + r[2, 2])) / 2.0, r[1, 0] - r[0, 1])
    return x, y, z, w


class RvizViz(Node):
    def __init__(self):
        super().__init__('rviz_viz')
        p = {x.name: x.value for x in self.declare_parameters('', [
            ('camera', sc.CAMERA), ('plane_distance', 0.12), ('plane_step', 4), ('image_rate', 15.0),
            ('cam_center_y', sc.CAM_CENTER_Y), ('cam_bottom_z', sc.CAM_BOTTOM_Z), ('cam_back_x', sc.CAM_BACK_X),
            ('cam_yaw', sc.CAM_YAW), ('cam_pitch', 0.0), ('cam_roll', 0.0), ('d_goal', sc.D_GOAL)])}
        camera = p['camera']
        if camera not in TOPICS:
            raise ValueError(f"camera must be 'ir' or 'color', not {camera!r}")
        image_topic, info_topic, self.optical = TOPICS[camera]
        self.plane_d = float(p['plane_distance'])
        self.step = max(1, int(p['plane_step']))
        self.image_period = 1.0 / p['image_rate'] if p['image_rate'] > 0 else 0.0
        mount = sc.mount_transform(p['cam_center_y'], p['cam_bottom_z'], p['cam_back_x'],
                                   p['cam_yaw'], p['cam_pitch'], p['cam_roll'], camera)
        self.servo = sc.VisualServo(d_goal=p['d_goal'], mount=mount)

        self.bridge = CvBridge()
        self.k = None
        self.size = None
        self.state_t, self.state_q = [], []
        self.trail = []
        self.marker = None          # (time, p_cam, rot_cam)
        self.debug = None
        self.last_image = 0.0

        self.joint_pub = self.create_publisher(JointState, 'joint_states', 10)
        self.viz_pub = self.create_publisher(MarkerArray, 'visual_servo/viz', 10)
        self.plane_pub = self.create_publisher(PointCloud2, 'visual_servo/camera_plane', 2)
        self.view_pub = self.create_publisher(Image, 'visual_servo/camera_view', 2)
        self.status_pub = self.create_publisher(Image, 'visual_servo/status', 2)

        self.create_subscription(XYpos, 'robot_state', self.on_state, 50)
        self.create_subscription(Float64MultiArray, 'visual_servo/debug', self.on_debug, 50)
        self.create_subscription(PoseStamped, '/aruco_detector/pose_stamped', self.on_marker, 50)
        self.create_subscription(CameraInfo, info_topic, self.on_info, 10)
        self.create_subscription(Image, image_topic, self.on_image, qos_profile_sensor_data)
        self.create_timer(1.0, self.publish_static)
        self.create_timer(1.0 / 30.0, self.publish_dynamic)
        self.create_timer(0.1, self.publish_status)
        self.get_logger().info(f'RViz visualisation: {camera} camera, image plane at {self.plane_d:.2f} m '
                               f'in {self.optical}.')

    # ---------------- inputs ----------------
    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_state(self, m):
        q = [m.qpos1, m.qpos2]
        if self.state_q:
            q = [self.state_q[-1][j] + sc.wrap(q[j] - self.state_q[-1][j]) for j in range(2)]
        self.state_t.append(self.now())
        self.state_q.append(q)
        if len(self.state_t) > 2000:
            del self.state_t[:1000], self.state_q[:1000]
        js = JointState()
        js.header.stamp = self.get_clock().now().to_msg()
        js.name = ['joint1', 'joint2']
        js.position = [float(m.qpos1), float(m.qpos2)]
        js.velocity = [float(m.qvel1), float(m.qvel2)]
        self.joint_pub.publish(js)

    def q_at(self, t):
        if not self.state_t:
            return None
        i = int(np.searchsorted(self.state_t, t))
        if i <= 0:
            return np.array(self.state_q[0])
        if i >= len(self.state_t):
            return np.array(self.state_q[-1])
        t0, t1 = self.state_t[i - 1], self.state_t[i]
        w = (t - t0) / (t1 - t0) if t1 > t0 else 1.0
        return (1 - w) * np.array(self.state_q[i - 1]) + w * np.array(self.state_q[i])

    def on_debug(self, m):
        if len(m.data) >= len(DEBUG_FIELDS):
            self.debug = dict(zip(DEBUG_FIELDS, m.data))

    def on_info(self, m):
        if self.k is None:
            self.k = np.array(m.k, dtype=float).reshape(3, 3)
            self.size = (m.width, m.height)
            self.get_logger().info(f'CameraInfo {m.width}x{m.height}, fx={self.k[0, 0]:.1f}')

    def on_marker(self, m):
        o = m.pose.orientation
        rot = sc.quat_to_matrix(o.x, o.y, o.z, o.w)
        if rot is None:
            return
        p = np.array([m.pose.position.x, m.pose.position.y, m.pose.position.z])
        now = self.now()
        self.marker = (now, p, rot)
        q = self.q_at(now - STATE_LAG)
        if q is not None:
            cam = sc.camera_transform(q, self.servo.mount)
            self.trail.append((cam @ np.append(p, 1.0))[:3])
            self.trail = self.trail[-TRAIL:]

    def fresh_marker(self, max_age=0.3):
        if self.marker is None or self.now() - self.marker[0] > max_age:
            return None
        return self.marker

    # ---------------- camera image ----------------
    def on_image(self, msg):
        if self.k is None:
            return
        now = self.now()
        if now - self.last_image < self.image_period:
            return
        self.last_image = now
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as e:  # noqa: BLE001
            self.get_logger().warning(f'image conversion failed: {e}', throttle_duration_sec=5.0)
            return
        self.annotate(frame)
        out = self.bridge.cv2_to_imgmsg(frame, encoding='bgr8')
        out.header = msg.header
        self.view_pub.publish(out)
        self.publish_plane(frame, msg.header.stamp)

    def annotate(self, frame):
        k = self.k
        cx, cy = k[0, 2], k[1, 2]
        h, w = frame.shape[:2]
        scale = max(1, w // 424)
        cv2.drawMarker(frame, (int(cx), int(cy)), bgr(GREEN), cv2.MARKER_CROSS, 18 * scale, 2 * scale)
        marker = self.fresh_marker()
        if marker is None:
            cv2.putText(frame, 'no marker', (10, 30 * scale), cv2.FONT_HERSHEY_SIMPLEX, 0.8 * scale, bgr(RED), 2 * scale)
            return
        _, p, rot = marker
        corners = np.array([[-1, 1, 0], [1, 1, 0], [1, -1, 0], [-1, -1, 0]], dtype=float) * MARKER_HALF
        pts = p + corners @ rot.T
        if np.any(pts[:, 2] <= 1e-3):
            return
        uv = (k @ (pts / pts[:, 2:3]).T).T[:, :2]
        cv2.polylines(frame, [uv.astype(np.int32)], True, bgr(YELLOW), 3 * scale)
        c_uv = (k @ (p / p[2]))[:2]
        e_theta, e_d, _ = sc.marker_errors(p, None, self.servo.d_goal)
        ok = abs(math.degrees(e_theta)) < 3.0 and abs(e_d) < 0.02
        color = bgr(GREEN if ok else RED)
        cv2.arrowedLine(frame, (int(cx), int(cy)), (int(c_uv[0]), int(c_uv[1])), color, 2 * scale, tipLength=0.15)
        label = f'{math.degrees(e_theta):+.1f} deg  {e_d * 100:+.1f} cm'
        cv2.putText(frame, label, (int(c_uv[0]) + 8, int(c_uv[1]) - 8), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6 * scale, color, 2 * scale)

    def publish_plane(self, frame, stamp):
        s = self.step
        small = frame[::s, ::s]
        rows, cols = small.shape[:2]
        k = self.k
        u = np.arange(cols) * s + (s - 1) / 2.0
        v = np.arange(rows) * s + (s - 1) / 2.0
        uu, vv = np.meshgrid(u, v)
        z = self.plane_d
        cloud = np.zeros(rows * cols, dtype=[('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('rgb', '<u4')])
        cloud['x'] = ((uu - k[0, 2]) / k[0, 0] * z).ravel()
        cloud['y'] = ((vv - k[1, 2]) / k[1, 1] * z).ravel()
        cloud['z'] = z
        b, g, r = (small[..., i].astype(np.uint32).ravel() for i in range(3))
        cloud['rgb'] = (r << 16) | (g << 8) | b
        msg = PointCloud2()
        msg.header = Header(stamp=stamp, frame_id=self.optical)
        msg.height, msg.width = 1, cloud.size
        msg.fields = [PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
                      PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
                      PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
                      PointField(name='rgb', offset=12, datatype=PointField.UINT32, count=1)]
        msg.is_bigendian = False
        msg.point_step = 16
        msg.row_step = 16 * cloud.size
        msg.is_dense = True
        msg.data = cloud.tobytes()
        self.plane_pub.publish(msg)

    # ---------------- markers ----------------
    def mk(self, ns, mid, mtype, frame, color, scale=(0.002, 0.002, 0.002)):
        m = Marker()
        m.header.frame_id = frame
        m.header.stamp = self.get_clock().now().to_msg()
        m.ns, m.id, m.type, m.action = ns, mid, mtype, Marker.ADD
        m.pose.orientation.w = 1.0
        m.scale.x, m.scale.y, m.scale.z = (float(s) for s in scale)
        m.color = rgba(color)
        m.frame_locked = True
        return m

    def text(self, ns, mid, frame, pos, label, color, size=0.03):
        m = self.mk(ns, mid, Marker.TEXT_VIEW_FACING, frame, color, (0.0, 0.0, size))
        m.pose.position = pt(pos)
        m.text = label.replace(' ', '\u00a0')  # RViz2 draws plain spaces very wide
        return m

    def delete(self, ns, mid):
        m = Marker()
        m.ns, m.id, m.action = ns, mid, Marker.DELETE
        m.header.frame_id = BASE
        return m

    def publish_static(self):
        arr = MarkerArray()
        # Frustum + image border, in the camera optical frame (follows the robot through TF).
        if self.k is not None:
            w, h = self.size
            z = self.plane_d
            c = [np.array([(u - self.k[0, 2]) / self.k[0, 0] * z, (v - self.k[1, 2]) / self.k[1, 1] * z, z])
                 for u, v in ((0, 0), (w, 0), (w, h), (0, h))]
            m = self.mk('frustum', 0, Marker.LINE_LIST, self.optical, GREEN, (0.0012, 0, 0))
            for i in range(4):
                m.points += [pt((0, 0, 0)), pt(c[i]), pt(c[i]), pt(c[(i + 1) % 4])]
            arr.markers.append(m)
        goal = self.mk('goal', 0, Marker.SPHERE, self.optical, GREEN, (0.012, 0.012, 0.012))
        goal.pose.position = pt((0, 0, self.servo.d_goal))
        arr.markers.append(goal)
        # Reach rings at camera height, in the base frame.
        lo, hi = sc.reach_ring(self.servo.l2, self.servo.alpha, 1.0, self.servo.q_min, self.servo.q_max)
        a = np.linspace(0, 2 * math.pi, 181)
        for i, r in enumerate((lo, hi)):
            m = self.mk('reach', i, Marker.LINE_STRIP, BASE, BLUE, (0.003, 0, 0))
            m.points = [pt((r * math.cos(t), r * math.sin(t), self.servo.cam_z)) for t in a]
            arr.markers.append(m)
        self.viz_pub.publish(arr)

    def publish_dynamic(self):
        arr = MarkerArray()
        marker = self.fresh_marker()
        q = self.q_at(self.now() - STATE_LAG)
        if marker is not None and q is not None:
            _, p, rot = marker
            cam = sc.camera_transform(q, self.servo.mount)
            center = (cam @ np.append(p, 1.0))[:3]
            r_base = cam[:3, :3] @ rot
            corners = np.array([[-1, 1, 0], [1, 1, 0], [1, -1, 0], [-1, -1, 0], [-1, 1, 0]], dtype=float) * MARKER_HALF
            sq = self.mk('marker', 0, Marker.LINE_STRIP, BASE, YELLOW, (0.004, 0, 0))
            sq.points = [pt(center + c @ r_base.T) for c in corners]
            plate = self.mk('marker', 1, Marker.CUBE, BASE, YELLOW[:3] + (0.25,),
                            (2 * MARKER_HALF, 2 * MARKER_HALF, 0.001))
            plate.pose.position = pt(center)
            x, y, z, w = matrix_to_quat(r_base)
            plate.pose.orientation.x, plate.pose.orientation.y = x, y
            plate.pose.orientation.z, plate.pose.orientation.w = z, w
            normal = self.mk('marker', 2, Marker.ARROW, BASE, YELLOW, (0.003, 0.007, 0.01))
            normal.points = [pt(center), pt(center + r_base[:, 2] * 0.05)]
            sight = self.mk('marker', 3, Marker.LINE_LIST, BASE, YELLOW[:3] + (0.5,), (0.0015, 0, 0))
            sight.points = [pt(cam[:3, 3]), pt(center)]
            arr.markers += [sq, plate, normal, sight]
        else:
            arr.markers += [self.delete('marker', i) for i in range(4)]
        if len(self.trail) >= 2:
            tr = self.mk('trail', 0, Marker.LINE_STRIP, BASE, YELLOW[:3] + (0.45,), (0.0025, 0, 0))
            tr.points = [pt(x) for x in self.trail]
            arr.markers.append(tr)

        d = self.debug
        if d is not None:
            if math.isfinite(d['target0']):
                t = self.mk('target', 0, Marker.SPHERE, BASE, MAGENTA, (0.016, 0.016, 0.016))
                t.pose.position = pt((d['target0'], d['target1'], self.servo.cam_z))
                arr.markers.append(t)
            else:
                arr.markers.append(self.delete('target', 0))
            # Command ghost robot (orange, translucent).
            if math.isfinite(d['q_cmd0']):
                t1 = sc.transform((0.0, 0.0, sc.JOINT1_Z), (0.0, 0.0, d['q_cmd0']))
                t2 = t1 @ sc.transform((sc.L1, 0.0, sc.JOINT2_Z), (0.0, 0.0, d['q_cmd1']))
                for i, (name, tf) in enumerate((('link1', t1), ('link2', t2))):
                    g = self.mk('command_ghost', i, Marker.MESH_RESOURCE, BASE, GHOST, (1.0, 1.0, 1.0))
                    g.mesh_resource = MESH.format(name)
                    g.pose.position = pt(tf[:3, 3])
                    x, y, z, w = matrix_to_quat(tf[:3, :3])
                    g.pose.orientation.x, g.pose.orientation.y = x, y
                    g.pose.orientation.z, g.pose.orientation.w = z, w
                    arr.markers.append(g)
        self.viz_pub.publish(arr)

    # ---------------- side status panel ----------------
    def publish_status(self):
        W, H = 460, 430
        img = np.full((H, W, 3), (40, 36, 34), np.uint8)
        font = cv2.FONT_HERSHEY_SIMPLEX
        grey, white = (170, 170, 170), (235, 235, 235)
        y = [0]

        def row(label, value='', color=white, gap=30):
            y[0] += gap
            cv2.putText(img, label, (16, y[0]), font, 0.55, grey, 1, cv2.LINE_AA)
            cv2.putText(img, value, (190, y[0]), font, 0.6, color, 1 if color == white else 2, cv2.LINE_AA)

        def heading(text):
            y[0] += 34
            cv2.putText(img, text, (12, y[0]), font, 0.6, white, 2, cv2.LINE_AA)
            cv2.line(img, (12, y[0] + 7), (W - 12, y[0] + 7), (90, 90, 90), 1)
            y[0] += 4

        d = self.debug
        marker = self.fresh_marker()
        heading('VISUAL SERVO')
        if d is None:
            row('mode', 'waiting for marker', bgr(WHITE))
        else:
            mode = MODES[int(d['mode'])] if 0 <= int(d['mode']) < len(MODES) else '?'
            if d['lost'] > 0.5 and mode != 'hold':
                mode = 'lost (coasting)'
            row('mode', mode, bgr(GREEN if mode == 'track' else RED if mode in ('hold', 'lost (coasting)') else YELLOW))
        if marker is not None:
            _, p, rot = marker
            e_theta, e_d, _ = sc.marker_errors(p, None, self.servo.d_goal)
            e_psi = math.atan2(rot[0, 2], -rot[2, 2])
            ok_t, ok_d = abs(math.degrees(e_theta)) < 3.0, abs(e_d) < 0.02
            row('marker', f'seen   {np.linalg.norm(p) * 100:.1f} cm', bgr(YELLOW))
            row('bearing error', f'{math.degrees(e_theta):+.1f} deg', bgr(GREEN if ok_t else RED))
            row('distance error', f'{e_d * 100:+.1f} cm', bgr(GREEN if ok_d else RED))
            row('parallel error', f'{math.degrees(e_psi):+.1f} deg',
                bgr(GREEN if abs(math.degrees(e_psi)) < 3.0 else RED))
        else:
            row('marker', 'not seen', bgr(RED))
            row('bearing error', '-')
            row('distance error', '-')
            row('parallel error', '-')
        lo, hi = sc.reach_ring(self.servo.l2, self.servo.alpha, 1.0, self.servo.q_min, self.servo.q_max)
        row('goal / reach', f'{self.servo.d_goal:.2f} m  /  {lo:.2f}-{hi:.2f} m')
        q = self.state_q[-1] if self.state_q else None
        if q is not None:
            cmd = (d['q_cmd0'], d['q_cmd1']) if d is not None and math.isfinite(d['q_cmd0']) else None
            for j in range(2):
                text = f'{math.degrees(q[j]):+7.1f} deg'
                if cmd is not None:
                    text += f'  (cmd {math.degrees(cmd[j]):+.1f})'
                row(f'q{j + 1}', text)
        heading('LEGEND')
        y[0] += 6
        items = [(YELLOW, 'marker / trail'), (MAGENTA, 'predicted target'), (GHOST[:3] + (1.0,), 'command pose'),
                 (GREEN, 'camera view / goal'), (BLUE[:3] + (1.0,), 'reach range')]
        for i, (c, name) in enumerate(items):
            cx, cy = 16 + (i % 2) * 220, y[0] + 22 * (i // 2) + 10
            cv2.rectangle(img, (cx, cy - 10), (cx + 14, cy + 4), bgr(c), -1)
            cv2.putText(img, name, (cx + 22, cy + 3), font, 0.5, white, 1, cv2.LINE_AA)
        msg = self.bridge.cv2_to_imgmsg(img, encoding='bgr8')
        msg.header.stamp = self.get_clock().now().to_msg()
        self.status_pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = RvizViz()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == '__main__':
    main()
