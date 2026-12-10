#!/usr/bin/env python3
import argparse
import bisect
import math
import os
import sys
import time

import numpy as np
import rerun as rr
import rerun.blueprint as rrb

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from visual_servo import servo_core as sc

DEBUG_FIELDS = ['e_theta', 'e_d', 'e_psi', 'm0', 'm1', 'q_ik0', 'q_ik1', 'q_cmd0', 'q_cmd1', 'q_now0', 'q_now1', 'held',
                'reachable', 'inside_limits', 'mode', 'd_target', 'seen', 'lost', 'target0', 'target1', 'q_ref0', 'q_ref1']
MODES = ['track', 'distance_limited', 'joint_limited', 'hold']
IMAGE_TOPIC = '/camera/camera/infra1/image_rect_raw'
INFO_TOPIC = '/camera/camera/infra1/camera_info'
MESH_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'twolink_gazebo', 'meshes')
STATE_LAG = 0.015
MARKER_HALF = 0.03
TRAIL = 90
ROBOT = 'world/robot'
GHOST = 'world/command'
CAM = 'world/robot/link1/link2/camera'
GREY = [150, 150, 155, 255]
GHOST_COLOR = [255, 150, 40, 90]


def blueprint():
    return rrb.Blueprint(
        rrb.Horizontal(
            rrb.Spatial3DView(name='3D', origin='world'),
            rrb.Vertical(
                rrb.Spatial2DView(name='camera (IR)', origin=CAM),
                rrb.TimeSeriesView(name='tracking error', origin='plots/error'),
                rrb.Horizontal(rrb.TimeSeriesView(name='q1 (rad)', origin='plots/q1'),
                               rrb.TimeSeriesView(name='q1 speed (rad/s)', origin='plots/qd1')),
                rrb.Horizontal(rrb.TimeSeriesView(name='q2 (rad)', origin='plots/q2'),
                               rrb.TimeSeriesView(name='q2 speed (rad/s)', origin='plots/qd2')),
                row_shares=[3, 2, 2, 2]),
            column_shares=[3, 2]),
        collapse_panels=True)


def joint_transforms(q):
    return (rr.Transform3D(translation=[0.0, 0.0, sc.JOINT1_Z], rotation_axis_angle=rr.RotationAxisAngle([0, 0, 1], q[0])),
            rr.Transform3D(translation=[sc.L1, 0.0, sc.JOINT2_Z], rotation_axis_angle=rr.RotationAxisAngle([0, 0, 1], q[1])))


class Viz:
    def __init__(self, servo):
        self.servo = servo
        self.t0 = None
        self.state_t, self.state_q = [], []
        self.k = None
        self.size = None
        self.trail = []
        self.last_mode = None
        self.last_image = -1.0
        self.prev_debug = None

    def time(self, t):
        if self.t0 is None:
            self.t0 = t
        rr.set_time('time', duration=t - self.t0)

    def setup(self):
        rr.log('world', rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
        for path, mesh, color in ((ROBOT, 'base', GREY), (f'{ROBOT}/link1', 'link1', GREY),
                                  (f'{ROBOT}/link1/link2', 'link2', GREY), (f'{GHOST}/link1', 'link1', GHOST_COLOR),
                                  (f'{GHOST}/link1/link2', 'link2', GHOST_COLOR)):
            f = os.path.join(MESH_DIR, f'{mesh}.STL')
            if os.path.exists(f):
                rr.log(f'{path}/mesh', rr.Asset3D(path=f, albedo_factor=color), static=True)
        mount = self.servo.mount
        rr.log(CAM, rr.Transform3D(translation=mount[:3, 3], mat3x3=mount[:3, :3]), static=True)
        rr.log(f'{CAM}/body', rr.Boxes3D(centers=[[0.0, 0.0, -sc.CAM_DEPTH / 2]],
                                         half_sizes=[[sc.CAM_WIDTH / 2, sc.CAM_HEIGHT / 2, sc.CAM_DEPTH / 2]],
                                         colors=[[30, 30, 35]], fill_mode='solid'), static=True)
        rr.log(f'{CAM}/goal', rr.Points3D([[0.0, 0.0, self.servo.d_goal]], radii=0.006, colors=[[60, 200, 90]],
                                          labels=['goal 0.20 m']), static=True)
        lo, hi = sc.reach_ring(self.servo.l2, self.servo.alpha, self.servo.branch, self.servo.q_min, self.servo.q_max)
        a = np.linspace(0, 2 * math.pi, 181)
        rings = [np.column_stack([r * np.cos(a), r * np.sin(a), np.full_like(a, self.servo.cam_z)]) for r in (lo, hi)]
        rr.log('world/reach', rr.LineStrips3D(rings, radii=0.0015, colors=[[90, 140, 255, 120]],
                                              labels=[f'reach {lo:.2f} m', f'reach {hi:.2f} m']), static=True)
        for name, color in (('measured', [40, 120, 230]), ('command', [255, 150, 40]), ('reference', [60, 190, 90])):
            for j in (1, 2):
                rr.log(f'plots/q{j}/{name}', rr.SeriesLines(colors=[color], names=[name], widths=[1.5]), static=True)
                rr.log(f'plots/qd{j}/{name}', rr.SeriesLines(colors=[color], names=[name], widths=[1.5]), static=True)
        rr.log('plots/error/bearing_deg', rr.SeriesLines(colors=[[230, 70, 70]], names=['bearing error (deg)']), static=True)
        rr.log('plots/error/distance_cm', rr.SeriesLines(colors=[[90, 90, 230]], names=['distance error (cm)']), static=True)

    def q_at(self, t):
        if not self.state_t:
            return None
        i = bisect.bisect_left(self.state_t, t)
        if i <= 0:
            return np.array(self.state_q[0])
        if i >= len(self.state_t):
            return np.array(self.state_q[-1])
        t0, t1 = self.state_t[i - 1], self.state_t[i]
        w = (t - t0) / (t1 - t0) if t1 > t0 else 1.0
        return (1 - w) * np.array(self.state_q[i - 1]) + w * np.array(self.state_q[i])

    def on_state(self, t, q, qd):
        if self.state_q:
            q = [self.state_q[-1][j] + sc.wrap(q[j] - self.state_q[-1][j]) for j in range(2)]
        self.state_t.append(t)
        self.state_q.append(list(q))
        if len(self.state_t) > 2000:
            del self.state_t[:1000], self.state_q[:1000]
        self.time(t)
        t1, t2 = joint_transforms(q)
        rr.log(f'{ROBOT}/link1', t1)
        rr.log(f'{ROBOT}/link1/link2', t2)
        for j in range(2):
            rr.log(f'plots/q{j + 1}/measured', rr.Scalars(q[j]))
            rr.log(f'plots/qd{j + 1}/measured', rr.Scalars(qd[j]))

    def on_debug(self, t, d):
        f = dict(zip(DEBUG_FIELDS, d))
        self.time(t)
        q_cmd = [f['q_cmd0'], f['q_cmd1']]
        t1, t2 = joint_transforms(q_cmd)
        rr.log(f'{GHOST}/link1', t1)
        rr.log(f'{GHOST}/link1/link2', t2)
        for j in range(2):
            rr.log(f'plots/q{j + 1}/command', rr.Scalars(f[f'q_cmd{j}']))
            rr.log(f'plots/q{j + 1}/reference', rr.Scalars(f[f'q_ref{j}']))
        if self.prev_debug is not None and t - self.prev_debug[0] > 1e-3:
            dt = t - self.prev_debug[0]
            for j in range(2):
                for key, name in ((f'q_cmd{j}', 'command'), (f'q_ref{j}', 'reference')):
                    rr.log(f'plots/qd{j + 1}/{name}', rr.Scalars(sc.wrap(f[key] - self.prev_debug[1][key]) / dt))
        self.prev_debug = (t, f)
        if f['seen'] > 0.5 and math.isfinite(f['e_theta']):
            rr.log('plots/error/bearing_deg', rr.Scalars(math.degrees(f['e_theta'])))
            rr.log('plots/error/distance_cm', rr.Scalars(f['e_d'] * 100.0))
        if math.isfinite(f['target0']):
            rr.log('world/target', rr.Points3D([[f['target0'], f['target1'], self.servo.cam_z]], radii=0.008,
                                               colors=[[255, 60, 200]], labels=['predicted target']))
        mode = MODES[int(f['mode'])] if 0 <= int(f['mode']) < len(MODES) else '?'
        if f['lost'] > 0.5 and mode != 'hold':
            mode = 'lost (coasting)'
        if mode != self.last_mode:
            rr.log('log/mode', rr.TextLog(f'mode: {mode}'))
            self.last_mode = mode

    def on_cmd(self, t, q):
        pass

    def on_info(self, k, width, height):
        if self.k is None:
            self.k = np.array(k, dtype=float).reshape(3, 3)
            self.size = (width, height)
            rr.log(CAM, rr.Pinhole(image_from_camera=self.k, resolution=[width, height], camera_xyz=rr.ViewCoordinates.RDF,
                                   image_plane_distance=0.12, color=[60, 200, 90]), static=True)
            rr.log(f'{CAM}/center', rr.Points2D([[self.k[0, 2], self.k[1, 2]]], radii=4.0, colors=[[60, 200, 90]]),
                   static=True)

    def on_image(self, t, stamp, img, min_period):
        if stamp - self.last_image < min_period:
            return
        self.last_image = stamp
        self.time(stamp)
        rr.log(f'{CAM}/image', rr.Image(img, color_model='L'))

    def on_marker(self, t, stamp, p, quat):
        self.time(stamp)
        q = self.q_at(stamp - STATE_LAG)
        if q is None:
            return
        cam = sc.camera_transform(q, self.servo.mount)
        rot = sc.quat_to_matrix(*quat)
        if rot is None:
            return
        center = (cam @ np.append(p, 1.0))[:3]
        r_base = cam[:3, :3] @ rot
        corners_m = np.array([[-1, 1, 0], [1, 1, 0], [1, -1, 0], [-1, -1, 0], [-1, 1, 0]], dtype=float) * MARKER_HALF
        rr.log('world/marker', rr.LineStrips3D([center + corners_m @ r_base.T], radii=0.002, colors=[[255, 220, 0]]))
        rr.log('world/marker/normal', rr.Arrows3D(origins=[center], vectors=[r_base[:, 2] * 0.05], colors=[[255, 220, 0]]))
        rr.log('world/sight', rr.LineStrips3D([[cam[:3, 3], center]], radii=0.001, colors=[[255, 220, 0, 120]]))
        self.trail.append(center)
        self.trail = self.trail[-TRAIL:]
        rr.log('world/marker_trail', rr.LineStrips3D([np.array(self.trail)], radii=0.0012, colors=[[255, 220, 0, 90]]))
        if self.k is not None:
            pts = (np.asarray(p) + corners_m @ rot.T)
            uv = (self.k @ (pts / pts[:, 2:3]).T).T[:, :2]
            rr.log(f'{CAM}/marker', rr.LineStrips2D([uv], radii=2.0, colors=[[255, 220, 0]]))
            center_uv = (self.k @ (np.asarray(p) / p[2]))[:2]
            origin = np.array([self.k[0, 2], self.k[1, 2]])
            e_theta, e_d, _ = sc.marker_errors(p, None, self.servo.d_goal)
            color = [60, 200, 90] if abs(math.degrees(e_theta)) < 3.0 and abs(e_d) < 0.02 else [255, 80, 80]
            rr.log(f'{CAM}/error', rr.Arrows2D(origins=[origin], vectors=[center_uv - origin], radii=2.5, colors=[color],
                                                labels=[f'{math.degrees(e_theta):+.1f}°  {e_d * 100:+.1f} cm'],
                                                show_labels=True))


def image_array(msg):
    if msg.encoding not in ('mono8', '8UC1'):
        return None
    return np.frombuffer(bytes(msg.data), dtype=np.uint8).reshape(msg.height, msg.step)[:, :msg.width]


def run_bag(viz, path, image_period):
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message
    reader = rosbag2_py.SequentialReader()
    storage = 'mcap' if any(f.endswith('.mcap') for f in os.listdir(path)) else 'sqlite3'
    reader.open(rosbag2_py.StorageOptions(uri=path, storage_id=storage),
                rosbag2_py.ConverterOptions(input_serialization_format='cdr', output_serialization_format='cdr'))
    types = {t.name: get_message(t.type) for t in reader.get_all_topics_and_types()}
    print(f'Reading {path}: ' + ', '.join(sorted(types)))
    while reader.has_next():
        topic, data, t = reader.read_next()
        t *= 1e-9
        if topic not in types:
            continue
        m = deserialize_message(data, types[topic])
        if topic == '/robot_state':
            viz.on_state(t, [m.qpos1, m.qpos2], [m.qvel1, m.qvel2])
        elif topic == '/visual_servo/debug':
            viz.on_debug(t, list(m.data))
        elif topic == '/aruco_detector/pose_stamped':
            stamp = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
            o = m.pose.orientation
            viz.on_marker(t, stamp, [m.pose.position.x, m.pose.position.y, m.pose.position.z], [o.x, o.y, o.z, o.w])
        elif topic == INFO_TOPIC:
            viz.on_info(m.k, m.width, m.height)
        elif topic == IMAGE_TOPIC:
            img = image_array(m)
            if img is not None:
                viz.on_image(t, m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, img, image_period)


def run_live(viz, image_period):
    import rclpy
    from geometry_msgs.msg import PoseStamped
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CameraInfo, Image
    from std_msgs.msg import Float64MultiArray
    from twolink_msgs.msg import XYpos

    rclpy.init()
    node = Node('rerun_viz')

    def now():
        return time.time()

    def stamp_of(msg):
        return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9

    node.create_subscription(XYpos, 'robot_state', lambda m: viz.on_state(now(), [m.qpos1, m.qpos2],
                                                                          [m.qvel1, m.qvel2]), 50)
    node.create_subscription(Float64MultiArray, 'visual_servo/debug', lambda m: viz.on_debug(now(), list(m.data)), 50)
    node.create_subscription(PoseStamped, '/aruco_detector/pose_stamped', lambda m: viz.on_marker(
        now(), stamp_of(m), [m.pose.position.x, m.pose.position.y, m.pose.position.z],
        [m.pose.orientation.x, m.pose.orientation.y, m.pose.orientation.z, m.pose.orientation.w]), 50)
    node.create_subscription(CameraInfo, INFO_TOPIC, lambda m: viz.on_info(m.k, m.width, m.height), 10)

    def on_image(m):
        img = image_array(m)
        if img is not None:
            viz.on_image(now(), stamp_of(m), img, image_period)

    node.create_subscription(Image, IMAGE_TOPIC, on_image, qos_profile_sensor_data)
    print('Live: listening to /robot_state, /visual_servo/debug, /aruco_detector/pose_stamped and the IR image. '
          'Ctrl+C to stop.')
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


def main():
    parser = argparse.ArgumentParser(description='Rerun view of the visual servo: robot, camera, marker and errors.')
    parser.add_argument('--bag', help='replay a rosbag2 folder instead of listening live')
    parser.add_argument('--save', help='also write the recording to this .rrd file')
    parser.add_argument('--no-viewer', action='store_true', help='do not open the viewer (use with --save)')
    parser.add_argument('--image-rate', type=float, default=15.0, help='images per second sent to Rerun')
    args = parser.parse_args()
    rr.init('robot_programming_servo')
    sinks = []
    if not args.no_viewer:
        os.environ['PATH'] = os.path.dirname(sys.executable) + os.pathsep + os.environ.get('PATH', '')
        rr.spawn(connect=False)
        sinks.append(rr.GrpcSink())
    if args.save:
        sinks.append(rr.FileSink(args.save))
    if not sinks:
        print('Nothing to do: give --save or drop --no-viewer.')
        return 1
    rr.set_sinks(*sinks, default_blueprint=blueprint())
    rr.send_blueprint(blueprint(), make_active=True, make_default=True)
    viz = Viz(sc.VisualServo())
    viz.setup()
    period = 1.0 / args.image_rate if args.image_rate > 0 else 0.0
    if args.bag:
        run_bag(viz, args.bag, period)
    else:
        run_live(viz, period)
    return 0


if __name__ == '__main__':
    sys.exit(main())
