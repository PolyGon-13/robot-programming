import argparse
import math
import os
import sys
import time

import rerun as rr
import rerun.blueprint as rrb

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, 'src', 'visual_servo', 'tools'))

import rerun_viz as rv

sc = rv.sc
D_GOAL = 0.20
RL_TOPIC = '/rl/debug'


def blueprint():
    return rrb.Blueprint(
        rrb.Horizontal(
            rrb.Spatial3DView(name='3D', origin='world'),
            rrb.Vertical(
                rrb.Spatial2DView(name='camera (IR)', origin=rv.CAM),
                rrb.TimeSeriesView(name='tracking error seen by the policy', origin='plots/error'),
                rrb.TimeSeriesView(name='policy action (-1..1)', origin='plots/action'),
                rrb.Horizontal(rrb.TimeSeriesView(name='q1 (rad)', origin='plots/q1'),
                               rrb.TimeSeriesView(name='q1 speed (rad/s)', origin='plots/qd1')),
                rrb.Horizontal(rrb.TimeSeriesView(name='q2 (rad)', origin='plots/q2'),
                               rrb.TimeSeriesView(name='q2 speed (rad/s)', origin='plots/qd2')),
                row_shares=[3, 2, 2, 2, 2]),
            column_shares=[3, 2]),
        collapse_panels=True)


class RLViz(rv.Viz):
    def __init__(self, servo):
        super().__init__(servo)
        self.prev_rl = None
        self.last_seen = None

    def setup(self):
        super().setup()
        rr.log('plots/action/a1', rr.SeriesLines(colors=[[255, 150, 40]], names=['a1 (joint 1)'], widths=[1.5]),
               static=True)
        rr.log('plots/action/a2', rr.SeriesLines(colors=[[40, 120, 230]], names=['a2 (joint 2)'], widths=[1.5]),
               static=True)
        rr.log('plots/action/seen', rr.SeriesLines(colors=[[120, 120, 120]], names=['marker seen'], widths=[1.0]),
               static=True)

    def on_rl(self, t, d):
        if len(d) < 14:
            return
        obs, action, q_cmd = d[:10], d[10:12], d[12:14]
        self.time(t)
        t1, t2 = rv.joint_transforms(q_cmd)
        rr.log(f'{rv.GHOST}/link1', t1)
        rr.log(f'{rv.GHOST}/link1/link2', t2)
        for j in range(2):
            rr.log(f'plots/q{j + 1}/command', rr.Scalars(q_cmd[j]))
        if self.prev_rl is not None and t - self.prev_rl[0] > 1e-3:
            dt = t - self.prev_rl[0]
            for j in range(2):
                rr.log(f'plots/qd{j + 1}/command', rr.Scalars((q_cmd[j] - self.prev_rl[1][j]) / dt))
        self.prev_rl = (t, list(q_cmd))
        rr.log('plots/action/a1', rr.Scalars(action[0]))
        rr.log('plots/action/a2', rr.Scalars(action[1]))
        seen = obs[4] > 0.5
        rr.log('plots/action/seen', rr.Scalars(1.0 if seen else 0.0))
        if seen:
            rr.log('plots/error/bearing_deg', rr.Scalars(math.degrees(math.atan2(obs[0], obs[2] + D_GOAL))))
            rr.log('plots/error/distance_cm', rr.Scalars(obs[2] * 100.0))
        if seen != self.last_seen:
            rr.log('log/mode', rr.TextLog('RL: tracking' if seen else 'RL: marker lost'))
            self.last_seen = seen


def run_live(viz, image_period):
    import rclpy
    from geometry_msgs.msg import PoseStamped
    from rclpy.executors import ExternalShutdownException
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CameraInfo, Image
    from std_msgs.msg import Float64MultiArray
    from twolink_msgs.msg import XYpos

    rclpy.init()
    node = Node('rerun_rl')

    def stamp_of(msg):
        return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9

    node.create_subscription(XYpos, 'robot_state', lambda m: viz.on_state(time.time(), [m.qpos1, m.qpos2],
                                                                          [m.qvel1, m.qvel2]), 50)
    node.create_subscription(Float64MultiArray, RL_TOPIC, lambda m: viz.on_rl(time.time(), list(m.data)), 50)
    node.create_subscription(PoseStamped, '/aruco_detector/pose_stamped', lambda m: viz.on_marker(
        time.time(), stamp_of(m), [m.pose.position.x, m.pose.position.y, m.pose.position.z],
        [m.pose.orientation.x, m.pose.orientation.y, m.pose.orientation.z, m.pose.orientation.w]), 50)
    node.create_subscription(CameraInfo, rv.INFO_TOPIC, lambda m: viz.on_info(m.k, m.width, m.height), 10)

    def on_image(m):
        img = rv.image_array(m)
        if img is not None:
            viz.on_image(time.time(), stamp_of(m), img, image_period)

    node.create_subscription(Image, rv.IMAGE_TOPIC, on_image, qos_profile_sensor_data)
    print(f'Live: listening to /robot_state, {RL_TOPIC}, /aruco_detector/pose_stamped and the IR image. Ctrl+C to stop.')
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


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
        elif topic == RL_TOPIC:
            viz.on_rl(t, list(m.data))
        elif topic == '/aruco_detector/pose_stamped':
            stamp = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
            o = m.pose.orientation
            viz.on_marker(t, stamp, [m.pose.position.x, m.pose.position.y, m.pose.position.z], [o.x, o.y, o.z, o.w])
        elif topic == rv.INFO_TOPIC:
            viz.on_info(m.k, m.width, m.height)
        elif topic == rv.IMAGE_TOPIC:
            img = rv.image_array(m)
            if img is not None:
                viz.on_image(t, m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, img, image_period)


def main():
    parser = argparse.ArgumentParser(description='Rerun view of the RL policy: robot, policy command, camera, marker.')
    parser.add_argument('--bag', help='replay a rosbag2 folder instead of listening live')
    parser.add_argument('--save', help='also write the recording to this .rrd file')
    parser.add_argument('--no-viewer', action='store_true', help='do not open the viewer (use with --save)')
    parser.add_argument('--image-rate', type=float, default=15.0, help='images per second sent to Rerun')
    args = parser.parse_args()
    rr.init('robot_programming_rl')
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
    viz = RLViz(sc.VisualServo())
    viz.setup()
    period = 1.0 / args.image_rate if args.image_rate > 0 else 0.0
    if args.bag:
        run_bag(viz, args.bag, period)
    else:
        run_live(viz, period)
    return 0


if __name__ == '__main__':
    sys.exit(main())
