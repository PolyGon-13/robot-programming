import math
import os
import signal
import sys
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Pose
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from std_msgs.msg import Float64MultiArray
from twolink_msgs.msg import CMD, XYpos

SIM_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, SIM_DIR)
sys.path.insert(0, os.path.join(os.path.dirname(SIM_DIR), 'src', 'visual_servo'))

from visual_servo import servo_core as sc

from deploy.obs_builder import ObservationBuilder, e_psi_from_quat
from deploy.policy_np import NumpyPolicy

DEFAULT_POLICY = os.path.join(SIM_DIR, 'deploy', 'policies', 'measured_v3_policy.npz')
Q_MIN = [-6.0, 0.15]
Q_MAX = [4.3, 2.95]
BOARD_WAIT = 1.0


class RLNode(Node):
    def __init__(self):
        super().__init__('rl_servo')
        p = self.declare_parameters('', [
            ('policy', DEFAULT_POLICY), ('dry_run', False), ('q_min', Q_MIN), ('q_max', Q_MAX), ('rate', 10.0),
            ('marker_topic', '/aruco_detector/pose'), ('max_follow_error', 1.0), ('follow_timeout', 1.0),
            ('hold_after', 0.3)])
        v = {x.name: x.value for x in p}
        self.policy = NumpyPolicy(v['policy'])
        self.q_min = np.maximum(self.policy.q_min, np.array(v['q_min'], dtype=float))
        self.q_max = np.minimum(self.policy.q_max, np.array(v['q_max'], dtype=float))
        self.dry_run = bool(v['dry_run'])
        self.max_follow_error = v['max_follow_error']
        self.follow_timeout = v['follow_timeout']
        self.hold_steps = int(round(v['hold_after'] * 10.0)) if v['hold_after'] > 0 else 0
        self.cmd_topic = 'rl/des_value' if self.dry_run else 'des_value'
        self.builder = None
        self.state = None
        self.state_time = None
        self.board = None
        self.turns = None
        self.first_state_time = None
        self.marker = None
        self.started = False
        self.stopped = False
        self.last_seen = None
        self.follow_bad_since = None
        self.rate_ok = abs(v['rate'] - 10.0) < 1e-6
        self.cmd_pub = self.create_publisher(CMD, self.cmd_topic, 10)
        self.debug_pub = self.create_publisher(Float64MultiArray, 'rl/debug', 10)
        self.create_subscription(XYpos, 'robot_state', self.on_state, 50)
        self.create_subscription(CMD, 'board_target', self.on_board, 10)
        self.create_subscription(Pose, v['marker_topic'], self.on_marker, 10)
        if not self.rate_ok and not self.dry_run:
            self.get_logger().fatal(f"rate {v['rate']} Hz: the policy was trained at 10 Hz and max_dq is per step. "
                                    'Refusing to drive the robot; use rate 10 or dry_run.')
            self.stopped = True
            return
        if not self.rate_ok:
            self.get_logger().warning(f"rate {v['rate']} Hz: the policy was trained at 10 Hz (dry run only).")
        self.create_timer(1.0 / v['rate'], self.on_timer)
        self.get_logger().info(
            f"rl_servo: policy {v['policy']}, d_goal {self.policy.d_goal} m, max_dq {self.policy.max_dq} rad/step, "
            f"q1 [{self.q_min[0]:+.2f}, {self.q_max[0]:+.2f}], q2 [{self.q_min[1]:+.2f}, {self.q_max[1]:+.2f}] rad, "
            f"publishing to /{self.cmd_topic}" + (' (DRY RUN: the robot does not move)' if self.dry_run else '') +
            '. Waiting for /robot_state and the first marker.')

    def on_board(self, msg):
        self.board = np.array([msg.q1des, msg.q2des], dtype=float)

    def on_state(self, msg):
        now = time.monotonic()
        raw = np.array([msg.qpos1, msg.qpos2], dtype=float)
        if not np.all(np.isfinite(raw)):
            self.get_logger().warning('Non-finite /robot_state dropped.', throttle_duration_sec=2.0)
            return
        if self.turns is None:
            if self.first_state_time is None:
                self.first_state_time = now
            found = sc.turn_offset(raw, self.board) if self.board is not None and np.all(np.isfinite(self.board)) else None
            if found is not None:
                self.turns = found
            elif now - self.first_state_time > BOARD_WAIT:
                self.turns = np.zeros(2, dtype=int)
                self.get_logger().warning('No usable /board_target: assuming the joints are within one turn.')
            else:
                return
            if np.any(self.turns != 0):
                self.get_logger().warning(f'Joints start {self.turns[0]:+d} / {self.turns[1]:+d} full turns away from the '
                                          'reported angles: using the continuous angles.')
            self.state = raw + 2 * np.pi * self.turns
        else:
            self.state = sc.continuous_angles(raw, self.state)
        self.state_time = now

    def on_marker(self, msg):
        p = np.array([msg.position.x, msg.position.y, msg.position.z], dtype=float)
        quat = np.array([msg.orientation.x, msg.orientation.y, msg.orientation.z, msg.orientation.w], dtype=float)
        if not (np.all(np.isfinite(p)) and np.all(np.isfinite(quat)) and np.linalg.norm(quat) > 1e-6 and p[2] > 0.0):
            self.get_logger().warning('Invalid marker pose dropped.', throttle_duration_sec=2.0)
            return
        self.marker = (tuple(p), tuple(quat / np.linalg.norm(quat)))

    def publish(self, q):
        msg = CMD()
        msg.q1des, msg.q2des = float(q[0]), float(q[1])
        self.cmd_pub.publish(msg)

    def stop(self, text, hold=True):
        self.get_logger().error(text + (' Holding the current pose' if hold else ' Not commanding any more') +
                                '; restart the node to try again.')
        if hold and self.state is not None:
            self.publish(self.state)
        self.stopped = True

    def hold_on_exit(self):
        if self.started and not self.stopped and not self.dry_run and self.state is not None:
            self.publish(self.state)
            self.get_logger().info(f'Shutdown: holding ({self.state[0]:+.3f}, {self.state[1]:+.3f}).')

    def on_timer(self):
        if self.stopped or self.state is None:
            self.marker = None
            return
        if time.monotonic() - self.state_time > 1.0:
            self.get_logger().warning('/robot_state stale for more than 1 s; not commanding', throttle_duration_sec=2.0)
            self.marker = None
            return
        marker, self.marker = self.marker, None
        q_meas = self.state.copy()
        if not self.started:
            if marker is None:
                return
            if not self.dry_run and self.count_publishers('des_value') > 1:
                self.get_logger().error('Another node publishes /des_value (servo_node, keyboard?). Not starting.',
                                        throttle_duration_sec=2.0)
                return
            if np.any(q_meas < self.q_min - 0.05) or np.any(q_meas > self.q_max + 0.05):
                self.get_logger().error(
                    f'Robot at ({q_meas[0]:+.3f}, {q_meas[1]:+.3f}) is outside the joint limits; home it first.',
                    throttle_duration_sec=2.0)
                return
            self.builder = ObservationBuilder(q_meas, d_goal=self.policy.d_goal, q_min=self.q_min, q_max=self.q_max,
                                              max_dq=self.policy.max_dq, history=self.policy.obs_history)
            self.started = True
            self.get_logger().info('First marker received: RL servo started.')
        if not self.dry_run and self.count_publishers('des_value') > 1:
            self.stop('Another node started publishing /des_value.', hold=False)
            return
        if not self.dry_run:
            err = float(np.max(np.abs(q_meas - self.builder.q_cmd)))
            if err > self.max_follow_error:
                self.follow_bad_since = self.follow_bad_since or time.monotonic()
                if time.monotonic() - self.follow_bad_since > self.follow_timeout:
                    self.stop(f'Robot does not follow the command (error {err:.2f} rad > {self.max_follow_error}).')
                    return
            else:
                self.follow_bad_since = None
        if marker is not None:
            p_cam, quat = marker
            obs = self.builder.observe(p_cam, e_psi_from_quat(quat), q_meas)
        else:
            obs = self.builder.observe(None, 0.0, q_meas)
        holding = self.hold_steps > 0 and marker is None and self.builder.steps_unseen >= self.hold_steps
        action = np.zeros(2) if holding else self.policy.act(obs)
        if not np.all(np.isfinite(action)):
            self.stop('Non-finite policy action.')
            return
        q_cmd = self.builder.apply(action)
        if not np.all(np.isfinite(q_cmd)):
            self.stop('Non-finite joint command.')
            return
        self.publish(q_cmd)
        self.debug_pub.publish(Float64MultiArray(data=[float(x) for x in np.concatenate((obs[:10], action, q_cmd))]))
        seen = marker is not None
        state = 'tracking' if seen else ('holding' if holding else 'lost')
        if state != self.last_seen:
            self.get_logger().info({'tracking': 'Tracking.', 'lost': 'Marker lost: the policy keeps acting.',
                                    'holding': 'Marker lost for a while: holding the last command.'}[state])
            self.last_seen = state


def main(args=None):
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    node = RLNode()
    try:
        if not node.stopped:
            rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        try:
            node.hold_on_exit()
        except Exception as e:
            node.get_logger().error(f'Could not send the hold command on shutdown: {e}')
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == '__main__':
    main()
