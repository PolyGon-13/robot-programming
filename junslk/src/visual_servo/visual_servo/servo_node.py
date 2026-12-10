import bisect
import math
import time

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray
from twolink_msgs.msg import CMD, XYpos

from visual_servo import servo_core as sc

MODES = ['track', 'distance_limited', 'joint_limited', 'hold']
BOARD_WAIT = 3.0
MAX_IMAGE_AGE = 0.3  # a capture stamp older than this (or in the future) is treated as unusable


class ServoNode(Node):
    def __init__(self):
        super().__init__('visual_servo')
        p = self.declare_parameters('', [
            ('d_goal', sc.D_GOAL), ('v_max', sc.V_MAX), ('a_max', sc.A_MAX), ('omega', sc.OMEGA),
            ('lag_tau', sc.LAG_TAU), ('lead_time', sc.LEAD_TIME), ('coast_time', sc.COAST_TIME),
            ('deadband', sc.DEADBAND), ('track_tau', sc.TRACK_TAU), ('range_tau', sc.RANGE_TAU),
            ('q_min', list(sc.Q_MIN)), ('q_max', list(sc.Q_MAX)),
            ('cam_center_y', sc.CAM_CENTER_Y), ('cam_bottom_z', sc.CAM_BOTTOM_Z), ('cam_back_x', sc.CAM_BACK_X),
            ('cam_yaw', sc.CAM_YAW), ('cam_pitch', 0.0), ('cam_roll', 0.0), ('camera', sc.CAMERA),
            ('rate', sc.VisualServo.CONTROL_RATE), ('image_delay', sc.IMAGE_DELAY), ('v_out_max', sc.V_OUT_MAX),
            ('follow_delay', sc.FOLLOW_DELAY), ('follow_limit', sc.FOLLOW_LIMIT), ('follow_time', sc.FOLLOW_TIME),
            ('marker_topic', '/aruco_detector/pose_stamped'), ('state_delay', 0.0), ('smooth_tau', sc.SMOOTH_TAU),
            ('smooth_window', sc.SMOOTH_WINDOW), ('output_taps', list(sc.OUTPUT_TAPS)),
            ('spread', True), ('spread_hysteresis', 0.0), ('parallel_deadband_deg', math.degrees(sc.PARALLEL_DEADBAND)), ('tol_centre_deg', math.degrees(sc.TOL_CENTRE)), ('tol_dist', sc.TOL_DIST),
            ('tol_parallel_deg', math.degrees(sc.TOL_PARALLEL))])
        v = {x.name: x.value for x in p}
        self.servo = sc.VisualServo(
            d_goal=v['d_goal'], v_max=v['v_max'], a_max=v['a_max'], omega=v['omega'], lag_tau=v['lag_tau'],
            lead_time=v['lead_time'], coast_time=v['coast_time'], deadband=v['deadband'],
            q_min=v['q_min'], q_max=v['q_max'], v_out_max=v['v_out_max'], smooth_tau=v['smooth_tau'],
            smooth_window=v['smooth_window'], output_taps=[int(n) for n in v['output_taps'] if int(n) > 1],
            spread=v['spread'], spread_hysteresis=float(v['spread_hysteresis']),
            parallel_deadband=math.radians(v['parallel_deadband_deg']), tol_centre=math.radians(v['tol_centre_deg']), tol_dist=v['tol_dist'],
            tol_parallel=math.radians(v['tol_parallel_deg']),
            mount=sc.mount_transform(v['cam_center_y'], v['cam_bottom_z'], v['cam_back_x'],
                                     v['cam_yaw'], v['cam_pitch'], v['cam_roll'], v['camera']))
        self.servo.tracker.tau = v['track_tau']
        self.servo.tracker.range_tau = v['range_tau']
        self.ring = sc.reach_ring(self.servo.l2, self.servo.alpha, 1.0, self.servo.q_min, self.servo.q_max)
        self.image_delay = v['image_delay']  # fallback only: used when a marker has no usable capture stamp
        self.state_delay = v['state_delay']  # joint feedback latency (serial); measure on the robot
        self.dt = 1.0 / v['rate']
        self.servo.period = self.dt
        self.last_tick = None
        self.stamp_fallbacks = 0
        self.ages, self.ticks, self.last_report = [], [], None
        self.state_t = []
        self.state_q = []
        self.markers = []
        self.watchdog = sc.FollowWatchdog(v['follow_delay'], v['follow_limit'], v['follow_time'])
        self.started = False
        self.stale = False
        self.fault = None
        self.last_mode = None
        self.last_lost = None
        self.cmd_pub = self.create_publisher(CMD, 'des_value', 10)
        self.debug_pub = self.create_publisher(Float64MultiArray, 'visual_servo/debug', 10)
        self.create_subscription(XYpos, 'robot_state', self.on_state, 50)
        self.create_subscription(PoseStamped, v['marker_topic'], self.on_marker, 10)
        self.board = None
        self.turns = None
        self.last_raw = None
        self.first_state_time = None
        self.create_subscription(CMD, 'board_target', self.on_board, 10)
        self.create_timer(self.dt, self.on_timer)
        self.get_logger().info(
            f"visual_servo: d_goal {v['d_goal']} m, rate {v['rate']:.0f} Hz, v_max {v['v_max']} rad/s, a_max "
            f"{v['a_max']} rad/s2, omega {v['omega']}, lag_tau {v['lag_tau']} s, lead {v['lead_time']} s, coast "
            f"{v['coast_time']} s, reach ring {self.ring[0]:.3f}-{self.ring[1]:.3f} m. "
            'Waiting for /robot_state and the first marker.')

    def on_state(self, msg):
        now = time.monotonic()
        raw = np.array([msg.qpos1, msg.qpos2], dtype=float)
        if not np.all(np.isfinite(raw)):
            self.stop(f'/robot_state ({raw[0]:.3g}, {raw[1]:.3g}) is not finite', hold=False)
            return
        self.last_raw = raw
        if self.first_state_time is None:
            self.first_state_time = now
        if self.turns is None and not self.started:
            found = sc.turn_offset(raw, self.board) if self.board is not None else None
            if found is not None:
                self.turns = found
            elif now - self.first_state_time > BOARD_WAIT:
                self.turns = np.zeros(2, dtype=int)
                self.get_logger().warning('No usable /board_target: assuming the joints are within one turn.')
            if self.turns is not None:
                self.state_t, self.state_q = [], []
                if np.any(self.turns != 0):
                    self.get_logger().warning(f'Joints start {self.turns[0]:+d} / {self.turns[1]:+d} full turns away '
                                              'from the reported angles: using the continuous angles.')
        if self.turns is None:
            return
        if self.state_q:
            q = tuple(sc.continuous_angles(raw, self.state_q[-1]))
        else:
            q = tuple(raw + 2 * math.pi * self.turns)
        recent = self.state_q[-1] if self.state_t and now - self.state_t[-1] < 1.0 else None
        reason = sc.state_fault(q, recent, self.servo.q_min, self.servo.q_max)
        if reason is not None:
            self.stop(f'/robot_state ({q[0]:.3g}, {q[1]:.3g}) is {reason}', hold=False)
            return
        self.state_t.append(now)
        self.state_q.append(q)
        cutoff = bisect.bisect_left(self.state_t, now - 2.0)
        if cutoff:
            del self.state_t[:cutoff], self.state_q[:cutoff]

    def on_marker(self, msg):
        now = time.monotonic()
        pose = msg.pose
        values = (pose.position.x, pose.position.y, pose.position.z,
                  pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w)
        if not all(math.isfinite(x) for x in values):
            self.get_logger().warning('Ignoring a marker pose that is not finite', throttle_duration_sec=2.0)
            return
        # The header carries the capture time on the ROS clock; turn it into an age so it can be
        # compared with time.monotonic() without mixing clock domains.
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        age = self.get_clock().now().nanoseconds * 1e-9 - stamp
        if not (stamp > 0 and 0.0 <= age <= MAX_IMAGE_AGE):
            age = self.image_delay
            self.stamp_fallbacks += 1
            self.get_logger().warning('Marker capture stamp unusable: using arrival - image_delay',
                                      throttle_duration_sec=5.0)
        self.markers.append((now - age,
                             (pose.position.x, pose.position.y, pose.position.z),
                             (pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w)))

    def q_at(self, t):
        i = bisect.bisect_left(self.state_t, t)
        if i <= 0:
            return np.array(self.state_q[0])
        if i >= len(self.state_t):
            return np.array(self.state_q[-1])
        t0, t1 = self.state_t[i - 1], self.state_t[i]
        w = (t - t0) / (t1 - t0) if t1 > t0 else 1.0
        return (1 - w) * np.array(self.state_q[i - 1]) + w * np.array(self.state_q[i])

    def publish(self, q):
        msg = CMD()
        msg.q1des, msg.q2des = float(q[0]), float(q[1])
        self.cmd_pub.publish(msg)

    def on_board(self, msg):
        self.board = np.array([msg.q1des, msg.q2des])
        if self.started or self.last_raw is None:
            return
        found = sc.turn_offset(self.last_raw, self.board)
        if found is not None and (self.turns is None or np.any(found != self.turns)):
            if self.turns is not None:
                self.get_logger().warning(f'Board target shows the joints {found[0]:+d} / {found[1]:+d} full turns '
                                          'away from the reported angles: using the continuous angles.')
            self.turns = found
            self.state_t, self.state_q = [], []

    def stop(self, reason, hold=True):
        if self.fault is not None:
            return
        self.fault = reason
        if hold and self.started and self.state_q:
            self.publish(self.state_q[-1])
        self.get_logger().error(f'STOPPED: {reason}. No more commands; restart the node after checking the robot.')

    def on_timer(self):
        if self.fault is not None or not self.state_t:
            self.markers.clear()
            return
        now = time.monotonic()
        dt = self.dt if self.last_tick is None else now - self.last_tick
        self.last_tick = now
        if now - self.state_t[-1] > 1.0:
            self.get_logger().warning('/robot_state stale for more than 1 s; not commanding', throttle_duration_sec=2.0)
            self.markers.clear()
            if self.started:
                self.started = False
                self.stale = True
            return
        marker = max(self.markers, key=lambda m: m[0]) if self.markers else None  # newest capture
        self.markers.clear()
        if self.count_publishers('des_value') > 1:
            if self.started:
                self.stop('another node started publishing /des_value', hold=False)
            else:
                self.get_logger().error('Another node publishes /des_value (keyboard?). Not starting.',
                                        throttle_duration_sec=2.0)
            return
        if not self.started:
            if self.stale:
                self.stale = False
                self.publish(self.state_q[-1])
                self.get_logger().warning('/robot_state is back: holding the current pose until a marker is seen.')
            if marker is None:
                return
            self.servo.reset(np.array(self.state_q[-1]))
            self.watchdog.reset()
            self.started = True
            self.get_logger().info('Marker received: servo started.')
        if marker is not None:
            t_capture, p_cam, quat = marker
            image_age = now - t_capture
            q_cmd, info = self.servo.step(p_cam, self.q_at(t_capture + self.state_delay), quat, dt=dt,
                                          age=image_age)
        else:
            image_age = math.nan
            q_cmd, info = self.servo.step(None, np.array(self.state_q[-1]), dt=dt)
        if not np.all(np.isfinite(q_cmd)):
            self.stop('the controller produced a command that is not finite')
            return
        if self.watchdog.update(now, info['q_ref'], self.state_q[-1]):
            self.stop(f'the robot does not follow the command ({self.watchdog.reason})')
            return
        self.publish(q_cmd)
        m = info['marker_base'] if info['marker_base'] is not None else [math.nan] * 3
        q_ik = info['q_ik'] if info['q_ik'] is not None else [math.nan] * 2
        target = info['target'] if info['target'] is not None else [math.nan] * 2
        q_now = self.state_q[-1]
        self.debug_pub.publish(Float64MultiArray(data=[
            info['e_theta'], info['e_d'], info['e_psi'], m[0], m[1], q_ik[0], q_ik[1],
            q_cmd[0], q_cmd[1], q_now[0], q_now[1], float(info['held']),
            float(bool(info['reachable'])), float(bool(info['inside_limits'])),
            float(MODES.index(info['mode'])), info['d_target'],
            float(info['seen']), float(info['lost']), target[0], target[1],
            info['q_ref'][0], info['q_ref'][1],
            image_age, dt, float(self.stamp_fallbacks)]))  # appended: timing diagnostics
        self.report_timing(now, image_age, dt)
        if info['mode'] != self.last_mode or info['lost'] != self.last_lost:
            text = {'track': 'Tracking.',
                    'distance_limited': 'Distance goal not reachable: centring only, holding the nearest distance.',
                    'joint_limited': 'Joint 1 at its limit: centring with joint 2 only.',
                    'hold': 'No usable target: holding.'}[info['mode']]
            if info['lost'] and info['mode'] != 'hold':
                text = 'Marker lost: staying on its last predicted position.'
            self.get_logger().info(text)
            self.last_mode, self.last_lost = info['mode'], info['lost']

    def report_timing(self, now, image_age, dt):
        if math.isfinite(image_age):
            self.ages.append(image_age)
        self.ticks.append(dt)
        if self.last_report is None:
            self.last_report = now
        if now - self.last_report < 5.0:
            return
        a = np.percentile(self.ages, [50, 95]) * 1e3 if self.ages else [math.nan] * 2
        k = np.array(self.ticks)
        self.get_logger().info(
            f'timing 5 s: image age at use p50 {a[0]:.0f} / p95 {a[1]:.0f} ms ({len(self.ages)} frames), '
            f'tick {1e3 * k.mean():.1f} ms avg, {1e3 * k.max():.0f} ms max, stamp fallbacks {self.stamp_fallbacks}')
        self.ages, self.ticks, self.last_report = [], [], now


def main(args=None):
    rclpy.init(args=args)
    node = ServoNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        try:
            if node.started and node.fault is None:
                node.publish(node.servo.q_cmd)
        except Exception:
            pass
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == '__main__':
    main()
