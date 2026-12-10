#!/usr/bin/env python3
import argparse
import csv
import math
import os
import sys
import time

import numpy as np
import rclpy
from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
from rcl_interfaces.srv import SetParameters
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray
from twolink_msgs.msg import CMD, XYpos

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from visual_servo import servo_core as sc
from visual_servo.paths import data_dir

PUBLISH_PERIOD = 0.02
LAG = 0.4


class Sweep(Node):
    def __init__(self):
        super().__init__('cable_sweep')
        self.pub = self.create_publisher(CMD, 'des_value', 10)
        self.create_subscription(XYpos, 'robot_state', self.on_state, 100)
        self.create_subscription(CMD, 'board_target', self.on_board, 10)
        self.create_subscription(Float64MultiArray, 'board_diagnostics', self.on_diag, 50)
        self.params = self.create_client(SetParameters, '/serial_interface/set_parameters')
        self.board = None
        self.q = None
        self.qd = np.zeros(2)
        self.t_state = None
        self.torque = None
        self.t0 = None
        self.target = None
        self.state_rows, self.diag_rows = [], []

    def on_board(self, msg):
        self.board = np.array([msg.q1des, msg.q2des])

    def on_state(self, msg):
        raw = np.array([msg.qpos1, msg.qpos2], dtype=float)
        if self.q is None:
            if self.board is None:
                return
            turns = sc.turn_offset(raw, self.board)
            if turns is None:
                return
            self.q = raw + 2 * math.pi * turns
        else:
            self.q = sc.continuous_angles(raw, self.q)
        self.qd = np.array([msg.qvel1, msg.qvel2])
        self.t_state = time.monotonic()
        if self.t0 is not None:
            tgt = self.target if self.target is not None else (math.nan, math.nan)
            self.state_rows.append([f'{self.t_state - self.t0:.4f}', self.q[0], self.q[1], msg.qvel1, msg.qvel2,
                                    tgt[0], tgt[1]])

    def on_diag(self, msg):
        d = list(msg.data)
        if len(d) >= 4:
            self.torque = (d[2], d[3])
            if self.t0 is not None:
                q1 = self.q[0] if self.q is not None else math.nan
                self.diag_rows.append([f'{time.monotonic() - self.t0:.4f}', d[0], d[1], d[2], d[3], q1])

    def set_rate(self, hz):
        req = SetParameters.Request()
        req.parameters = [Parameter(name='diagnostic_rate', value=ParameterValue(
            type=ParameterType.PARAMETER_DOUBLE, double_value=float(hz)))]
        fut = self.params.call_async(req)
        end = time.monotonic() + 3.0
        while not fut.done() and time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.02)
        return fut.done() and fut.result().results[0].successful

    def publish(self, q):
        self.target = (float(q[0]), float(q[1]))
        m = CMD()
        m.q1des, m.q2des = self.target
        self.pub.publish(m)


def spin_for(node, seconds):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.005)


def move(node, args, j, goal, hold, events, label):
    history = []
    pos = float(node.target[j])
    v = 0.0
    stuck_since = None
    o = 1 - j

    def target(x):
        q = [0.0, 0.0]
        q[j], q[o] = x, hold
        return q

    def event(ref, tq, reason):
        events.append([label, f'{node.q[0]:.3f}', f'{node.q[1]:.3f}', f'{ref:.3f}', f'{tq:.3f}', reason])

    while True:
        for _ in range(50):
            rclpy.spin_once(node, timeout_sec=0.0)
        now = time.monotonic()
        remaining = goal - pos
        if abs(remaining) < 1e-4 and abs(v) < 1e-3:
            settle_end = now + 3.0
            while time.monotonic() < settle_end and abs(node.q[j] - goal) > 0.03:
                node.publish(target(pos))
                spin_for(node, PUBLISH_PERIOD)
            if abs(node.q[j] - goal) > 0.1:
                event(goal, max(abs(x) for x in node.torque) if node.torque else 0.0, 'goal not reached')
                return 'blocked'
            return 'reached'
        dt = PUBLISH_PERIOD
        v_brake = math.copysign(math.sqrt(2 * args.accel * abs(remaining)), remaining)
        v_goal = math.copysign(min(args.speed, abs(v_brake)), remaining)
        v += max(-args.accel * dt, min(args.accel * dt, v_goal - v))
        pos += v * dt
        if (remaining > 0) != (goal - pos > 0) or abs(goal - pos) < 1e-4:
            pos, v = goal, 0.0
        node.publish(target(pos))
        history.append((now, pos))
        if now - node.t_state > 0.5:
            return 'robot_state stopped'
        lagged = [h[1] for h in history if h[0] <= now - LAG]
        ref = lagged[-1] if lagged else history[0][1]
        error = abs(node.q[j] - ref)
        error_hold = abs(node.q[o] - hold)
        tq = max(abs(x) for x in node.torque) if node.torque else 0.0
        still = max(abs(node.qd[0]), abs(node.qd[1])) < 0.05
        if still and (error > args.stall_error or error_hold > args.stall_error or tq >= args.torque_limit):
            stuck_since = stuck_since or now
            if now - stuck_since >= args.stall_time:
                event(ref, tq, 'torque' if tq >= args.torque_limit else 'no motion')
                return 'blocked'
        else:
            stuck_since = None
        time.sleep(max(0.0, dt - (time.monotonic() - now)))


def back_off(node, args, j, sign, hold):
    node.target = tuple(node.q)
    move(node, args, j, node.q[j] - sign * 0.3, hold, [], 'back off')


def leg(node, args, j, goal, hold, events, label):
    result = move(node, args, j, goal, hold, events, label)
    print(f'{label}: {result} at q{j + 1} {node.q[j]:+.3f} rad ({node.q[j] / (2 * math.pi):+.2f} turns)')
    if result == 'blocked':
        back_off(node, args, j, 1.0 if goal > node.q[j] else -1.0, hold)
    return result


def main():
    parser = argparse.ArgumentParser(description='Turn joint 1 slowly both ways, log the motor torques and stop when '
                                                 'the joint is blocked (cable wound).')
    parser.add_argument('--turns', type=float, default=1.5, help='how far to turn each way, in turns')
    parser.add_argument('--speed', type=float, default=0.4, help='joint 1 speed (rad/s)')
    parser.add_argument('--accel', type=float, default=1.0, help='joint 1 acceleration (rad/s2)')
    parser.add_argument('--stall-error', type=float, default=0.3, help='lag that counts as blocked (rad)')
    parser.add_argument('--stall-time', type=float, default=0.5, help='blocked this long -> stop (s)')
    parser.add_argument('--torque-limit', type=float, default=0.24, help='|torque| at or above this -> stop')
    parser.add_argument('--joint', type=int, choices=[1, 2], default=1,
                        help='1: turn joint 1 both ways; 2: at each --q1 angle swing joint 2 over --q2-range')
    parser.add_argument('--q1', type=float, nargs='+', default=[-6.0, -4.5, -3.0, 0.0, 3.0, 4.3],
                        help='joint 2 mode: joint 1 angles (continuous rad) to test at')
    parser.add_argument('--q2-range', type=float, nargs=2, default=[0.15, 2.95], help='joint 2 mode: q2 low, high')
    parser.add_argument('--diag-rate', type=float, default=10.0, help='board diagnostics per second during the sweep')
    parser.add_argument('--out-dir', default=data_dir('cable_sweep'))
    parser.add_argument('--yes', action='store_true')
    args = parser.parse_args()

    rclpy.init()
    node = Sweep()
    print('Waiting for /robot_state and /board_target ...')
    end = time.monotonic() + 8.0
    while node.q is None and time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.05)
    if node.q is None:
        print('No /robot_state with a matching /board_target: is bringup running?')
        return 1
    if node.count_publishers('des_value') > 1:
        print('Another node publishes /des_value (servo or keyboard?). Stop it first.')
        return 1
    if not node.params.wait_for_service(timeout_sec=3.0) or not node.set_rate(args.diag_rate):
        print('Could not set the board diagnostic rate on serial_node (old serial_node?).')
        return 1
    start = node.q.copy()
    reach = 2 * math.pi * args.turns
    if args.joint == 1:
        plan = (f'q1 to {start[0] + reach:+.2f}, back, to {start[0] - reach:+.2f}, back, at {args.speed} rad/s; q2 held')
        minutes = 4 * reach / args.speed / 60
    else:
        lo, hi = args.q2_range
        plan = (f'for q1 in {args.q1}: move q1 there, swing q2 {start[1]:+.2f} -> {lo} -> {hi} -> {start[1]:+.2f}; '
                f'then q1 back to {start[0]:+.2f}, at {args.speed} rad/s')
        path = sum(abs(b - a) for a, b in zip([start[0]] + args.q1, args.q1 + [start[0]]))
        minutes = (path + len(args.q1) * (abs(start[1] - lo) + (hi - lo) + abs(hi - start[1]))) / args.speed / 60
    print(f'Start q1 {start[0]:+.3f} q2 {start[1]:+.3f} rad. Plan: {plan}. A move stops when a joint is still and '
          f'lags > {args.stall_error} rad or |torque| >= {args.torque_limit} for {args.stall_time} s. About '
          f'{minutes:.1f} min. Keep the e-stop in reach.')
    if not args.yes and input('Start? [y/N] ').strip().lower() != 'y':
        node.set_rate(0.5)
        return 0
    stamp = time.strftime('%Y%m%d_%H%M%S')
    os.makedirs(args.out_dir, exist_ok=True)
    prefix = os.path.join(args.out_dir, f'cable_sweep_j{args.joint}_{stamp}')
    events = []
    node.t0 = time.monotonic()
    node.publish(start)
    status = 'completed'
    try:
        if args.joint == 1:
            for sign, name in ((1, 'positive'), (-1, 'negative')):
                result = leg(node, args, 0, start[0] + sign * reach, start[1], events, name)
                if result not in ('reached', 'blocked'):
                    status = result
                    break
                spin_for(node, 1.0)
                result = leg(node, args, 0, start[0], start[1], events, f'{name} return')
                if result != 'reached':
                    status = result
                    break
                spin_for(node, 1.0)
        else:
            for q1 in args.q1:
                result = leg(node, args, 0, q1, start[1], events, f'q1 to {q1:+.2f}')
                if result != 'reached':
                    status = result if result != 'blocked' else f'q1 blocked before {q1:+.2f}'
                    break
                for goal in (args.q2_range[0], args.q2_range[1], start[1]):
                    result = leg(node, args, 1, goal, node.q[0], events, f'q1 {q1:+.2f}: q2 to {goal:+.2f}')
                    if result not in ('reached', 'blocked'):
                        status = result
                        break
                    spin_for(node, 0.5)
                if status != 'completed':
                    break
            if status == 'completed' or 'blocked' in status:
                leg(node, args, 1, start[1], node.q[0], events, 'q2 home')
                leg(node, args, 0, start[0], start[1], events, 'q1 home')
    except KeyboardInterrupt:
        status = 'aborted: Ctrl+C'
        node.publish((node.q[0], node.q[1]))
    node.set_rate(0.5)
    for path, header, rows in ((prefix + '_state.csv', ['t', 'q1', 'q2', 'qd1', 'qd2', 'q1des', 'q2des'], node.state_rows),
                               (prefix + '_diag.csv', ['t', 'applied_q1', 'applied_q2', 'torque1', 'torque2', 'q1'],
                                node.diag_rows),
                               (prefix + '_events.csv', ['leg', 'q1', 'q2', 'q1_command_lagged', 'torque', 'reason'],
                                events)):
        with open(path, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(rows)
    print(f'{status}. Saved {prefix}_state.csv, _diag.csv, _events.csv ({len(node.diag_rows)} torque samples).')
    for e in events:
        print('  blocked:', dict(zip(['leg', 'q1', 'q2', 'q1_command_lagged', 'torque', 'reason'], e)))
    node.destroy_node()
    rclpy.shutdown()
    return 0


if __name__ == '__main__':
    sys.exit(main())
