#!/usr/bin/env python3
import argparse
import csv
import json
import math
import os
import random
import sys
import time

import rclpy
from geometry_msgs.msg import PoseStamped
from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
from rcl_interfaces.srv import SetParameters
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray
from twolink_msgs.msg import CMD, XYpos

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from visual_servo import servo_core as sc
from visual_servo.paths import data_dir

Q_LIMITS = ((-3.0, 3.0), (-3.0, 3.0))
PUBLISH_PERIOD = 0.02
SINE_PUBLISH_PERIOD = 0.005
SERIAL_NODE = 'serial_interface'
STATE_CONFIGS = {
    'old': {'state_rate': 10.0, 'publish_on_receive': False},
    'rx10': {'state_rate': 10.0, 'publish_on_receive': True},
    'rx25': {'state_rate': 25.0, 'publish_on_receive': True},
    'rx50': {'state_rate': 50.0, 'publish_on_receive': True},
    'rx100': {'state_rate': 100.0, 'publish_on_receive': True},
}
STATE_TIMEOUT = 1.0
TRACK_TIMEOUT = 3.0


def build_plan(base, steps, repeats, hold, settle):
    plan = [(0.0, base[0], base[1], 'start')]
    t = settle
    for joint in (0, 1):
        for _ in range(repeats):
            for step in steps:
                for sign in (1.0, -1.0):
                    target = list(base)
                    target[joint] += sign * step
                    plan.append((t, target[0], target[1], f'q{joint + 1} {sign * step:+.3f}'))
                    t += hold
                    plan.append((t, base[0], base[1], f'q{joint + 1} back'))
                    t += hold
    plan.append((t, base[0], base[1], 'end'))
    return plan


def build_sine_segments(joints, rates, repeats, seed, freqs=(0.5,), configs=None):
    rng = random.Random(seed)
    segments = []
    for rep in range(repeats):
        for joint in joints:
            for freq in sorted(freqs):
                if configs:
                    order = [(rates[0], c) for c in configs]
                else:
                    order = [(r, None) for r in rates]
                rng.shuffle(order)
                for rate, config in order:
                    seg = dict(repeat=rep + 1, joint=joint, rate=rate, freq=freq)
                    if config:
                        seg['config'] = config
                    segments.append(seg)
    return segments


def sine_offset(t, amp, freq, cycles, fade):
    steady = cycles / freq
    total = steady + 2 * fade
    if t <= 0.0 or t >= total:
        return 0.0
    env = 1.0
    if t < fade:
        env = 0.5 - 0.5 * math.cos(math.pi * t / fade)
    elif t > fade + steady:
        env = 0.5 - 0.5 * math.cos(math.pi * (total - t) / fade)
    return env * amp * math.sin(2 * math.pi * freq * t)


class MotorResponse(Node):
    def __init__(self):
        super().__init__('motor_response')
        self.pub = self.create_publisher(CMD, 'des_value', 10)
        self.create_subscription(XYpos, 'robot_state', self.on_state, 50)
        self.create_subscription(CMD, 'board_target', self.on_board, 10)
        self.create_subscription(PoseStamped, '/aruco_detector/pose_stamped', self.on_marker, 50)
        self.create_subscription(Float64MultiArray, 'serial_stats', self.on_stats, 10)
        self.param_client = self.create_client(SetParameters, f'/{SERIAL_NODE}/set_parameters')
        self.marker_rows = []
        self.stats_rows = []
        self.board = None
        self.state = None
        self.state_time = None
        self.rows = []
        self.target = None
        self.label = ''
        self.t0 = None

    def on_board(self, msg):
        self.board = (msg.q1des, msg.q2des)

    def on_marker(self, msg):
        if self.t0 is not None:
            p = msg.pose.position
            stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            self.marker_rows.append([f'{time.monotonic() - self.t0:.4f}', f'{stamp:.6f}', p.x, p.y, p.z, self.label])

    def on_stats(self, msg):
        if self.t0 is not None:
            data = list(msg.data[:10]) + [float('nan')] * (10 - len(msg.data[:10]))
            self.stats_rows.append([f'{time.monotonic() - self.t0:.4f}'] + data + [self.label])

    def set_command_rate(self, rate):
        return self.set_params({'command_rate': float(rate)})

    def set_params(self, values):
        request = SetParameters.Request()
        for name, value in values.items():
            if isinstance(value, bool):
                v = ParameterValue(type=ParameterType.PARAMETER_BOOL, bool_value=value)
            else:
                v = ParameterValue(type=ParameterType.PARAMETER_DOUBLE, double_value=float(value))
            request.parameters.append(Parameter(name=name, value=v))
        future = self.param_client.call_async(request)
        end = time.monotonic() + 3.0
        while not future.done() and time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.01)
        if not future.done():
            return 'no answer'
        bad = [r.reason for r in future.result().results if not r.successful]
        return 'ok' if not bad else '; '.join(bad)

    def on_state(self, msg):
        now = time.monotonic()
        self.state = msg
        self.state_time = now
        if self.t0 is not None:
            self.rows.append([
                f'{now - self.t0:.4f}', msg.qpos1, msg.qpos2, msg.qvel1, msg.qvel2,
                self.target[0], self.target[1], self.label])

    def publish(self, q1, q2):
        msg = CMD()
        msg.q1des = float(q1)
        msg.q2des = float(q2)
        self.pub.publish(msg)


def spin_for(node, seconds):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.005)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['step', 'sine'], default='step')
    parser.add_argument('--steps', type=float, nargs='+', default=[0.05, 0.1, 0.2])
    parser.add_argument('--rates', type=float, nargs='+', default=[10.0, 20.0, 30.0, 50.0],
                        help='sine mode: serial_node command rates to compare (Hz)')
    parser.add_argument('--joints', type=int, nargs='+', default=[1, 2], choices=[1, 2])
    parser.add_argument('--amp', type=float, default=0.3, help='sine amplitude (rad)')
    parser.add_argument('--freq', type=float, default=0.5, help='sine frequency (Hz)')
    parser.add_argument('--freqs', type=float, nargs='+', help='several sine frequencies, slowest first (overrides --freq)')
    parser.add_argument('--cycles', type=int, default=4)
    parser.add_argument('--fade', type=float, default=1.0, help='amplitude fade in and out (s)')
    parser.add_argument('--gap', type=float, default=1.5, help='hold at the base pose between segments (s)')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--restore-rate', type=float, default=50.0, help='command_rate to leave serial_node at')
    parser.add_argument('--state-configs', nargs='+', choices=sorted(STATE_CONFIGS),
                        help='sine mode: compare joint-state settings of serial_node instead of command rates '
                             '(command rate = first --rates value)')
    parser.add_argument('--restore-state', choices=sorted(STATE_CONFIGS), default='rx50')
    parser.add_argument('--repeats', type=int, default=2)
    parser.add_argument('--hold', type=float, default=3.0)
    parser.add_argument('--settle', type=float, default=2.0)
    parser.add_argument('--out-dir', default=data_dir('motor_response'))
    parser.add_argument('--yes', action='store_true')
    args = parser.parse_args()

    rclpy.init()
    node = MotorResponse()
    print('Waiting for /robot_state ...')
    end = time.monotonic() + 5.0
    while node.state is None and time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.05)
    if node.state is None:
        print('No /robot_state within 5 s. Is serial_node running with the same ROS_DOMAIN_ID / ROS_LOCALHOST_ONLY?')
        return 1
    if node.count_publishers('des_value') > 1:
        print('Another node publishes /des_value (keyboard command_node?). Stop it first.')
        return 1

    end = time.monotonic() + 5.0
    while node.board is None and time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.05)
    if node.board is None:
        print('No /board_target report: cannot check for a joint a full turn away. Continuing.')
    else:
        turns = sc.turn_offset((node.state.qpos1, node.state.qpos2), node.board)
        if turns is None or any(turns):
            print(f'The board target ({node.board[0]:+.3f}, {node.board[1]:+.3f}) is not the reported pose '
                  f'({node.state.qpos1:+.3f}, {node.state.qpos2:+.3f}): a joint is a full turn away or still moving. '
                  'Run the bringup launch (homing unwinds it) and try again.')
            return 1

    base = (node.state.qpos1, node.state.qpos2)
    if args.mode == 'sine':
        result = run_sine(node, args, base)
        node.destroy_node()
        rclpy.shutdown()
        return result
    plan = build_plan(base, args.steps, args.repeats, args.hold, args.settle)
    for _, q1, q2, label in plan:
        for value, (lo, hi), name in ((q1, Q_LIMITS[0], 'q1'), (q2, Q_LIMITS[1], 'q2')):
            if not lo <= value <= hi:
                print(f'Target {name}={value:.3f} ({label}) is outside [{lo}, {hi}]. Aborting.')
                return 1

    duration = plan[-1][0]
    print(f'Base q1={base[0]:.4f} q2={base[1]:.4f} rad')
    print(f'Steps {args.steps} rad, +/- each, q1 then q2, {args.repeats} repeats, hold {args.hold} s')
    print(f'{len(plan) - 2} commands, {duration:.0f} s total. Keep the e-stop in reach.')
    if not args.yes and input('Start? [y/N] ').strip().lower() != 'y':
        print('Cancelled.')
        return 0
    spin_for(node, 0.5)
    if time.monotonic() - node.state_time > STATE_TIMEOUT:
        print('/robot_state stopped while waiting for confirmation. Aborting.')
        return 1
    drift = max(abs(node.state.qpos1 - base[0]), abs(node.state.qpos2 - base[1]))
    if drift > 0.01:
        print(f'Robot moved {drift:.3f} rad since the plan was made. Run again.')
        return 1

    stamp = time.strftime('%Y%m%d_%H%M%S')
    os.makedirs(args.out_dir, exist_ok=True)
    prefix = os.path.join(args.out_dir, f'motor_response_{stamp}')
    events = []
    node.target = base
    node.label = 'start'
    node.t0 = time.monotonic()
    index = 0
    last_pub = 0.0
    off_track_since = None
    status = 'completed'
    try:
        while True:
            now = time.monotonic() - node.t0
            while index < len(plan) and plan[index][0] <= now:
                _, q1, q2, label = plan[index]
                node.target = (q1, q2)
                node.label = label
                node.publish(q1, q2)
                last_pub = now
                events.append([f'{now:.4f}', q1, q2, label])
                if label != 'end':
                    print(f'{now:7.2f} s  {label:12s} q1des={q1:+.4f} q2des={q2:+.4f}')
                index += 1
            if index >= len(plan):
                spin_for(node, 1.0)
                break
            if now - last_pub >= PUBLISH_PERIOD:
                node.publish(*node.target)
                last_pub = now
            if time.monotonic() - node.state_time > STATE_TIMEOUT:
                status = 'aborted: /robot_state stopped'
                break
            error = max(abs(node.state.qpos1 - node.target[0]), abs(node.state.qpos2 - node.target[1]))
            limit = 0.05 + 2.0 * max(args.steps)
            if error > limit:
                off_track_since = off_track_since or time.monotonic()
                if time.monotonic() - off_track_since > TRACK_TIMEOUT:
                    status = f'aborted: tracking error {error:.3f} rad > {limit:.3f} for {TRACK_TIMEOUT} s'
                    break
            else:
                off_track_since = None
            rclpy.spin_once(node, timeout_sec=0.002)
    except KeyboardInterrupt:
        status = 'aborted: Ctrl+C'

    if status != 'completed':
        hold = (node.state.qpos1, node.state.qpos2) if 'tracking' in status else base
        for _ in range(10):
            node.publish(*hold)
            spin_for(node, 0.02)
        print(f'{status}. Holding q1={hold[0]:.4f} q2={hold[1]:.4f}.')

    with open(prefix + '_state.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['t', 'qpos1', 'qpos2', 'qvel1', 'qvel2', 'q1des', 'q2des', 'label'])
        writer.writerows(node.rows)
    with open(prefix + '_cmd.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['t', 'q1des', 'q2des', 'label'])
        writer.writerows(events)
    with open(prefix + '_meta.json', 'w') as f:
        json.dump({'base': base, 'steps': args.steps, 'repeats': args.repeats, 'hold': args.hold,
                   'settle': args.settle, 'status': status, 'start': stamp}, f, indent=1)
    print(f'{status}. Saved {prefix}_state.csv, _cmd.csv, _meta.json ({len(node.rows)} state samples)')
    node.destroy_node()
    rclpy.shutdown()
    return 0


def run_sine(node, args, base):
    for joint in args.joints:
        if not -3.0 + args.amp <= base[joint - 1] <= 3.0 - args.amp:
            print(f'q{joint} = {base[joint - 1]:.3f} leaves too little room for +-{args.amp} rad. Run homing first.')
            return 1
    if not node.param_client.wait_for_service(timeout_sec=3.0):
        print(f'No /{SERIAL_NODE}/set_parameters service: is serial_node running?')
        return 1
    freqs = args.freqs or [args.freq]
    if 2 * math.pi * max(freqs) * args.amp > 3.0:
        print(f'Peak speed {2 * math.pi * max(freqs) * args.amp:.2f} rad/s is above 3.0 rad/s. Lower --amp or --freqs.')
        return 1
    segments = build_sine_segments(args.joints, args.rates, args.repeats, args.seed, freqs, args.state_configs)
    seg_time = sum(args.gap + args.cycles / s['freq'] + 2 * args.fade for s in segments) / len(segments)
    print(f'Base q1={base[0]:.4f} q2={base[1]:.4f} rad')
    print(f'Sine {args.amp} rad at {freqs} Hz, {args.cycles} cycles, joints {args.joints}, '
          f'command rates {args.rates} Hz (random order), {args.repeats} repeats')
    print(f'{len(segments)} segments, about {len(segments) * seg_time / 60:.1f} min. Keep the e-stop in reach.')
    print('For a camera measurement keep the marker fixed in view (wall); 848,480,60 gives 60 fps.')
    if not args.yes and input('Start? [y/N] ').strip().lower() != 'y':
        print('Cancelled.')
        return 0

    stamp = time.strftime('%Y%m%d_%H%M%S')
    os.makedirs(args.out_dir, exist_ok=True)
    prefix = os.path.join(args.out_dir, f'motor_response_sine_{stamp}')
    events = []
    node.target = base
    node.label = 'start'
    node.t0 = time.monotonic()
    status = 'completed'
    limit = 0.05 + 2.0 * args.amp
    off_track_since = None
    try:
        for k, seg in enumerate(segments):
            node.label = 'gap'
            values = {'command_rate': seg['rate']}
            if 'config' in seg:
                values.update(STATE_CONFIGS[seg['config']])
            answer = node.set_params(values)
            seg['rate_set'] = answer
            if answer != 'ok':
                status = f'aborted: serial_node refused command_rate {seg["rate"]} ({answer})'
                break
            t_gap = time.monotonic()
            while time.monotonic() - t_gap < args.gap:
                node.publish(*base)
                spin_for(node, SINE_PUBLISH_PERIOD)
            label = f'q{seg["joint"]} {seg.get("config", "")} {seg["rate"]:g}Hz f{seg["freq"]:g} r{seg["repeat"]}'
            node.label = label
            t_start = time.monotonic()
            seg['t_start'] = t_start - node.t0
            events.append([f'{seg["t_start"]:.4f}', base[0], base[1], label])
            print(f'{seg["t_start"]:7.1f} s  segment {k + 1}/{len(segments)}: {label}')
            duration = args.cycles / seg['freq'] + 2 * args.fade
            while True:
                t = time.monotonic() - t_start
                if t >= duration:
                    break
                target = list(base)
                target[seg['joint'] - 1] += sine_offset(t, args.amp, seg['freq'], args.cycles, args.fade)
                node.target = tuple(target)
                node.publish(*target)
                for _ in range(50):
                    rclpy.spin_once(node, timeout_sec=0.0)
                if time.monotonic() - node.state_time > STATE_TIMEOUT:
                    raise RuntimeError('aborted: /robot_state stopped')
                error = max(abs(sc.wrap_angle(node.state.qpos1 - target[0])),
                            abs(sc.wrap_angle(node.state.qpos2 - target[1])))
                if error > limit:
                    off_track_since = off_track_since or time.monotonic()
                    if time.monotonic() - off_track_since > TRACK_TIMEOUT:
                        raise RuntimeError(f'aborted: tracking error {error:.3f} rad > {limit:.3f} rad')
                else:
                    off_track_since = None
                time.sleep(SINE_PUBLISH_PERIOD)
            node.target = base
            seg['t_end'] = time.monotonic() - node.t0
        node.label = 'end'
        node.publish(*base)
        spin_for(node, 1.5)
    except RuntimeError as e:
        status = str(e)
    except KeyboardInterrupt:
        status = 'aborted: Ctrl+C'
    if status != 'completed':
        hold = (node.state.qpos1, node.state.qpos2)
        for _ in range(10):
            node.publish(*hold)
            spin_for(node, 0.02)
        print(f'{status}. Holding q1={hold[0]:.4f} q2={hold[1]:.4f}.')
    restore = {'command_rate': args.restore_rate}
    if args.state_configs:
        restore.update(STATE_CONFIGS[args.restore_state])
    restored = node.set_params(restore)
    print(f'serial_node set back to {restore}: {restored}')

    write_csv(prefix + '_state.csv', ['t', 'qpos1', 'qpos2', 'qvel1', 'qvel2', 'q1des', 'q2des', 'label'], node.rows)
    write_csv(prefix + '_cmd.csv', ['t', 'q1des', 'q2des', 'label'], events)
    write_csv(prefix + '_marker.csv', ['t', 'stamp', 'x', 'y', 'z', 'label'], node.marker_rows)
    write_csv(prefix + '_serial.csv', ['t', 'command_hz', 'write_queue_max', 'state_hz', 'command_rate', 'rtt_median_ms',
                                       'rtt_max_ms', 'duplicate_fraction', 'resyncs', 'state_rate',
                                       'publish_on_receive', 'label'],
              node.stats_rows)
    with open(prefix + '_meta.json', 'w') as f:
        json.dump({'mode': 'sine', 'base': base, 'amp': args.amp, 'freq': freqs[0], 'freqs': freqs, 'cycles': args.cycles,
                   'fade': args.fade, 'gap': args.gap, 'rates': args.rates, 'joints': args.joints,
                   'repeats': args.repeats, 'seed': args.seed, 'state_configs': args.state_configs,
                   'segments': segments, 'status': status,
                   'start': stamp}, f, indent=1)
    print(f'{status}. Saved {prefix}_state.csv, _cmd.csv, _marker.csv, _serial.csv, _meta.json '
          f'({len(node.rows)} state samples, {len(node.marker_rows)} marker samples)')
    return 0 if status == 'completed' else 1


def write_csv(path, header, rows):
    with open(path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


if __name__ == '__main__':
    sys.exit(main())
