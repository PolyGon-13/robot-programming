#!/usr/bin/env python3
import argparse
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from visual_servo import servo_core as sc

DEBUG_FIELDS = ['e_theta', 'e_d', 'e_psi', 'm0', 'm1', 'q_ik0', 'q_ik1', 'q_cmd0', 'q_cmd1', 'q_now0', 'q_now1', 'held',
                'reachable', 'inside_limits', 'mode', 'd_target', 'seen', 'lost', 'target0', 'target1', 'q_ref0', 'q_ref1']
MODES = ['track', 'distance_limited', 'joint_limited', 'hold']
CMD_ACCEL_LIMIT = 1.5 * sc.A_MAX
MEAS_ACCEL_LIMIT = 40.0
CONTEXT_S = 0.25


def read_bag(path):
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message
    reader = rosbag2_py.SequentialReader()
    storage = 'mcap' if any(f.endswith('.mcap') for f in os.listdir(path)) else 'sqlite3'
    reader.open(rosbag2_py.StorageOptions(uri=path, storage_id=storage),
                rosbag2_py.ConverterOptions(input_serialization_format='cdr', output_serialization_format='cdr'))
    types = {t.name: get_message(t.type) for t in reader.get_all_topics_and_types()}
    out = {'state': [], 'cmd': [], 'debug': [], 'marker': [], 'log': []}
    while reader.has_next():
        topic, data, t = reader.read_next()
        t = t * 1e-9
        if topic not in types:
            continue
        m = deserialize_message(data, types[topic])
        if topic == '/robot_state':
            out['state'].append((t, m.qpos1, m.qpos2, m.qvel1, m.qvel2))
        elif topic == '/des_value':
            out['cmd'].append((t, m.q1des, m.q2des))
        elif topic == '/visual_servo/debug':
            out['debug'].append([t] + list(m.data[:len(DEBUG_FIELDS)]))
        elif topic == '/aruco_detector/pose_stamped':
            stamp = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
            out['marker'].append((t, stamp, m.pose.position.x, m.pose.position.y, m.pose.position.z))
        elif topic == '/rosout' and m.name in ('visual_servo', 'home'):
            out['log'].append((t, m.name, m.msg))
    arr = {k: np.array(v, dtype=float) for k, v in out.items() if k != 'log' and v}
    arr['log'] = out['log']
    return arr


def derivative(t, y):
    if len(t) < 3:
        return np.zeros_like(y)
    return np.gradient(y, t)


def sparc(v, fs, fc=10.0, amp_th=0.05, pad=4):
    v = np.asarray(v, dtype=float)
    if v.size < 8 or np.max(np.abs(v)) < 1e-3:
        return float('nan')
    n = int(2 ** (np.ceil(np.log2(len(v))) + pad))
    f = np.arange(0, fs, fs / n)
    mag = np.abs(np.fft.fft(v, n))
    mag = mag / mag.max()
    sel = f <= fc
    f, mag = f[sel], mag[sel]
    above = np.nonzero(mag >= amp_th)[0]
    if not above.size:
        return float('nan')
    f, mag = f[:above[-1] + 1], mag[:above[-1] + 1]
    df = np.diff(f) / (f[-1] - f[0] if f[-1] > f[0] else 1.0)
    return float(-np.sum(np.sqrt(df ** 2 + np.diff(mag) ** 2)))


def windows(t, length=4.0):
    if not len(t):
        return []
    edges = np.arange(t[0], t[-1], length)
    return [(a, a + length) for a in edges if a + length <= t[-1] + 1e-9]


def find_events(t, acc, jerk, limit, joint, source):
    events = []
    hits = np.nonzero(np.abs(acc) > limit)[0]
    last = -1e9
    for i in hits:
        if t[i] - last < 0.1:
            continue
        last = t[i]
        kind = 'velocity jump (kink)'
        events.append(dict(t=float(t[i]), joint=joint, source=source, kind=kind, acc=float(acc[i]), jerk=float(jerk[i])))
    return events


def context(ev, data, t0):
    notes = []
    for t, name, text in data['log']:
        if abs(t - ev['t'] - t0) < CONTEXT_S:
            notes.append(text.split('.')[0])
    if 'debug' in data:
        d = data['debug']
        i = np.argmin(np.abs(d[:, 0] - (ev['t'] + t0)))
        j0, j1 = max(0, i - 8), min(len(d) - 1, i + 8)
        if np.any(np.diff(d[j0:j1 + 1, 1 + DEBUG_FIELDS.index('seen')]) != 0):
            notes.append('marker seen/unseen switch')
        if np.any(np.diff(d[j0:j1 + 1, 1 + DEBUG_FIELDS.index('mode')]) != 0):
            notes.append('mode switch')
        if np.any(np.diff(d[j0:j1 + 1, 1 + DEBUG_FIELDS.index('lost')]) != 0):
            notes.append('lost/found switch')
    return '; '.join(dict.fromkeys(notes)) or '-'


def main():
    parser = argparse.ArgumentParser(description='Plot joint motion of a visual servo run and score its smoothness.')
    parser.add_argument('bag', help='rosbag2 folder recorded by bringup record:=true')
    parser.add_argument('--start', type=float, default=0.0, help='seconds from the bag start to begin')
    parser.add_argument('--end', type=float, default=None, help='seconds from the bag start to stop')
    args = parser.parse_args()
    data = read_bag(args.bag)
    if 'state' not in data:
        print('No /robot_state in the bag.')
        return 1
    t0 = min(data[k][0, 0] for k in ('state', 'cmd', 'debug') if k in data)
    t_end = args.end if args.end is not None else float('inf')

    def cut(a, col=0):
        t = a[:, col] - t0
        return a[(t >= args.start) & (t <= t_end)]

    st = cut(data['state'])
    ts = st[:, 0] - t0
    q = np.unwrap(st[:, 1:3], axis=0)
    qv = st[:, 3:5]
    have_debug = 'debug' in data and len(cut(data['debug'])) > 5
    if have_debug:
        db = cut(data['debug'])
        td = db[:, 0] - t0
        col = {name: db[:, 1 + i] for i, name in enumerate(DEBUG_FIELDS)}
        qc = np.unwrap(np.column_stack([col['q_cmd0'], col['q_cmd1']]), axis=0)
        qr = np.unwrap(np.column_stack([col['q_ref0'], col['q_ref1']]), axis=0)
        qik = np.column_stack([col['q_ik0'], col['q_ik1']])
    elif 'cmd' in data:
        cm = cut(data['cmd'])
        td = cm[:, 0] - t0
        qc = np.unwrap(cm[:, 1:3], axis=0)
        qr = qik = None
        col = None
    else:
        print('No /visual_servo/debug or /des_value in the bag.')
        return 1

    out_dir = args.bag.rstrip('/') + '_plots'
    os.makedirs(out_dir, exist_ok=True)
    rows, events = [], []
    fig, axes = plt.subplots(4, 2, figsize=(15, 12), sharex=True)
    for j in range(2):
        vc = derivative(td, qc[:, j])
        ac = derivative(td, vc)
        jc = derivative(td, ac)
        am = derivative(ts, qv[:, j])
        jm = derivative(ts, am)
        ev_c = find_events(td, ac, jc, CMD_ACCEL_LIMIT, j + 1, 'command')
        ev_m = find_events(ts, am, jm, MEAS_ACCEL_LIMIT, j + 1, 'measured')
        events += ev_c + ev_m
        fs_c = 1.0 / np.median(np.diff(td)) if len(td) > 2 else float('nan')
        fs_m = 1.0 / np.median(np.diff(ts)) if len(ts) > 2 else float('nan')
        sp_c = [sparc(vc[(td >= a) & (td < b)], fs_c) for a, b in windows(td)]
        sp_m = [sparc(qv[(ts >= a) & (ts < b), j], fs_m) for a, b in windows(ts)]
        rows.append(dict(joint=j + 1, rms_acc_c=float(np.sqrt(np.mean(ac ** 2))), rms_jerk_c=float(np.sqrt(np.mean(jc ** 2))),
                         rms_acc_m=float(np.sqrt(np.mean(am ** 2))), rms_jerk_m=float(np.sqrt(np.mean(jm ** 2))),
                         sparc_c=float(np.nanmean(sp_c)) if sp_c else float('nan'),
                         sparc_m=float(np.nanmean(sp_m)) if sp_m else float('nan'),
                         events_c=len(ev_c), events_m=len(ev_m), vmax_m=float(np.max(np.abs(qv[:, j])))))
        ax = axes[0][j]
        ax.plot(ts, q[:, j], color='C0', lw=1.2, label='measured')
        ax.plot(td, qc[:, j], color='C1', lw=1.0, label='command (sent)')
        if qr is not None:
            ax.plot(td, qr[:, j], color='C2', lw=0.8, ls='--', label='reference')
            ax.plot(td, qik[:, j], color='0.6', lw=0.6, ls=':', label='IK target')
        ax.set_ylabel(f'q{j + 1} (rad)')
        ax.legend(loc='upper right', fontsize=8)
        ax = axes[1][j]
        ax.plot(ts, qv[:, j], color='C0', lw=1.0, label='measured (firmware)')
        ax.plot(td, vc, color='C1', lw=0.8, label='command')
        ax.set_ylabel(f'q{j + 1} velocity (rad/s)')
        ax.legend(loc='upper right', fontsize=8)
        ax = axes[2][j]
        ax.plot(ts, am, color='C0', lw=0.8, label='measured')
        ax.plot(td, ac, color='C1', lw=0.8, label='command')
        ax.axhline(CMD_ACCEL_LIMIT, color='C1', ls=':', lw=0.8)
        ax.axhline(-CMD_ACCEL_LIMIT, color='C1', ls=':', lw=0.8)
        ax.set_ylabel(f'q{j + 1} accel (rad/s²)')
        ax.legend(loc='upper right', fontsize=8)
        ax = axes[3][j]
        ax.plot(td, jc, color='C1', lw=0.8, label='command jerk')
        ax.set_ylabel(f'q{j + 1} jerk (rad/s³)')
        ax.legend(loc='upper right', fontsize=8)
        for ev in ev_c + ev_m:
            for r in range(4):
                axes[r][j].axvline(ev['t'], color='red' if ev['source'] == 'command' else 'purple', lw=0.6, alpha=0.6)
    for ax in axes.ravel():
        ax.grid(alpha=0.3)
    axes[3][0].set_xlabel('time (s)')
    axes[3][1].set_xlabel('time (s)')
    fig.suptitle('Joint motion (red lines: command spikes, purple: measured spikes)')
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'joints.png'), dpi=120)
    plt.close(fig)

    track_lines = []
    if have_debug:
        seen = col['seen'] > 0.5
        lost = col['lost'] > 0.5
        e_th = np.degrees(col['e_theta'])
        e_d = col['e_d'] * 1e3
        fig, axes = plt.subplots(3, 1, figsize=(15, 8), sharex=True)
        axes[0].plot(td, e_th, lw=1.0)
        axes[0].set_ylabel('bearing error (deg)')
        axes[1].plot(td, e_d, lw=1.0, color='C1')
        axes[1].set_ylabel('distance error (mm)')
        axes[2].plot(td, seen.astype(float), lw=1.0, label='marker seen this tick')
        axes[2].plot(td, col['mode'] / 3.0 + 1.2, lw=1.0, label='mode (track, distance, joint, hold)')
        axes[2].plot(td, lost.astype(float) * 0.5, lw=1.0, label='lost (coasting over)')
        axes[2].legend(loc='upper right', fontsize=8)
        for ax in axes:
            ax.grid(alpha=0.3)
            for ev in events:
                ax.axvline(ev['t'], color='red' if ev['source'] == 'command' else 'purple', lw=0.5, alpha=0.5)
        axes[2].set_xlabel('time (s)')
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, 'tracking.png'), dpi=120)
        plt.close(fig)
        ok = np.isfinite(e_th) & seen
        track_lines = [f'Marker seen on {100 * np.mean(seen):.0f} % of control ticks; lost (coast over) '
                       f'{100 * np.mean(lost):.0f} %; mode track {100 * np.mean(col["mode"] == 0):.0f} %.',
                       f'Bearing error RMS {np.sqrt(np.nanmean(e_th[ok] ** 2)):.2f} deg (95 % below '
                       f'{np.nanpercentile(np.abs(e_th[ok]), 95):.2f}); distance error RMS '
                       f'{np.sqrt(np.nanmean(e_d[ok] ** 2)):.1f} mm (95 % below {np.nanpercentile(np.abs(e_d[ok]), 95):.1f}).'
                       if ok.any() else 'No marker frames.']

    lines = [f'# Servo run {os.path.basename(args.bag.rstrip("/"))}', '',
             f'{ts[-1] - ts[0]:.1f} s, joint state {1 / np.median(np.diff(ts)):.0f} Hz, control '
             f'{1 / np.median(np.diff(td)):.0f} Hz.', ''] + track_lines + ['',
             '| joint | RMS accel cmd / meas (rad/s²) | RMS jerk cmd / meas (rad/s³) | SPARC cmd / meas | kinks cmd / meas | '
             'peak speed (rad/s) |', '|---|---|---|---|---|---|']
    for r in rows:
        lines.append(f'| q{r["joint"]} | {r["rms_acc_c"]:.2f} / {r["rms_acc_m"]:.2f} | {r["rms_jerk_c"]:.0f} / {r["rms_jerk_m"]:.0f} | '
                     f'{r["sparc_c"]:.2f} / {r["sparc_m"]:.2f} | {r["events_c"]} / {r["events_m"]} | {r["vmax_m"]:.2f} |')
    lines += ['', 'SPARC = spectral arc length of the velocity in 4 s windows (closer to 0 = smoother; about -1.6 for one '
              'smooth movement, below -3 is jerky). Kinks: command acceleration above '
              f'{CMD_ACCEL_LIMIT:.0f} rad/s² (1.5 x A_MAX: the velocity jumps between two ticks); measured acceleration '
              f'above {MEAS_ACCEL_LIMIT:.0f} rad/s².', '',
              '| time (s) | joint | source | kind | accel (rad/s²) | jerk (rad/s³) | context (±0.25 s) |',
              '|---|---|---|---|---|---|---|']
    for ev in sorted(events, key=lambda e: e['t']):
        lines.append(f'| {ev["t"]:.2f} | q{ev["joint"]} | {ev["source"]} | {ev["kind"]} | {ev["acc"]:+.1f} | {ev["jerk"]:+.0f} | '
                     f'{context(ev, data, t0)} |')
    report = '\n'.join(lines)
    with open(os.path.join(out_dir, 'report.md'), 'w') as f:
        f.write(report + '\n')
    print(report)
    print(f'\nSaved {out_dir}/joints.png, tracking.png, report.md')
    return 0


if __name__ == '__main__':
    sys.exit(main())
