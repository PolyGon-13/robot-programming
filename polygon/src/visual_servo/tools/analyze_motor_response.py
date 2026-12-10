#!/usr/bin/env python3
import argparse
import csv
import json
import math
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

MOVE_COUNTS = 3
COUNT = 2 * np.pi / 16384


def load(prefix):
    with open(prefix + '_state.csv') as f:
        rows = list(csv.DictReader(f))
    state = {k: np.array([float(r[k]) for r in rows]) for k in ('t', 'qpos1', 'qpos2', 'qvel1', 'qvel2')}
    with open(prefix + '_cmd.csv') as f:
        cmds = [dict(t=float(r['t']), q=(float(r['q1des']), float(r['q2des'])), label=r['label'])
                for r in csv.DictReader(f)]
    with open(prefix + '_meta.json') as f:
        meta = json.load(f)
    return state, cmds, meta


def crossing(t, y, level):
    idx = np.where(y >= level)[0]
    if not idx.size:
        return np.nan
    i = idx[0]
    if i == 0 or y[i] == y[i - 1]:
        return t[i]
    return t[i - 1] + (level - y[i - 1]) / (y[i] - y[i - 1]) * (t[i] - t[i - 1])


def fit_fopdt(t, y):
    best = (np.inf, np.nan, np.nan)
    for dead in np.arange(0.0, 0.6, 0.01):
        for tau in np.arange(0.05, 1.5, 0.01):
            model = np.where(t > dead, 1.0 - np.exp(-(t - dead) / tau), 0.0)
            err = np.sum((model - y) ** 2)
            if err < best[0]:
                best = (err, dead, tau)
    return best[1], best[2]


def analyse(state, cmds):
    results = []
    for k in range(1, len(cmds) - 1):
        prev, cmd, nxt = cmds[k - 1], cmds[k], cmds[k + 1]
        joint = 0 if (cmd['q'][0] != prev['q'][0]) else 1
        q0, qf = prev['q'][joint], cmd['q'][joint]
        delta = qf - q0
        if abs(delta) < 1e-9:
            continue
        m = (state['t'] >= cmd['t'] - 0.3) & (state['t'] < nxt['t'])
        t = state['t'][m] - cmd['t']
        q = state['qpos%d' % (joint + 1)][m]
        other = state['qpos%d' % (2 - joint)][m]
        qv = state['qvel%d' % (joint + 1)][m]
        before = t < 0
        after = ~before
        if not before.any() or not after.any():
            continue
        q_start = q[before][-1]
        other_start = other[before][-1]
        span = qf - q_start
        y = (q - q_start) / span
        moved = np.abs(q - q_start) > max(MOVE_COUNTS * COUNT, 0.05 * abs(span))
        idx = np.where(after & moved)[0]
        t_move = t[idx[0]] if idx.size else np.nan
        t10 = crossing(t[after], y[after], 0.1)
        t90 = crossing(t[after], y[after], 0.9)
        band = max(0.05 * abs(span), 0.005)
        outside = np.where(after & (np.abs(q - qf) > band))[0]
        t_settle = t[outside[-1] + 1] if outside.size and outside[-1] + 1 < len(t) else (0.0 if not outside.size else np.nan)
        tail = after & (t >= t[-1] - 0.5)
        dead, tau = fit_fopdt(t[after], y[after])
        results.append(dict(
            label=cmd['label'], joint=joint + 1, delta=delta,
            t_move=t_move, t10=t10, t90=t90, rise=t90 - t10, settle=t_settle,
            overshoot=max(0.0, (y[after].max() - 1.0) * 100.0),
            shortfall=float(np.mean((qf - q[tail]) * np.sign(span))) if tail.any() else np.nan,
            vpeak=float(np.max(np.abs(qv[after]))),
            coupling=float(np.max(np.abs(other[after] - other_start))),
            dead=dead, tau=tau,
            t=t, y=y))
    return results


def summarise(results):
    groups = {}
    for r in results:
        groups.setdefault((r['joint'], round(abs(r['delta']), 4)), []).append(r)
    lines = ['| joint | step (rad) | n | first move (ms) | 10-90 rise (ms) | settle 5% (ms) | overshoot (%) '
             '| shortfall (mrad) | peak vel (rad/s) | other joint dev (mrad) | fit dead time (ms) | fit tau (ms) |',
             '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for (joint, step), rs in sorted(groups.items()):
        def ms(key):
            v = np.array([r[key] for r in rs]) * 1e3
            return f'{np.nanmean(v):.0f} ± {np.nanstd(v):.0f}'
        def val(key, scale=1.0, fmt='{:.1f}'):
            v = np.array([r[key] for r in rs]) * scale
            return (fmt + ' ± ' + fmt).format(np.nanmean(v), np.nanstd(v))
        lines.append(f'| q{joint} | {step:.3f} | {len(rs)} | {ms("t_move")} | {ms("rise")} | {ms("settle")} | '
                     f'{val("overshoot")} | {val("shortfall", 1e3)} | {val("vpeak", 1.0, "{:.2f}")} | {val("coupling", 1e3)} | '
                     f'{ms("dead")} | {ms("tau")} |')
    return '\n'.join(lines)


def plot(state, cmds, results, prefix):
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    for j, ax in enumerate(axes):
        tc = [c['t'] for c in cmds]
        qc = [c['q'][j] for c in cmds]
        ax.step(tc, qc, where='post', color='0.6', label='command')
        ax.plot(state['t'], state['qpos%d' % (j + 1)], '.-', ms=3, lw=1, label='measured')
        ax.set_ylabel(f'q{j + 1} (rad)')
        ax.grid(alpha=0.3)
        ax.legend(loc='upper right')
    axes[-1].set_xlabel('time (s)')
    fig.tight_layout()
    fig.savefig(prefix + '_timeseries.png', dpi=130)
    plt.close(fig)

    steps = sorted({round(abs(r['delta']), 4) for r in results})
    fig, axes = plt.subplots(2, len(steps), figsize=(4 * len(steps), 6), sharey=True, squeeze=False)
    for j in range(2):
        for s, step in enumerate(steps):
            ax = axes[j][s]
            for r in results:
                if r['joint'] == j + 1 and round(abs(r['delta']), 4) == step:
                    ax.plot(r['t'], r['y'], '.-', ms=3, lw=1, alpha=0.7)
            ax.axhline(1.0, color='k', lw=0.8)
            ax.axvline(0.0, color='k', lw=0.8)
            ax.set_xlim(-0.3, 2.0)
            ax.set_title(f'q{j + 1} step {step:.3f} rad')
            ax.grid(alpha=0.3)
            if s == 0:
                ax.set_ylabel('normalised response')
            if j == 1:
                ax.set_xlabel('time since command (s)')
    fig.tight_layout()
    fig.savefig(prefix + '_steps.png', dpi=130)
    plt.close(fig)


def read_csv(path, keys):
    if not os.path.exists(path):
        return {k: np.array([]) for k in keys}, []
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r.get(k) or 'nan') for r in rows]) for k in keys}, [r['label'] for r in rows]


def harmonic_fit(tau, y, omega, harmonics=3):
    cols = [np.ones_like(tau), tau - tau.mean()]
    for h in range(1, harmonics + 1):
        cols += [np.sin(h * omega * tau), np.cos(h * omega * tau)]
    a = np.column_stack(cols)
    coef, *_ = np.linalg.lstsq(a, y, rcond=None)
    resid = y - a @ coef
    return coef, resid


def first_harmonic(coef, omega, amp):
    s1, c1 = coef[2], coef[3]
    phase = math.atan2(c1, s1)
    return math.hypot(s1, c1) / amp, -phase / omega


def analyse_sine(prefix, meta):
    state = load(prefix)[0]
    marker, _ = read_csv(prefix + '_marker.csv', ('t', 'stamp', 'x', 'y', 'z'))
    if marker['t'].size:
        marker['t'] = marker['stamp'] + np.median(marker['t'] - marker['stamp'])
    serial, _ = read_csv(prefix + '_serial.csv', ('t', 'command_hz', 'write_queue_max', 'state_hz', 'rtt_median_ms',
                                                   'duplicate_fraction', 'resyncs'))
    bearing = np.arctan2(marker['x'], marker['z']) if marker['t'].size else np.array([])
    results = []
    for seg in meta['segments']:
        if 't_start' not in seg or 't_end' not in seg:
            continue
        freq = seg.get('freq', meta['freq'])
        omega = 2 * math.pi * freq
        t1 = seg['t_start'] + meta['fade'] + meta['cycles'] / freq
        t0 = seg['t_start'] + meta['fade'] + min(1.0, meta['cycles'] - 2) / freq
        j = seg['joint']
        r = dict(seg)
        r['freq'] = freq
        m = (state['t'] >= t0) & (state['t'] <= t1)
        tau = state['t'][m] - seg['t_start']
        if tau.size > 10:
            coef, resid = harmonic_fit(tau, state[f'qpos{j}'][m], omega)
            r['gain'], r['delay'] = first_harmonic(coef, omega, meta['amp'])
            r['q_resid'] = float(np.sqrt(np.mean(resid ** 2)))
            _, vres = harmonic_fit(tau, state[f'qvel{j}'][m], omega)
            r['v_resid'] = float(np.sqrt(np.mean(vres ** 2)))
            r['state_hz'] = (tau.size - 1) / (tau[-1] - tau[0])
            qs = state[f'qpos{j}'][m]
            r['dup'] = float(np.mean(np.diff(qs) == 0.0))
        mm = (marker['t'] >= t0) & (marker['t'] <= t1)
        r['marker_n'] = int(mm.sum())
        if mm.sum() > 20:
            tau_m = marker['t'][mm] - seg['t_start']
            coef_m, res_m = harmonic_fit(tau_m, bearing[mm], omega)
            r['m_resid'] = float(np.sqrt(np.mean(res_m ** 2)))
            options = [first_harmonic(c, omega, 1.0)[1] for c in (coef_m, -coef_m)]
            period = 2 * math.pi / omega
            options = [(d + period / 2) % period - period / 2 for d in options]
            ref = r.get('delay', 0.3)
            r['m_delay'] = min(options, key=lambda d: abs(d - ref))
            if 'delay' in r:
                r['state_lag'] = r['delay'] - r['m_delay']
            r['marker_hz'] = (tau_m.size - 1) / (tau_m[-1] - tau_m[0])
            r['m_tau'], r['m_res'] = tau_m, res_m
        ms = (serial['t'] >= t0) & (serial['t'] <= t1 + 2.0)
        if ms.any():
            r['command_hz'] = float(np.mean(serial['command_hz'][ms]))
            r['queue_max'] = float(np.max(serial['write_queue_max'][ms]))
            rtt, res = serial['rtt_median_ms'][ms], serial['resyncs'][ms]
            if np.isfinite(rtt).any():
                r['rtt'] = float(np.nanmean(rtt)) * 1e-3
            if np.isfinite(res).any():
                r['resyncs'] = float(np.nanmax(res) - np.nanmin(res))
        results.append(r)
    return results


def summarise_sine(results):
    keys = [('command_hz', 1.0, '{:.1f}'), ('queue_max', 1.0, '{:.0f}'), ('state_hz', 1.0, '{:.1f}'),
            ('dup', 100.0, '{:.0f}'), ('rtt', 1e3, '{:.1f}'), ('resyncs', 1.0, '{:.0f}'), ('delay', 1e3, '{:.0f}'),
            ('m_delay', 1e3, '{:.0f}'), ('state_lag', 1e3, '{:.0f}'),
            ('gain', 1.0, '{:.3f}'), ('q_resid', 1e3, '{:.2f}'), ('v_resid', 1.0, '{:.3f}'),
            ('m_resid', 1e3, '{:.2f}'), ('marker_hz', 1.0, '{:.0f}')]
    lines = ['| joint | setting | sine (Hz) | n | sent commands/s | write queue max (bytes) | state rate (Hz) '
             '| repeated states (%) | reply time (ms) | resyncs | joint delay (ms) | camera delay (ms) '
             '| state lag = joint - camera (ms) | gain '
             '| joint residual (mrad) | velocity residual (rad/s) | camera bearing residual (mrad) | camera rate (Hz) |',
             '|---' * 18 + '|']
    groups = {}
    for r in results:
        groups.setdefault((r['joint'], r.get('config') or f"{r['rate']:g} Hz", r.get('freq', 0.0)), []).append(r)
    for (joint, rate, freq), rs in sorted(groups.items()):
        cells = []
        for key, scale, fmt in keys:
            v = np.array([r.get(key, np.nan) for r in rs], dtype=float) * scale
            v = v[np.isfinite(v)]
            cells.append('-' if not v.size else (fmt + ' ± ' + fmt).format(v.mean(), v.std()))
        lines.append(f'| q{joint} | {rate} | {freq:g} | {len(rs)} | ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines)


def plot_sine(results, prefix):
    joints = sorted({r['joint'] for r in results})
    rates = sorted({r['rate'] for r in results})
    fig, axes = plt.subplots(len(joints), 2, figsize=(12, 4 * len(joints)), squeeze=False)
    for i, joint in enumerate(joints):
        for k, (key, name) in enumerate((('q_resid', 'joint residual (mrad)'),
                                         ('m_resid', 'camera bearing residual (mrad)'))):
            ax = axes[i][k]
            for r in results:
                if r['joint'] == joint and key in r:
                    ax.plot(r['rate'], r[key] * 1e3, 'o', color='C0', alpha=0.7)
            means = [np.mean([r[key] for r in results if r['joint'] == joint and r['rate'] == rate and key in r] or
                             [np.nan]) * 1e3 for rate in rates]
            ax.plot(rates, means, '-', color='C1')
            ax.set_xlabel('serial_node command rate (Hz)')
            ax.set_ylabel(name)
            ax.set_title(f'q{joint} sine')
            ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(prefix + '_rates.png', dpi=130)
    plt.close(fig)
    fig, axes = plt.subplots(len(joints), 1, figsize=(12, 3.5 * len(joints)), squeeze=False)
    for i, joint in enumerate(joints):
        ax = axes[i][0]
        for n, rate in enumerate(rates):
            first = [r for r in results if r['joint'] == joint and r['rate'] == rate and 'm_res' in r]
            if first:
                r = first[0]
                ax.plot(r['m_tau'], r['m_res'] * 1e3 + 4 * n, lw=1, label=f'{rate:g} Hz')
        ax.set_xlabel('time in segment (s)')
        ax.set_ylabel('camera bearing residual (mrad, offset per rate)')
        ax.set_title(f'q{joint}: motion left after removing the smooth sine')
        ax.grid(alpha=0.3)
        ax.legend(loc='upper right')
    fig.tight_layout()
    fig.savefig(prefix + '_residuals.png', dpi=130)
    plt.close(fig)


def main_sine(prefix, meta):
    results = analyse_sine(prefix, meta)
    table = summarise_sine(results)
    report = [f'# Motor response, sine sweep {os.path.basename(prefix)}', '',
              f'status: {meta["status"]}; base q = ({meta["base"][0]:.4f}, {meta["base"][1]:.4f}); sine '
              f'{meta["amp"]} rad at {meta["freq"]} Hz, {meta["cycles"]} cycles per segment, rates in random order '
              f'(seed {meta["seed"]}), {meta["repeats"]} repeats', '',
              'Each segment: the steady cycles after the first one (start-up transient) are fitted with offset + drift + 3 harmonics of the sine. '
              'residual = what is left = jerky, stepwise or stick-slip motion (lower = smoother). '
              'delay and gain come from the first harmonic (joint angle vs command). camera bearing = '
              'atan2(x, z) of the fixed marker; its residual measures the smoothness the camera sees. '
              'sent commands/s and write queue come from /serial_stats.', '',
              table]
    with open(prefix + '_report.md', 'w') as f:
        f.write('\n'.join(report) + '\n')
    plot_sine(results, prefix)
    print('\n'.join(report))
    print(f'\nSaved {prefix}_report.md, _rates.png, _residuals.png')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('prefix', help='path prefix, e.g. data/motor_response/motor_response_20261130_120000')
    args = parser.parse_args()
    state, cmds, meta = load(args.prefix)
    if meta.get('mode') == 'sine':
        main_sine(args.prefix, meta)
        return
    dt = np.diff(state['t'])
    results = analyse(state, cmds)
    table = summarise(results)
    report = [f'# Motor response {os.path.basename(args.prefix)}', '',
              f'status: {meta["status"]}; base q = ({meta["base"][0]:.4f}, {meta["base"][1]:.4f}); '
              f'{len(state["t"])} samples, {1 / np.median(dt):.1f} Hz median, max gap {dt.max() * 1e3:.0f} ms', '',
              'Times are from the command publish to the /robot_state receive time; they include the serial_node '
              'timer (0-100 ms), the 9600 baud link, the firmware and the feedback period (about +-50 ms). '
              'Response normalised from the measured start; shortfall > 0 = stopped short of the target; '
              'fit = first order plus dead time, y = 1 - exp(-(t - dead) / tau).', '',
              table]
    with open(args.prefix + '_report.md', 'w') as f:
        f.write('\n'.join(report) + '\n')
    plot(state, cmds, results, args.prefix)
    print('\n'.join(report))
    print(f'\nSaved {args.prefix}_report.md, _timeseries.png, _steps.png')


if __name__ == '__main__':
    main()
