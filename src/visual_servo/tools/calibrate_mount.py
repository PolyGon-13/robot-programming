#!/usr/bin/env python3
import argparse
import json
import math
import os
import sys
import time

import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from visual_servo import servo_core as sc
from visual_servo.paths import data_dir

FOCAL_PX = 430.2
SIGMA_PX = 0.3
SIGMA_RANGE = 0.002
SIGMA_RANGE_AT = 0.25
NAMES = ['cam_back_x', 'cam_center_y', 'cam_yaw', 'cam_pitch', 'cam_roll']
NOMINAL = [sc.CAM_BACK_X, sc.CAM_CENTER_Y, sc.CAM_YAW, 0.0, 0.0]


def mount_of(params, cam_bottom_z):
    back_x, center_y, yaw, pitch, roll = params
    return sc.mount_transform(center_y, cam_bottom_z, back_x, yaw, pitch, roll)


def predict(params, cam_bottom_z, q, marker_base):
    cam = sc.camera_transform(q, mount_of(params, cam_bottom_z))
    return (np.linalg.inv(cam) @ np.append(marker_base, 1.0))[:3]


def weight(p):
    z = max(float(p[2]), 0.05)
    r = p / np.linalg.norm(p)
    sigma_t = SIGMA_PX * z / FOCAL_PX
    sigma_d = SIGMA_RANGE * (z / SIGMA_RANGE_AT) ** 2
    return (np.eye(3) - np.outer(r, r)) / sigma_t + np.outer(r, r) / sigma_d


def unpack(x, tilt, n_places):
    mount = list(x[:3]) + (list(x[3:5]) if tilt else [0.0, 0.0])
    markers = np.asarray(x[5 if tilt else 3:]).reshape(n_places, 3)
    return mount, markers


def residuals(x, samples, places, tilt, cam_bottom_z, weighted=True):
    mount, markers = unpack(x, tilt, len(places))
    out = []
    for s in samples:
        p = np.asarray(s['p'])
        e = p - predict(mount, cam_bottom_z, s['q'], markers[places.index(s['placement'])])
        out.append(weight(p) @ e if weighted else e)
    return np.concatenate(out)


def fit(samples, tilt=True, cam_bottom_z=sc.CAM_BOTTOM_Z, start=None):
    places = sorted({s['placement'] for s in samples})
    mount0 = list(NOMINAL if start is None else start)
    guess = []
    for k in places:
        pts = [(sc.camera_transform(s['q'], mount_of(mount0, cam_bottom_z)) @ np.append(s['p'], 1.0))[:3]
               for s in samples if s['placement'] == k]
        guess.append(np.median(pts, axis=0))
    x0 = np.concatenate([mount0[:5 if tilt else 3], np.concatenate(guess)])
    sol = least_squares(residuals, x0, args=(samples, places, tilt, cam_bottom_z), method='lm')
    mount, markers = unpack(sol.x, tilt, len(places))
    dof = max(1, sol.fun.size - sol.x.size)
    chi2 = float(sol.fun @ sol.fun) / dof
    cov = np.linalg.pinv(sol.jac.T @ sol.jac) * max(chi2, 1.0)
    sigma = np.sqrt(np.diag(cov))[:5 if tilt else 3]
    raw = residuals(sol.x, samples, places, tilt, cam_bottom_z, weighted=False).reshape(-1, 3)
    along, across = [], []
    for s, e in zip(samples, raw):
        r = np.asarray(s['p']) / np.linalg.norm(s['p'])
        along.append(float(e @ r))
        across.append(float(np.linalg.norm(e - (e @ r) * r)))
    return dict(mount=mount, sigma=list(sigma) + [0.0] * (5 - len(sigma)), markers=markers, places=places,
                chi2=chi2, rms_along=float(np.sqrt(np.mean(np.square(along)))),
                rms_across=float(np.sqrt(np.mean(np.square(across)))), along=along, across=across)


def planar_residuals(x, samples, places, start, cam_bottom_z):
    mount = [x[0], x[1], x[2], start[3], start[4]]
    markers = np.asarray(x[3:]).reshape(len(places), 2)
    out = []
    for s in samples:
        b = (sc.camera_transform(s['q'], mount_of(mount, cam_bottom_z)) @ np.append(s['p'], 1.0))[:2]
        out.append(b - markers[places.index(s['placement'])])
    return np.concatenate(out)


def fit_planar(samples, cam_bottom_z=sc.CAM_BOTTOM_Z, start=None):
    places = sorted({s['placement'] for s in samples})
    start = list(NOMINAL if start is None else start)
    guess = []
    for k in places:
        pts = [(sc.camera_transform(s['q'], mount_of(start, cam_bottom_z)) @ np.append(s['p'], 1.0))[:2]
               for s in samples if s['placement'] == k]
        guess.append(np.mean(pts, axis=0))
    x0 = np.concatenate([start[:3], np.concatenate(guess)])
    sol = least_squares(planar_residuals, x0, args=(samples, places, start, cam_bottom_z), method='lm')
    dof = max(1, sol.fun.size - sol.x.size)
    chi2 = float(sol.fun @ sol.fun) / dof
    sigma = np.sqrt(np.diag(np.linalg.pinv(sol.jac.T @ sol.jac) * chi2))[:3]
    mount = [sol.x[0], sol.x[1], sol.x[2], start[3], start[4]]
    rms = float(np.sqrt(np.mean(sol.fun ** 2)))
    return dict(mount=mount, sigma=list(sigma) + [0.0, 0.0], markers=np.asarray(sol.x[3:]).reshape(-1, 2),
                places=places, chi2=chi2, rms_plane=rms, rms_along=float('nan'), rms_across=float('nan'))


def base_scatter(samples, mount, cam_bottom_z):
    out = {}
    for k in sorted({s['placement'] for s in samples}):
        pts = np.array([(sc.camera_transform(s['q'], mount_of(mount, cam_bottom_z)) @ np.append(s['p'], 1.0))[:2]
                        for s in samples if s['placement'] == k])
        out[k] = float(np.sqrt(np.mean(np.sum((pts - pts.mean(0)) ** 2, axis=1))))
    return out


def report(samples, tilt, cam_bottom_z, method='planar'):
    places = sorted({s['placement'] for s in samples})
    lines = [f'# Camera mount calibration {time.strftime("%Y-%m-%d %H:%M")}', '',
             f'{len(samples)} static poses, {len(places)} marker placements, camera height fixed '
             f'(cam_bottom_z {cam_bottom_z} m: it cannot be found with two vertical joint axes).', '']
    if method == 'planar':
        lines += ['Method: planar (default). Only the horizontal marker position in the base frame is used, unweighted; '
                  'fits cam_back_x, cam_center_y, cam_yaw. Vertical errors (arm sag, axes not exactly vertical) cannot '
                  'pull the fit. On 2026-11-30 the weighted 3D fit gave cam_center_y 11.6 +- 7 mm and made two of three '
                  'placements worse; the planar fit gave a stable result.', '']
        res = fit_planar(samples, cam_bottom_z)
        tilt = False
    else:
        res = fit(samples, tilt, cam_bottom_z)
    if method != 'planar' and tilt and max(abs(res['mount'][3]), abs(res['mount'][4])) > math.radians(5):
        lines += ['Pitch/roll estimate above 5 deg is not plausible: refitted with pitch = roll = 0.', '']
        tilt = False
        res = fit(samples, tilt, cam_bottom_z)
    lines += ['| parameter | nominal | fitted | sigma |', '|---|---|---|---|']
    for i, name in enumerate(NAMES):
        if i < 2:
            lines.append(f'| {name} (mm) | {NOMINAL[i] * 1e3:.1f} | {res["mount"][i] * 1e3:.2f} | {res["sigma"][i] * 1e3:.2f} |')
        else:
            lines.append(f'| {name} (deg) | {math.degrees(NOMINAL[i]):.2f} | {math.degrees(res["mount"][i]):.3f} | '
                         f'{math.degrees(res["sigma"][i]):.3f} |')
    before, after = base_scatter(samples, NOMINAL, cam_bottom_z), base_scatter(samples, res['mount'], cam_bottom_z)
    if method == 'planar':
        lines += ['', f'Residual RMS in the horizontal plane {res["rms_plane"] * 1e3:.2f} mm.', '']
    else:
        lines += ['', f'Residual RMS: along the view ray {res["rms_along"] * 1e3:.2f} mm, across '
                  f'{res["rms_across"] * 1e3:.2f} mm; reduced chi2 {res["chi2"]:.2f} (about 1 = noise as assumed; much '
                  'larger = joint backlash, marker moved, intrinsics or link length).', '']
    lines += [
              '| placement | poses | base-frame marker scatter, nominal mount (mm) | fitted mount (mm) |', '|---|---|---|---|']
    for k in places:
        n = sum(s['placement'] == k for s in samples)
        lines.append(f'| {k} | {n} | {before[k] * 1e3:.2f} | {after[k] * 1e3:.2f} |')
    if len(places) >= 3:
        lines += ['', '| left out | cam_back_x (mm) | cam_center_y (mm) | cam_yaw (deg) | scatter of the left-out placement (mm) |',
                  '|---|---|---|---|---|']
        for k in places:
            rest = [s for s in samples if s['placement'] != k]
            part = fit_planar(rest, cam_bottom_z) if method == 'planar' else fit(rest, tilt, cam_bottom_z)
            held = base_scatter([s for s in samples if s['placement'] == k], part['mount'], cam_bottom_z)[k]
            lines.append(f'| {k} | {part["mount"][0] * 1e3:.2f} | {part["mount"][1] * 1e3:.2f} | '
                         f'{math.degrees(part["mount"][2]):.3f} | {held * 1e3:.2f} |')
    m = res['mount']
    lines += ['', 'Use in the controller:', '', '```',
              f'ros2 run visual_servo servo_node --ros-args -p cam_back_x:={m[0]:.5f} -p cam_center_y:={m[1]:.5f} '
              f'-p cam_yaw:={m[2]:.5f} -p cam_pitch:={m[3]:.5f} -p cam_roll:={m[4]:.5f}', '```']
    return '\n'.join(lines), res


def capture(args):
    import rclpy
    from geometry_msgs.msg import Pose
    from rclpy.node import Node
    from twolink_msgs.msg import XYpos

    samples = json.load(open(args.file))['samples'] if os.path.exists(args.file) else []
    rclpy.init()
    node = Node('calibrate_mount')
    states, poses = [], []
    node.create_subscription(XYpos, 'robot_state', lambda m: states.append((time.monotonic(), m.qpos1, m.qpos2)), 50)
    node.create_subscription(Pose, args.marker_topic, lambda m: poses.append(
        (time.monotonic(), m.position.x, m.position.y, m.position.z)), 50)
    mine = [s for s in samples if s['placement'] == args.placement]
    print(f'Placement {args.placement}: {len(mine)} poses so far, {len(samples)} in the file. This tool sends no commands.')
    print('Move the arm with the keyboard node, then let go: a pose is saved when the joints have been still for '
          f'{args.still_time} s and the marker is seen. Ctrl+C to finish.')
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.05)
            now = time.monotonic()
            states[:] = [s for s in states if s[0] > now - args.still_time - 1.0]
            poses[:] = [p for p in poses if p[0] > now - args.still_time]
            recent = np.array([s[1:] for s in states if s[0] > now - args.still_time])
            if len(states) < 5 or states[0][0] > now - args.still_time or len(recent) < 5:
                continue
            if np.max(np.ptp(recent, axis=0)) > args.still_rad or len(poses) < args.frames:
                continue
            q = recent.mean(axis=0)
            if any(np.max(np.abs(q - np.array(s['q']))) < args.min_move for s in mine):
                continue
            p = np.array([x[1:] for x in poses])
            if not np.all(np.isfinite(p)):
                continue
            sample = dict(placement=args.placement, q=q.tolist(), p=np.median(p, axis=0).tolist(),
                          p_std=p.std(axis=0).tolist(), frames=len(p), time=time.strftime('%Y-%m-%d %H:%M:%S'))
            samples.append(sample)
            mine.append(sample)
            os.makedirs(os.path.dirname(os.path.abspath(args.file)), exist_ok=True)
            with open(args.file, 'w') as f:
                json.dump(dict(samples=samples), f, indent=1)
            bearing = math.degrees(math.atan2(p[:, 0].mean(), p[:, 2].mean()))
            print(f'saved pose {len(mine)}: q ({q[0]:+.3f}, {q[1]:+.3f}) rad, marker {sample["p"][2] * 1e3:.0f} mm at '
                  f'{bearing:+.1f} deg, scatter {np.linalg.norm(p.std(axis=0)) * 1e3:.2f} mm over {len(p)} frames')
            poses.clear()
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()
    print(f'{len(samples)} poses in {args.file}')


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='command', required=True)
    c = sub.add_parser('capture')
    c.add_argument('--placement', type=int, required=True, help='number of the marker placement (1, 2, 3, ...)')
    c.add_argument('--file', default=data_dir('calibration', 'mount', 'samples.json'))
    c.add_argument('--marker-topic', default='/aruco_detector/pose')
    c.add_argument('--still-time', type=float, default=1.5)
    c.add_argument('--still-rad', type=float, default=0.002)
    c.add_argument('--frames', type=int, default=20)
    c.add_argument('--min-move', type=float, default=0.05)
    f = sub.add_parser('fit')
    f.add_argument('--file', default=data_dir('calibration', 'mount', 'samples.json'))
    f.add_argument('--cam-bottom-z', type=float, default=sc.CAM_BOTTOM_Z)
    f.add_argument('--no-tilt', action='store_true', help='weighted method: keep camera pitch and roll at zero')
    f.add_argument('--weighted', action='store_true',
                   help='old weighted 3D fit (also pitch, roll); sensitive to vertical errors of the arm')
    args = parser.parse_args()
    if args.command == 'capture':
        capture(args)
        return
    samples = json.load(open(args.file))['samples']
    places = {s['placement'] for s in samples}
    if len(samples) < 6 or min(sum(s['placement'] == k for s in samples) for k in places) < 3:
        print(f'{len(samples)} poses: need at least 3 per placement and 6 in total (24 over 3 placements recommended).')
        return
    text, res = report(samples, not args.no_tilt, args.cam_bottom_z, 'weighted' if args.weighted else 'planar')
    out = os.path.join(os.path.dirname(os.path.abspath(args.file)), 'report.md')
    with open(out, 'w') as fh:
        fh.write(text + '\n')
    print(text)
    print(f'\nSaved {out}')


if __name__ == '__main__':
    main()
