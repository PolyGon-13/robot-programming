#!/usr/bin/env python3
import argparse
import json
import os
import sys

import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from visual_servo import servo_core as sc

IMAGE = '/camera/camera/infra1/image_rect_raw'
INFO = '/camera/camera/infra1/camera_info'
META = '/camera/camera/infra1/metadata'
STATE = '/robot_state'
MARKER_LENGTH = 0.06
SPEED_BINS = [0.0, 0.1, 0.5, 1.0, 1.5, 2.0, 2.5, 3.5]
STILL_SPEED = 0.02
EDGE_MARGIN_PX = 40


def variants():
    from marker_detection import marker_pose as mp

    def original():
        return cv2.aruco.DetectorParameters_create()

    def tuned():
        p = mp.detector_parameters()
        p.adaptiveThreshWinSizeMax = 33
        p.adaptiveThreshWinSizeStep = 6
        p.polygonalApproxAccuracyRate = 0.05
        p.minOtsuStdDev = 2.0
        p.errorCorrectionRate = 1.0
        return p

    return {'original': (original(), 'original'), 'current': (mp.detector_parameters(), 'current'),
            'relaxed': (tuned(), 'current')}


def open_bag(path):
    import rosbag2_py
    reader = rosbag2_py.SequentialReader()
    storage = 'mcap' if any(f.endswith('.mcap') for f in os.listdir(path)) else 'sqlite3'
    reader.open(rosbag2_py.StorageOptions(uri=path, storage_id=storage),
                rosbag2_py.ConverterOptions(input_serialization_format='cdr', output_serialization_format='cdr'))
    types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    return reader, types


def read_side_topics(path):
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message
    reader, types = open_bag(path)
    msg_types = {k: get_message(v) for k, v in types.items() if k in (INFO, META, STATE)}
    states, meta, info = [], {}, None
    while reader.has_next():
        topic, data, t = reader.read_next()
        if topic == STATE:
            m = deserialize_message(data, msg_types[STATE])
            states.append((t * 1e-9, m.qpos1, m.qpos2, m.qvel1, m.qvel2))
        elif topic == META:
            m = deserialize_message(data, msg_types[META])
            stamp = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
            try:
                meta[round(stamp, 4)] = json.loads(m.json_data)
            except (ValueError, AttributeError):
                pass
        elif topic == INFO and info is None:
            m = deserialize_message(data, msg_types[INFO])
            info = (np.array(m.k, dtype=float).reshape(3, 3), np.array(m.d, dtype=float), m.width, m.height)
    return np.array(states), meta, info


def frames(path):
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message
    reader, types = open_bag(path)
    image_type = get_message(types[IMAGE])
    while reader.has_next():
        topic, data, t = reader.read_next()
        if topic != IMAGE:
            continue
        m = deserialize_message(data, image_type)
        img = np.frombuffer(m.data, dtype=np.uint8).reshape(m.height, m.step)[:, :m.width]
        yield m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, t * 1e-9, img


def detect(gray, k, d, params, post, dictionary, solver):
    from marker_detection import marker_pose as mp
    corners, ids, rejected = cv2.aruco.detectMarkers(gray, dictionary, parameters=params)
    if post == 'original':
        if ids is None or not len(ids):
            return None, rejected
        ok, rvec, tvec = cv2.solvePnP(mp.object_points(MARKER_LENGTH), corners[0][0], k, d)
        return (tvec.ravel() if ok and np.all(np.isfinite(tvec)) else None), rejected
    index, _ = mp.pick_marker(corners, ids, -1)
    if index is None:
        return None, rejected
    corner = mp.refine_corners(gray, corners[index][0])
    h, w = gray.shape
    if mp.touches_border(corner, w, h) or mp.side_px(corner) < mp.MIN_SIDE_PX:
        return None, rejected
    out = solver.solve(corner, k, d)
    return (None if out is None else out[1]), rejected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('bag', help='rosbag2 folder with the infra1 image, camera_info, metadata and /robot_state')
    parser.add_argument('--camera', default='ir')
    parser.add_argument('--save-misses', type=int, default=12, help='save this many missed frames as PNG')
    args = parser.parse_args()
    from marker_detection import marker_pose as mp

    states, meta, info = read_side_topics(args.bag)
    if info is None:
        print('No camera_info in the bag.')
        return 1
    k, d, width, height = info
    fx = k[0, 0]
    have_state = len(states) > 10
    if have_state:
        st = states[:, 0]
        q = np.unwrap(states[:, 1:3], axis=0)
        qv = states[:, 3:5]
    mount = sc.mount_transform(camera=args.camera)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    var = variants()
    solvers = {name: mp.PoseSolver(MARKER_LENGTH) for name in var}

    rows = []
    marker_base = []
    misses_saved = 0
    out_dir = args.bag.rstrip('/') + '_detection'
    os.makedirs(out_dir, exist_ok=True)
    for stamp, t_rx, gray in frames(args.bag):
        row = dict(t=stamp)
        if have_state:
            qi = np.array([np.interp(t_rx, st, q[:, j]) for j in range(2)])
            omega = float(np.interp(t_rx, st, qv[:, 0]) + np.interp(t_rx, st, qv[:, 1]))
            row.update(q1=qi[0], q2=qi[1], omega=omega)
        else:
            qi, omega = None, 0.0
            row.update(omega=0.0)
        m = meta.get(round(stamp, 4), {})
        exposure = m.get('actual_exposure', m.get('Actual Exposure'))
        row['exposure_us'] = float(exposure) if exposure is not None else np.nan
        for name, (params, post) in var.items():
            tvec, rejected = detect(gray, k, d, params, post, dictionary, solvers[name])
            row[name] = tvec is not None
            if name == 'current':
                row['rejected'] = 0 if rejected is None else len(rejected)
                if tvec is not None and have_state and abs(omega) < STILL_SPEED:
                    marker_base.append((sc.camera_transform(qi, mount) @ np.append(tvec, 1.0))[:3])
        row['brightness'] = float(gray.mean())
        rows.append(row)
        if have_state and marker_base and not row['current'] and misses_saved < args.save_misses and abs(omega) > 0.5:
            cv2.imwrite(os.path.join(out_dir, f'miss_{misses_saved:02d}_omega{abs(omega):.2f}.png'), gray)
            misses_saved += 1

    target = np.median(np.array(marker_base), axis=0) if marker_base else None
    for row in rows:
        row['in_view'] = True
        if target is not None and 'q1' in row:
            cam = sc.camera_transform([row['q1'], row['q2']], mount)
            p = (np.linalg.inv(cam) @ np.append(target, 1.0))[:3]
            if p[2] <= 0.05:
                row['in_view'] = False
                continue
            u = k[0, 0] * p[0] / p[2] + k[0, 2]
            v = k[1, 1] * p[1] / p[2] + k[1, 2]
            half = MARKER_LENGTH / 2 * fx / p[2] * 1.5 + EDGE_MARGIN_PX
            row['in_view'] = half < u < width - half and half < v < height - half
            row['u'], row['v'] = u, v

    names = list(var)
    exp = np.array([r['exposure_us'] for r in rows])
    lines = [f'# Marker detection vs speed: {os.path.basename(args.bag.rstrip("/"))}', '',
             f'{len(rows)} frames, {width}x{height}, fx {fx:.1f}; exposure median '
             f'{np.nanmedian(exp) / 1e3:.2f} ms (min {np.nanmin(exp) / 1e3:.2f}, max {np.nanmax(exp) / 1e3:.2f}) '
             f'from {META}; brightness median {np.median([r["brightness"] for r in rows]):.0f}/255.',
             f'Marker position in the base frame from still frames: '
             + ('-' if target is None else f'({target[0]:.3f}, {target[1]:.3f}, {target[2]:.3f}) m') + '. '
             f'Only frames where the marker is predicted inside the image with {EDGE_MARGIN_PX} px margin count. '
             'speed = camera turn rate |q1dot + q2dot| from /robot_state; blur = fx * speed * exposure.', '',
             '| speed (rad/s) | image speed (px/s) | blur (px) | frames | '
             + ' | '.join(f'{n} detected (%)' for n in names) + ' |',
             '|---|---|---|---|' + '---|' * len(names)]
    stats = []
    for lo, hi in zip(SPEED_BINS[:-1], SPEED_BINS[1:]):
        sel = [r for r in rows if r['in_view'] and lo <= abs(r['omega']) < hi]
        if not sel:
            continue
        mid = (lo + hi) / 2
        blur = fx * mid * np.nanmedian(exp) * 1e-6 if np.isfinite(np.nanmedian(exp)) else np.nan
        rates = [100.0 * np.mean([r[n] for r in sel]) for n in names]
        stats.append((mid, rates))
        lines.append(f'| {lo:.1f}-{hi:.1f} | {fx * lo:.0f}-{fx * hi:.0f} | {blur:.1f} | {len(sel)} | '
                     + ' | '.join(f'{x:.1f}' for x in rates) + ' |')
    view = [r for r in rows if r['in_view']]
    lines += ['', f'All in-view frames ({len(view)}): ' + ', '.join(
        f'{n} {100.0 * np.mean([r[n] for r in view]):.1f} %' for n in names) + '.',
        f'Missed in-view frames (current) with a rejected square candidate: '
        f'{sum(1 for r in view if not r["current"] and r["rejected"] > 0)} of {sum(1 for r in view if not r["current"])}.',
        f'Saved {misses_saved} missed fast frames in {out_dir}.']
    report = '\n'.join(lines)
    with open(os.path.join(out_dir, 'report.md'), 'w') as f:
        f.write(report + '\n')
    with open(os.path.join(out_dir, 'frames.json'), 'w') as f:
        json.dump([{k2: (bool(v) if isinstance(v, (bool, np.bool_)) else v) for k2, v in r.items()} for r in rows],
                  f, default=float)

    if stats:
        fig, ax = plt.subplots(figsize=(7, 4))
        for i, n in enumerate(names):
            ax.plot([s[0] for s in stats], [s[1][i] for s in stats], 'o-', label=n)
        ax.set_xlabel('camera turn rate (rad/s)')
        ax.set_ylabel('marker detected (%)')
        ax.set_ylim(0, 105)
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, 'detection_vs_speed.png'), dpi=130)
        plt.close(fig)
    print(report)
    return 0


if __name__ == '__main__':
    sys.exit(main())
