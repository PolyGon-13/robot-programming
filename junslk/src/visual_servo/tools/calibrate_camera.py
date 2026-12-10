#!/usr/bin/env python3
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from visual_servo.paths import data_dir

CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-4)


def board_points(cols, rows, square):
    obj = np.zeros((cols * rows, 3), np.float32)
    obj[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square
    return obj


def find_corners(gray, cols, rows):
    ok, corners = cv2.findChessboardCorners(
        gray, (cols, rows), flags=cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK)
    if not ok:
        return None
    return cv2.cornerSubPix(gray, corners, (7, 7), (-1, -1), CRITERIA)


def view_signature(corners, size):
    pts = corners.reshape(-1, 2)
    centre = pts.mean(0) / size
    span = (pts.max(0) - pts.min(0)) / size
    edge = pts[-1] - pts[0]
    return np.array([centre[0], centre[1], span[0], span[1], np.arctan2(edge[1], edge[0]) / np.pi])


def is_new_view(sig, sigs, min_dist):
    return all(np.linalg.norm(sig - s) > min_dist for s in sigs)


def calibrate(obj, corner_list, size, model='full'):
    flags = 0
    if model == 'k1k2':
        flags = cv2.CALIB_FIX_K3 | cv2.CALIB_ZERO_TANGENT_DIST
    elif model == 'none':
        flags = cv2.CALIB_FIX_K1 | cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3 | cv2.CALIB_ZERO_TANGENT_DIST
    rms, k, d, rvecs, tvecs = cv2.calibrateCamera([obj] * len(corner_list), corner_list, size, None, None, flags=flags)
    per_view = []
    for c, r, t in zip(corner_list, rvecs, tvecs):
        proj, _ = cv2.projectPoints(obj, r, t, k, d)
        per_view.append(float(np.sqrt(np.mean(np.sum((proj - c) ** 2, axis=2)))))
    return float(rms), k, d.ravel(), per_view


def reprojection_with(obj, corner_list, k, d):
    errs = []
    for c in corner_list:
        ok, r, t = cv2.solvePnP(obj, c, k, d)
        proj, _ = cv2.projectPoints(obj, r, t, k, d)
        errs.append(np.sum((proj - c) ** 2, axis=2).ravel())
    return float(np.sqrt(np.mean(np.concatenate(errs))))


def coverage(corner_list, size, grid=(8, 6)):
    hit = np.zeros(grid[::-1], bool)
    for c in corner_list:
        p = c.reshape(-1, 2)
        ix = np.clip((p[:, 0] / size[0] * grid[0]).astype(int), 0, grid[0] - 1)
        iy = np.clip((p[:, 1] / size[1] * grid[1]).astype(int), 0, grid[1] - 1)
        hit[iy, ix] = True
    return hit


def report(obj, corner_list, size, factory, out_dir, square):
    lines = [f'# Camera calibration {time.strftime("%Y-%m-%d %H:%M")}', '',
             f'{len(corner_list)} views, image {size[0]}x{size[1]}, board square {square * 1000:.2f} mm, '
             f'image coverage {100 * coverage(corner_list, size).mean():.0f} % of an 8x6 grid', '']
    results = {}
    lines += ['| model | RMS reprojection (px) | fx | fy | cx | cy | k1 | k2 | p1 | p2 | k3 |', '|---|---|---|---|---|---|---|---|---|---|---|']
    if factory is not None:
        fk, fd = factory
        fd5 = np.zeros(5)
        fd5[:min(5, len(fd))] = fd[:5]
        rms = reprojection_with(obj, corner_list, fk, fd5)
        lines.append(f'| factory (camera_info) | {rms:.3f} | {fk[0, 0]:.2f} | {fk[1, 1]:.2f} | {fk[0, 2]:.2f} | {fk[1, 2]:.2f} | '
                     + ' | '.join(f'{v:.4f}' for v in fd5) + ' |')
        results['factory'] = dict(rms=rms, k=fk.tolist(), d=fd5.tolist())
    for model in ('none', 'k1k2', 'full'):
        rms, k, d, per_view = calibrate(obj, corner_list, size, model)
        d5 = np.zeros(5)
        d5[:min(5, len(d))] = d[:5]
        lines.append(f'| ours, distortion {model} | {rms:.3f} | {k[0, 0]:.2f} | {k[1, 1]:.2f} | {k[0, 2]:.2f} | {k[1, 2]:.2f} | '
                     + ' | '.join(f'{v:.4f}' for v in d5) + ' |')
        results[model] = dict(rms=rms, k=k.tolist(), d=d5.tolist(), per_view=per_view)
    if factory is not None:
        k = np.array(results['k1k2']['k'])
        fk = factory[0]
        lines += ['', f'ours (k1k2) vs factory: fx {100 * (k[0, 0] / fk[0, 0] - 1):+.2f} %, fy {100 * (k[1, 1] / fk[1, 1] - 1):+.2f} %, '
                      f'cx {k[0, 2] - fk[0, 2]:+.1f} px, cy {k[1, 2] - fk[1, 2]:+.1f} px. '
                      f'A focal length error of 1 % is a distance error of 1 %; 1 px of cx is about '
                      f'{np.degrees(np.arctan(1 / fk[0, 0])):.2f} deg of centring.']
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'report.md'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    with open(os.path.join(out_dir, 'calibration.json'), 'w') as f:
        json.dump(dict(size=size, square=square, views=len(corner_list), results=results), f, indent=1)
    print('\n'.join(lines))
    print(f'\nSaved {out_dir}/report.md, calibration.json')
    return results


def capture(args, obj):
    import rclpy
    from cv_bridge import CvBridge
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CameraInfo, Image

    rclpy.init()
    node = Node('calibrate_camera')
    bridge = CvBridge()
    state = {'img': None, 'info': None}
    node.create_subscription(Image, args.image, lambda m: state.update(img=m), qos_profile_sensor_data)
    node.create_subscription(CameraInfo, args.info, lambda m: state.update(info=m), qos_profile_sensor_data)
    os.makedirs(os.path.join(args.out_dir, 'images'), exist_ok=True)
    corner_list, sigs, size = [], [], None
    last_corners, last_time = None, 0.0
    print('Move the board slowly: centre, all four corners of the image, near and far, tilted left/right/up/down.')
    print('A view is captured automatically when the board is seen and held still. Press q in the window to finish.')
    while rclpy.ok():
        rclpy.spin_once(node, timeout_sec=0.05)
        if state['img'] is None:
            continue
        frame = bridge.imgmsg_to_cv2(state['img'], 'bgr8')
        state['img'] = None
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        size = (gray.shape[1], gray.shape[0])
        corners = find_corners(gray, args.cols, args.rows)
        view = frame.copy()
        for c in corner_list:
            cv2.polylines(view, [cv2.convexHull(c.astype(np.int32))], True, (0, 160, 0), 1)
        if corners is not None:
            cv2.drawChessboardCorners(view, (args.cols, args.rows), corners, True)
            still = last_corners is not None and np.abs(corners - last_corners).max() < args.still_px
            sig = view_signature(corners, np.array(size, float))
            if still and time.monotonic() - last_time > 0.7 and is_new_view(sig, sigs, args.min_dist):
                corner_list.append(corners)
                sigs.append(sig)
                last_time = time.monotonic()
                cv2.imwrite(os.path.join(args.out_dir, 'images', f'view_{len(corner_list):03d}.png'), frame)
                cv2.rectangle(view, (0, 0), (size[0] - 1, size[1] - 1), (0, 255, 0), 8)
            last_corners = corners
        else:
            last_corners = None
        cov = coverage(corner_list, size).mean() if corner_list else 0.0
        cv2.putText(view, f'views {len(corner_list)}/{args.target}  coverage {100 * cov:.0f}%  q: finish', (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.imshow('calibrate_camera', view)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or len(corner_list) >= args.target:
            break
    cv2.destroyAllWindows()
    factory = None
    if state['info'] is not None:
        factory = (np.array(state['info'].k).reshape(3, 3), np.array(state['info'].d, dtype=float))
    node.destroy_node()
    rclpy.shutdown()
    return corner_list, size, factory


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cols', type=int, default=9)
    parser.add_argument('--rows', type=int, default=6)
    parser.add_argument('--square', type=float, default=0.022, help='measured square size in metres')
    parser.add_argument('--target', type=int, default=40)
    parser.add_argument('--still-px', type=float, default=2.0)
    parser.add_argument('--min-dist', type=float, default=0.08)
    parser.add_argument('--image', default='/camera/camera/infra1/image_rect_raw')
    parser.add_argument('--info', default='/camera/camera/infra1/camera_info')
    parser.add_argument('--out-dir', default=data_dir('calibration', time.strftime('%Y%m%d_%H%M%S')))
    args = parser.parse_args()
    obj = board_points(args.cols, args.rows, args.square)
    corner_list, size, factory = capture(args, obj)
    if len(corner_list) < 8:
        print(f'Only {len(corner_list)} views: need at least 8 (15-40 recommended). Nothing calibrated.')
        return
    report(obj, corner_list, size, factory, args.out_dir, args.square)


if __name__ == '__main__':
    main()
