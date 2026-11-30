#!/usr/bin/env python3
import argparse
import os
import signal
import subprocess
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from visual_servo.paths import data_dir

TOPICS = {
    'ir': ('/camera/camera/infra1/image_rect_raw', '/camera/camera/infra1/camera_info'),
    'color': ('/camera/camera/color/image_raw', '/camera/camera/color/camera_info'),
}
MARKER_LENGTH = 0.06


def camera_command(camera, profile):
    cmd = ['ros2', 'run', 'realsense2_camera', 'realsense2_camera_node', '--ros-args',
           '-r', '__ns:=/camera', '-r', '__node:=camera', '-p', 'enable_depth:=false', '-p', 'enable_infra2:=false']
    if camera == 'ir':
        cmd += ['-p', 'enable_color:=false', '-p', 'enable_infra1:=true',
                '-p', f'depth_module.infra_profile:={profile or "848,480,60"}', '-p', 'depth_module.emitter_enabled:=0']
    else:
        cmd += ['-p', 'enable_color:=true', '-p', 'enable_infra1:=false',
                '-p', f'rgb_camera.color_profile:={profile or "848,480,30"}']
    return cmd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--camera', choices=sorted(TOPICS), default='ir')
    parser.add_argument('--profile', default='', help='width,height,fps when this tool starts the camera itself')
    parser.add_argument('--no-marker', action='store_true', help='show the plain image without marker detection')
    parser.add_argument('--out-dir', default=data_dir('screenshots'))
    args = parser.parse_args()

    import rclpy
    from cv_bridge import CvBridge
    from rclpy.node import Node
    from sensor_msgs.msg import CameraInfo, Image

    from marker_detection import marker_pose as mp

    image_topic, info_topic = TOPICS[args.camera]
    rclpy.init()
    node = Node('view_camera')
    bridge = CvBridge()
    state = {'img': None, 'k': None, 'd': None}
    node.create_subscription(Image, image_topic, lambda m: state.update(img=m), 1)
    node.create_subscription(CameraInfo, info_topic, lambda m: state.update(
        k=np.array(m.k).reshape(3, 3), d=np.array(m.d, dtype=np.float64)), 10)

    end = time.monotonic() + 1.5
    while time.monotonic() < end and node.count_publishers(image_topic) == 0:
        rclpy.spin_once(node, timeout_sec=0.1)
    child = None
    if node.count_publishers(image_topic) == 0:
        print('No camera node is running: starting one (it stops when this window closes).')
        child = subprocess.Popen(camera_command(args.camera, args.profile), start_new_session=True)
    else:
        print(f'Using the camera that is already running ({image_topic}).')
    print('q: quit, s: save the picture shown, r: save the raw picture')

    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    params = mp.detector_parameters()
    solver = mp.PoseSolver(MARKER_LENGTH)
    times = []
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.05)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            if child is not None and child.poll() is not None:
                print('The camera node stopped.')
                break
            msg = state['img']
            if msg is None:
                continue
            state['img'] = None
            gray = bridge.imgmsg_to_cv2(msg, desired_encoding='mono8')
            view = bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8').copy()
            raw = view.copy()
            times.append(time.monotonic())
            times[:] = times[-30:]
            lines = [f'{args.camera} {msg.width}x{msg.height}'
                     + (f'  {(len(times) - 1) / (times[-1] - times[0]):.0f} fps' if len(times) > 5 else '')]
            if not args.no_marker:
                corners, ids, _ = cv2.aruco.detectMarkers(gray, dictionary, parameters=params)
                if ids is not None:
                    cv2.aruco.drawDetectedMarkers(view, corners, ids)
                index, count = mp.pick_marker(corners, ids, -1)
                if index is None:
                    lines.append('no marker' if count == 0 else f'{count} markers')
                elif state['k'] is not None:
                    corner = mp.refine_corners(gray, corners[index][0])
                    stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
                    result = None if mp.touches_border(corner, msg.width, msg.height) else solver.solve(
                        corner, state['k'], state['d'], stamp)
                    if result is None:
                        lines.append('marker cut by the image edge')
                    else:
                        rvec, tvec, error, _ = result
                        cv2.drawFrameAxes(view, state['k'], state['d'], rvec, tvec, MARKER_LENGTH * 0.5)
                        lines.append(f'id {int(ids[index][0])}  x {tvec[0] * 1e3:+.1f}  y {tvec[1] * 1e3:+.1f}  '
                                     f'z {tvec[2] * 1e3:.1f} mm  size {mp.side_px(corner):.0f} px')
            for i, text in enumerate(lines):
                cv2.putText(view, text, (10, 28 + 28 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
                cv2.putText(view, text, (10, 28 + 28 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.imshow('view_camera', view)
            if key in (ord('s'), ord('r')):
                os.makedirs(args.out_dir, exist_ok=True)
                path = os.path.join(args.out_dir, time.strftime('camera_%Y%m%d_%H%M%S.png'))
                cv2.imwrite(path, view if key == ord('s') else raw)
                print(f'saved {path}')
    except KeyboardInterrupt:
        pass
    cv2.destroyAllWindows()
    if child is not None and child.poll() is None:
        os.killpg(child.pid, signal.SIGINT)
        try:
            child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGTERM)
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == '__main__':
    main()
