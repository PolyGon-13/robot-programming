import rclpy
from rclpy.node import Node

from sensor_msgs.msg import Image, CameraInfo
from geometry_msgs.msg import Pose, PoseStamped
from cv_bridge import CvBridge

import time

import cv2
import numpy as np

from marker_detection import marker_pose as mp

TOPICS = {
    'ir': ('/camera/camera/infra1/image_rect_raw', '/camera/camera/infra1/camera_info'),
    'color': ('/camera/camera/color/image_raw', '/camera/camera/color/camera_info'),
}

class ArucoDetectorNode_Realsense(Node):
    def __init__(self):
        super().__init__('aruco_detector_node_realsense')
        self.bridge = CvBridge()

        # 카메라 파라미터 저장
        self.camera_matrix = None # 카메라 행렬
        self.dist_coeffs = None # 렌즈 왜곡 계수 d

        # 아루코 설정
        self.aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50) # 마커 사전 선택 (4x4, 50개)
        self.aruco_params = mp.detector_parameters()
        self.marker_length = float(self.declare_parameter('marker_length', mp.MARKER_LENGTH).value)  # 마커 검은 사각형 한 변 (m)
        self.marker_id = int(self.declare_parameter('marker_id', -1).value)
        self.view = bool(self.declare_parameter('view', False).value)
        self.frame_times = []
        self.solver = mp.PoseSolver(self.marker_length)
        camera = str(self.declare_parameter('camera', 'ir').value)
        if camera not in TOPICS:
            raise ValueError(f"camera must be 'ir' or 'color', not {camera!r}")
        image_topic, info_topic = TOPICS[camera]

        # Subscriber
        self.image_sub = self.create_subscription(Image, image_topic, self.image_callback, 1)
        self.cam_info_sub = self.create_subscription(CameraInfo, info_topic, self.camera_info_callback, 10)

        # Publisher
        self.image_pub = self.create_publisher(Image, '/aruco_detector/image', 10)
        self.pose_pub = self.create_publisher(Pose, '/aruco_detector/pose', 10)
        self.stamped_pub = self.create_publisher(PoseStamped, '/aruco_detector/pose_stamped', 10)

        self.get_logger().info(f'ArucoDetectorNode start ~~ (Realsense, {camera}: {image_topic})')


    # 카메라 정보 받기
    def camera_info_callback(self, msg):
        if self.camera_matrix is None:
            K = np.array(msg.k).reshape(3, 3)
            D = np.array(msg.d, dtype=np.float64)
            self.camera_matrix = K
            self.dist_coeffs = D
            P = np.array(msg.p).reshape(3, 4)[:, :3]
            # K/D describe raw pixels, P the rectified ones; on image_rect_raw they must agree (D = 0)
            self.get_logger().info(
                f'CameraInfo OK: {msg.width}x{msg.height}, model {msg.distortion_model!r}, fx {K[0, 0]:.2f} '
                f'cx {K[0, 2]:.2f} cy {K[1, 2]:.2f}, max|K-P| {np.abs(K - P).max():.3f}, max|D| '
                f'{np.abs(D).max() if D.size else 0.0:.4f}')
            if np.abs(K - P).max() > 0.5 or (D.size and np.abs(D).max() > 1e-6):
                self.get_logger().warning('CameraInfo K differs from P or D is non-zero: check which one '
                                          'matches the subscribed image before trusting distances.')


    def image_callback(self, msg):
        if self.camera_matrix is None or self.dist_coeffs is None:
            return

        # ROS Image -> OpenCV 이미지
        gray = self.bridge.imgmsg_to_cv2(msg, desired_encoding='mono8')
        publish_image = self.image_pub.get_subscription_count() > 0
        show = publish_image or self.view
        frame = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR) if show else None
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9

        # 아루코 마커 검출
        corners, ids, rejected = cv2.aruco.detectMarkers(
            gray,
            self.aruco_dict,
            parameters=self.aruco_params
        )

        index, count = mp.pick_marker(corners, ids, self.marker_id)
        if count > 1:
            self.get_logger().warning(
                f'{count} markers in view: no pose published (set marker_id to follow one).',
                throttle_duration_sec=1.0)

        result = None
        status = 'no marker' if count == 0 else (f'{count} markers' if count > 1 else '')
        if index is not None: # 마커 검출에 성공했다면?
            corner = mp.refine_corners(gray, corners[index][0])
            if show:
                cv2.aruco.drawDetectedMarkers(frame, [corners[index]], ids[[index]])
            if mp.touches_border(corner, msg.width, msg.height) or mp.side_px(corner) < mp.MIN_SIDE_PX:
                self.get_logger().warning('Marker cut by the image edge or too small: no pose published.',
                                          throttle_duration_sec=1.0)
                status = 'marker cut by the image edge or too small'
            else:
                # 마커 3차원 위치 추정
                result = self.solver.solve(corner, self.camera_matrix, self.dist_coeffs, stamp)

        if result is not None:
            rvec, tvec, error, ambiguous = result
            quaternion = mp.rvec_to_quat(rvec)

            if show:
                # 좌표축 그리기 (x: 빨강, y: 초록, z: 파랑)
                cv2.drawFrameAxes(frame, self.camera_matrix, self.dist_coeffs, rvec, tvec, self.marker_length * 0.5)

            # 결과 Publish
            pose_msg = Pose()
            pose_msg.position.x = float(tvec[0])
            pose_msg.position.y = float(tvec[1])
            pose_msg.position.z = float(tvec[2])
            pose_msg.orientation.x = float(quaternion[0])
            pose_msg.orientation.y = float(quaternion[1])
            pose_msg.orientation.z = float(quaternion[2])
            pose_msg.orientation.w = float(quaternion[3])
            self.pose_pub.publish(pose_msg)
            stamped = PoseStamped()
            stamped.header = msg.header
            stamped.pose = pose_msg
            self.stamped_pub.publish(stamped)

            self.get_logger().info(f'{pose_msg.position}, {pose_msg.orientation}', throttle_duration_sec=1.0)
            status = f'x {tvec[0] * 1e3:+.1f}  y {tvec[1] * 1e3:+.1f}  z {tvec[2] * 1e3:.1f} mm'

        if self.view:
            now = time.monotonic()
            self.frame_times = [t for t in self.frame_times if now - t < 1.0] + [now]
            lines = [f'{msg.width}x{msg.height}  {len(self.frame_times)} fps', status]
            for i, text in enumerate(lines):
                cv2.putText(frame, text, (10, 28 + 28 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
                cv2.putText(frame, text, (10, 28 + 28 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.imshow('marker_detection', frame)
            cv2.waitKey(1)

        if publish_image:
            # OpenCV -> ROS Image
            out_msg = self.bridge.cv2_to_imgmsg(frame, encoding='bgr8')
            out_msg.header = msg.header
            # 결과 이미지 Publish
            self.image_pub.publish(out_msg)


def main(args=None):
    rclpy.init(args=args)
    node = ArucoDetectorNode_Realsense()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    if node.view:
        cv2.destroyAllWindows()
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()

if __name__ == '__main__':
    main()