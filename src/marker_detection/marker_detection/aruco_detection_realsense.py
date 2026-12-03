import math

import rclpy
from rclpy.node import Node

from sensor_msgs.msg import Image, CameraInfo
from geometry_msgs.msg import Pose
from cv_bridge import CvBridge

import cv2
import numpy as np
from scipy.spatial.transform import Rotation


class ArucoDetectorNode_Realsense(Node):
    """ArUco 마커 인식 → 카메라 광학 좌표계 Pose.

    파라미터
      image_topic / camera_info_topic : 입력 영상. 컬러(bgr/rgb) 와 흑백(mono8, 적외선) 모두 받는다.
          컬러   /camera/camera/color/image_raw,   /camera/camera/color/camera_info   (기본)
          적외선 /camera/camera/infra1/image_rect_raw, /camera/camera/infra1/camera_info
      marker_length : 마커 한 변 [m]
      pnp_method    : 'ippe_square'(평면 정사각형 마커 전용, 각도 안정적) | 'iterative'(원래 방식)
      subpixel      : 코너 서브픽셀 보정
    출력
      /aruco_detector/pose  (Pose)  카메라 광학 좌표: x 오른쪽, y 아래, z 앞
      /aruco_detector/image (Image) 카메라 시점 + 검출 결과 + 중앙선 + 거리/각도 표시
    """

    def __init__(self):
        super().__init__('aruco_detector_node_realsense')
        self.bridge = CvBridge()

        p = {x.name: x.value for x in self.declare_parameters('', [
            ('image_topic', '/camera/camera/color/image_raw'),
            ('camera_info_topic', '/camera/camera/color/camera_info'),
            ('marker_length', 0.06),
            ('pnp_method', 'ippe_square'),
            ('subpixel', True)])}

        # 카메라 파라미터 저장
        self.camera_matrix = None  # 카메라 행렬
        self.dist_coeffs = None  # 렌즈 왜곡 계수 d

        # 아루코 설정 (OpenCV 4.6 이하 / 4.7 이상 모두 동작)
        self.aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)  # 마커 사전 (4x4, 50개)
        if hasattr(cv2.aruco, 'DetectorParameters_create'):
            self.aruco_params = cv2.aruco.DetectorParameters_create()
        else:
            self.aruco_params = cv2.aruco.DetectorParameters()
        if p['subpixel']:
            self.aruco_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.detector = (cv2.aruco.ArucoDetector(self.aruco_dict, self.aruco_params)
                         if hasattr(cv2.aruco, 'ArucoDetector') else None)
        self.marker_length = float(p['marker_length'])
        self.pnp_flag = cv2.SOLVEPNP_IPPE_SQUARE if p['pnp_method'] == 'ippe_square' else cv2.SOLVEPNP_ITERATIVE

        # Subscriber
        self.image_sub = self.create_subscription(Image, p['image_topic'], self.image_callback, 10)
        self.cam_info_sub = self.create_subscription(CameraInfo, p['camera_info_topic'], self.camera_info_callback, 10)

        # Publisher
        self.image_pub = self.create_publisher(Image, '/aruco_detector/image', 10)
        self.pose_pub = self.create_publisher(Pose, '/aruco_detector/pose', 10)

        self.get_logger().info(
            f"ArucoDetectorNode start (OpenCV {cv2.__version__}): {p['image_topic']}, "
            f"marker {self.marker_length} m, pnp={p['pnp_method']}, subpixel={p['subpixel']}")

    # 카메라 정보 받기
    def camera_info_callback(self, msg):
        if self.camera_matrix is None:
            self.camera_matrix = np.array(msg.k).reshape(3, 3)
            self.dist_coeffs = np.array(msg.d, dtype=np.float64)
            self.get_logger().info(f'CameraInfo OK ({msg.width}x{msg.height})')

    def image_callback(self, msg):
        if self.camera_matrix is None or self.dist_coeffs is None:
            return

        # ROS Image -> OpenCV. 흑백(mono8/mono16)이면 그대로, 컬러면 흑백으로 변환해서 검출
        if msg.encoding in ('mono8', '8UC1'):
            gray = self.bridge.imgmsg_to_cv2(msg, desired_encoding='mono8')
        elif msg.encoding in ('mono16', '16UC1'):
            gray = cv2.convertScaleAbs(self.bridge.imgmsg_to_cv2(msg), alpha=1.0 / 256.0)
        else:
            gray = cv2.cvtColor(self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8'), cv2.COLOR_BGR2GRAY)
        frame = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)  # 표시용 (흑백 영상 위에 컬러로 그림)

        # 아루코 마커 검출
        if self.detector is not None:
            corners, ids, _ = self.detector.detectMarkers(gray)
        else:
            corners, ids, _ = cv2.aruco.detectMarkers(gray, self.aruco_dict, parameters=self.aruco_params)

        h, w = gray.shape[:2]
        cx = int(round(self.camera_matrix[0, 2]))
        cv2.line(frame, (cx, 0), (cx, h - 1), (255, 200, 0), 1)                  # 영상 좌우 중앙선 (주점)
        status = 'NO MARKER'
        if ids is not None and len(ids) > 0:
            result = self.my_estimatePoseSingleMarkers(corners, ids)
            cv2.aruco.drawDetectedMarkers(frame, corners, ids)
            if result is not None:
                rvec, tvec, quaternion = result
                # 좌표축 그리기 (x: 빨강, y: 초록, z: 파랑)
                cv2.drawFrameAxes(frame, self.camera_matrix, self.dist_coeffs, rvec, tvec, self.marker_length * 0.5)
                tvec = tvec.flatten()

                pose_msg = Pose()
                pose_msg.position.x, pose_msg.position.y, pose_msg.position.z = (float(v) for v in tvec)
                (pose_msg.orientation.x, pose_msg.orientation.y,
                 pose_msg.orientation.z, pose_msg.orientation.w) = (float(v) for v in quaternion)
                self.pose_pub.publish(pose_msg)

                # 화면 표시: 거리, 좌우 각도오차, 평행(마커 법선 vs 광축) 오차
                n = Rotation.from_quat(quaternion).as_matrix()[:, 2]
                e_center = math.degrees(math.atan2(tvec[0], tvec[2]))
                e_par = math.degrees(math.atan2(n[0], -n[2]))
                status = f'dist {tvec[2]:.3f} m  center {e_center:+.1f} deg  parallel {e_par:+.1f} deg'
                c = corners[0][0].mean(axis=0)
                cv2.circle(frame, (int(c[0]), int(c[1])), 4, (0, 0, 255), -1)
                self.get_logger().info(status, throttle_duration_sec=1.0)
        cv2.putText(frame, status, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # OpenCV -> ROS Image
        out_msg = self.bridge.cv2_to_imgmsg(frame, encoding='bgr8')
        out_msg.header = msg.header
        self.image_pub.publish(out_msg)

    def my_estimatePoseSingleMarkers(self, corners, ids):
        # 마커 좌표 (좌상단, 우상단, 우하단, 좌하단) - IPPE_SQUARE 가 요구하는 순서와 같음
        half = self.marker_length / 2
        object_points = np.array([[-half, half, 0], [half, half, 0], [half, -half, 0], [-half, -half, 0]],
                                 dtype=np.float32)
        for i in range(len(ids)):
            corner = corners[i][0].astype(np.float32)
            # solvePnP를 사용하여 3차원 위치 추정
            success, rvec, tvec = cv2.solvePnP(object_points, corner, self.camera_matrix, self.dist_coeffs,
                                               flags=self.pnp_flag)
            if success:
                quaternion = Rotation.from_rotvec(rvec.flatten()).as_quat()  # xyzw
                return rvec, tvec, quaternion
        return None


def main(args=None):
    rclpy.init(args=args)
    node = ArucoDetectorNode_Realsense()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == '__main__':
    main()
