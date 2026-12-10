"""실제 로봇: 시리얼 + RealSense + 마커 인식 + 서보 + 카메라 시점 창 + RViz.

ros2 launch twolink_servo real.launch.py                  # 적외선(흑백) 848x480@60, 가로 화각 89도
ros2 launch twolink_servo real.launch.py camera:=color    # 컬러 640x480@30, 가로 화각 56도
ros2 launch twolink_servo real.launch.py servo:=false     # 로봇은 안 움직이고 인식/시점만 확인
ros2 launch twolink_servo real.launch.py robot:=false servo:=false   # 로봇 연결 없이 카메라만
"""
import glob

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo, OpaqueFunction
from launch.substitutions import Command, FindExecutable, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare

# 카메라별 광학 중심 위치 (link2 좌표계, m). 적외선 왼쪽 렌즈(infra1)는 camera_link 위치,
# 컬러 렌즈는 그보다 y 로 +14.8 mm (polygon 브랜치 URDF 실측값 기준)
MOUNT = {
    'ir': {'cam_x': 0.10875, 'cam_y': 0.0175, 'cam_z': 0.0285},
    'color': {'cam_x': 0.10853, 'cam_y': 0.03233, 'cam_z': 0.02864},
}
TOPICS = {
    'ir': ('/camera/camera/infra1/image_rect_raw', '/camera/camera/infra1/camera_info'),
    'color': ('/camera/camera/color/image_raw', '/camera/camera/color/camera_info'),
}


def find_port():
    """아두이노 시리얼 포트 자동 탐색 (ttyACM0 이 아니라 ttyACM1 로 잡히는 경우가 있음)."""
    for pattern in ('/dev/serial/by-id/*Arduino*', '/dev/ttyACM*', '/dev/ttyUSB*'):
        found = sorted(glob.glob(pattern))
        if found:
            return found[0]
    return '/dev/ttyACM0'


def setup(context):
    a = {k: context.launch_configurations[k] for k in (
        'camera', 'ir_profile', 'color_profile', 'mode', 'd_goal', 'v_max', 'robot', 'servo', 'view', 'rviz',
        'port', 'kp', 'a_max', 'filter_tau', 'lead_time', 'command_rate', 'w_parallel')}
    on = {k: a[k].lower() == 'true' for k in ('robot', 'servo', 'view', 'rviz')}
    cam = a['camera']
    if cam not in ('ir', 'color', 'none'):
        raise RuntimeError("camera 는 ir | color | none")
    actions = []

    if on['robot']:
        port = find_port() if a['port'] == 'auto' else a['port']
        actions.append(LogInfo(msg=f'로봇 시리얼 포트: {port}'))
        actions.append(Node(package='twolink_control', executable='serial_node', output='screen',
                            parameters=[{'port': port, 'command_rate': float(a['command_rate'])}]))

    if cam != 'none':
        if cam == 'ir':
            rs = {'enable_infra1': True, 'enable_color': False, 'enable_depth': False,
                  'depth_module.infra_profile': a['ir_profile'],
                  'depth_module.emitter_enabled': 0}           # 적외선 점 패턴 프로젝터 끄기
        else:
            rs = {'enable_color': True, 'enable_depth': False, 'rgb_camera.color_profile': a['color_profile']}
        actions.append(Node(package='realsense2_camera', executable='realsense2_camera_node',
                            namespace='camera', name='camera', output='log', parameters=[rs]))
        image_topic, info_topic = TOPICS[cam]
        actions.append(Node(package='marker_detection', executable='detection_realsense', output='log',
                            parameters=[{'image_topic': image_topic, 'camera_info_topic': info_topic}]))

    if on['servo']:
        params = {'mode': a['mode'], 'd_goal': float(a['d_goal']), 'v_max': float(a['v_max'])}
        params.update({k: float(a[k]) for k in ('kp', 'a_max', 'filter_tau', 'lead_time', 'w_parallel')})
        params.update(MOUNT['ir' if cam == 'ir' else 'color'])
        actions.append(Node(package='twolink_servo', executable='servo_node', name='twolink_servo',
                            output='screen', parameters=[params]))

    if on['view']:
        # 카메라 시점 실시간 창: 흑백 영상 + 마커 검출/좌표축 + 중앙선 + 거리·각도
        actions.append(Node(package='rqt_image_view', executable='rqt_image_view', output='log',
                            arguments=['/aruco_detector/image']))

    if on['rviz']:
        urdf = Command([FindExecutable(name='xacro'), ' ', PathJoinSubstitution(
            [FindPackageShare('twolink_gazebo'), 'urdf', 'twolinkbot.urdf.xacro'])])
        actions += [
            Node(package='robot_state_publisher', executable='robot_state_publisher', output='log',
                 parameters=[{'robot_description': ParameterValue(urdf, value_type=str)}]),
            Node(package='twolink_gazebo', executable='joint_publisher.py', output='log',
                 arguments=['--ros-args', '--log-level', 'warn']),
            Node(package='rviz2', executable='rviz2', output='log', arguments=['-d', PathJoinSubstitution(
                [FindPackageShare('twolink_servo'), 'config', 'servo.rviz'])]),
        ]
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('camera', default_value='ir', description='ir(흑백 적외선) | color | none(따로 실행)'),
        DeclareLaunchArgument('ir_profile', default_value='848x480x60',
                              description='적외선 해상도x fps (USB2 면 640x360x30)'),
        DeclareLaunchArgument('color_profile', default_value='640x480x30'),
        DeclareLaunchArgument('mode', default_value='balanced',
                              description='balanced: 좌우 중앙+거리 유지(우선)+평행(가능한 만큼) / '
                                          'parallel: 정면+좌우 중앙(거리 자유) / distance: 좌우 중앙+거리'),
        DeclareLaunchArgument('w_parallel', default_value='0.3',
                              description='balanced 모드에서 평행 가중치 (0 = 거리만, 클수록 평행 쪽으로 양보)'),
        DeclareLaunchArgument('d_goal', default_value='0.20', description='유지할 거리 [m]'),
        DeclareLaunchArgument('v_max', default_value='5.0', description='관절 최대 속도 [rad/s]'),
        DeclareLaunchArgument('kp', default_value='6.0', description='P 게인: 클수록 빠르게 반응(너무 크면 떨림)'),
        DeclareLaunchArgument('a_max', default_value='10.0', description='관절 최대 가속도 [rad/s^2]'),
        DeclareLaunchArgument('filter_tau', default_value='0.06', description='마커 위치 필터 시간상수 [s]: 작을수록 빠름/떨림'),
        DeclareLaunchArgument('lead_time', default_value='0.2', description='마커 움직임 예측 시간 [s]: 지연 보상'),
        DeclareLaunchArgument('command_rate', default_value='20.0', description='로봇 관절 명령 전송 주기 [Hz] (원래 10)'),
        DeclareLaunchArgument('robot', default_value='true', description='시리얼(로봇) 노드 실행'),
        DeclareLaunchArgument('port', default_value='auto', description='로봇 시리얼 포트 (auto: 아두이노 자동 탐색)'),
        DeclareLaunchArgument('servo', default_value='true', description='서보(로봇 움직임) 실행'),
        DeclareLaunchArgument('view', default_value='true', description='카메라 시점 창(rqt_image_view)'),
        DeclareLaunchArgument('rviz', default_value='true'),
        OpaqueFunction(function=setup),
    ])
