"""실제 로봇: 시리얼 + (카메라 + 마커 인식) + 서보 + RViz.

ros2 launch twolink_servo real.launch.py d_goal:=0.2
카메라/인식을 따로 띄우려면 camera:=false
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command, FindExecutable, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    arg = LaunchConfiguration
    urdf = Command([FindExecutable(name='xacro'), ' ',
                    PathJoinSubstitution([FindPackageShare('twolink_gazebo'), 'urdf', 'twolinkbot.urdf.xacro'])])
    return LaunchDescription([
        DeclareLaunchArgument('mode', default_value='parallel',
                              description='parallel: 정면(평행)+좌우 중앙 / distance: 좌우 중앙+거리 유지'),
        DeclareLaunchArgument('d_goal', default_value='0.20', description='유지할 거리 [m] (distance 모드)'),
        DeclareLaunchArgument('v_max', default_value='1.5', description='관절 최대 속도 [rad/s]'),
        DeclareLaunchArgument('camera', default_value='true', description='RealSense + 마커 인식도 실행'),
        DeclareLaunchArgument('rviz', default_value='true'),
        Node(package='twolink_control', executable='serial_node', output='screen'),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                PathJoinSubstitution([FindPackageShare('realsense2_camera'), 'launch', 'rs_launch.py'])),
            condition=IfCondition(arg('camera'))),
        Node(package='marker_detection', executable='detection_realsense', output='log',
             condition=IfCondition(arg('camera'))),
        Node(package='twolink_servo', executable='servo_node', name='twolink_servo', output='screen',
             parameters=[{'d_goal': ParameterValue(arg('d_goal'), value_type=float),
                          'v_max': ParameterValue(arg('v_max'), value_type=float), 'mode': arg('mode')}]),
        Node(package='robot_state_publisher', executable='robot_state_publisher', output='log',
             condition=IfCondition(arg('rviz')),
             parameters=[{'robot_description': ParameterValue(urdf, value_type=str)}]),
        Node(package='twolink_gazebo', executable='joint_publisher.py', output='log',
             condition=IfCondition(arg('rviz')), arguments=['--ros-args', '--log-level', 'warn']),
        Node(package='rviz2', executable='rviz2', output='log', condition=IfCondition(arg('rviz')),
             arguments=['-d', PathJoinSubstitution([FindPackageShare('twolink_servo'), 'config', 'servo.rviz'])]),
    ])
