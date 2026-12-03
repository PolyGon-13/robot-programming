"""시뮬레이션: 가상 로봇/카메라/마커 + 서보 + RViz.

ros2 launch twolink_servo sim.launch.py scenario:=lateral d_goal:=0.2 rviz:=true
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import Command, FindExecutable, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    arg = LaunchConfiguration
    urdf = Command([FindExecutable(name='xacro'), ' ',
                    PathJoinSubstitution([FindPackageShare('twolink_gazebo'), 'urdf', 'twolinkbot.urdf.xacro'])])
    return LaunchDescription([
        DeclareLaunchArgument('scenario', default_value='rotate',
                              description='static | lateral | depth | circle | figure8 | step | far | '
                                          'rotate | rotate_lateral | turn_step'),
        DeclareLaunchArgument('mode', default_value='balanced',
                              description='balanced: 좌우 중앙+거리 유지(우선)+평행(가능한 만큼) / '
                                          'parallel: 정면+좌우 중앙(거리 자유) / distance: 좌우 중앙+거리'),
        DeclareLaunchArgument('w_parallel', default_value='0.3',
                              description='balanced 모드에서 평행 가중치 (0 = 거리만, 클수록 평행 쪽으로 양보)'),
        DeclareLaunchArgument('yaw_amp_deg', default_value='25.0', description='마커 회전 크기 [deg]'),
        DeclareLaunchArgument('marker_yaw_deg', default_value='0.0', description='마커 기본 회전 [deg] (음수: 로봇이 따라 돌 수 있는 쪽)'),
        DeclareLaunchArgument('speed', default_value='1.0', description='마커 움직임 속도 배율'),
        DeclareLaunchArgument('amplitude', default_value='0.08', description='마커 움직임 크기 [m]'),
        DeclareLaunchArgument('d_goal', default_value='0.20', description='유지할 거리 [m]'),
        DeclareLaunchArgument('fov_deg', default_value='55.6', description='카메라 가로 화각 (컬러 640x480=55.6, IR=89)'),
        DeclareLaunchArgument('rviz', default_value='true'),
        Node(package='robot_state_publisher', executable='robot_state_publisher', output='log',
             parameters=[{'robot_description': ParameterValue(urdf, value_type=str)}]),
        Node(package='twolink_servo', executable='sim_world', name='sim_world', output='screen',
             parameters=[{'scenario': arg('scenario'),
                          'speed': ParameterValue(arg('speed'), value_type=float),
                          'amplitude': ParameterValue(arg('amplitude'), value_type=float),
                          'd_center': ParameterValue(arg('d_goal'), value_type=float),
                          'fov_deg': ParameterValue(arg('fov_deg'), value_type=float),
                          'yaw_amp_deg': ParameterValue(arg('yaw_amp_deg'), value_type=float),
                          'marker_yaw_deg': ParameterValue(arg('marker_yaw_deg'), value_type=float)}]),
        Node(package='twolink_servo', executable='servo_node', name='twolink_servo', output='screen',
             parameters=[{'d_goal': ParameterValue(arg('d_goal'), value_type=float), 'mode': arg('mode'),
                          'w_parallel': ParameterValue(arg('w_parallel'), value_type=float)}]),
        Node(package='rviz2', executable='rviz2', output='log', condition=IfCondition(arg('rviz')),
             arguments=['-d', PathJoinSubstitution([FindPackageShare('twolink_servo'), 'config', 'servo.rviz'])]),
    ])
