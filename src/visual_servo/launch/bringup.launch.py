import os
import time

from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription, LogInfo,
                            OpaqueFunction, RegisterEventHandler, Shutdown)
from launch.conditions import IfCondition, UnlessCondition
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare

from visual_servo.paths import data_dir

BAG_ROOT = os.path.expanduser(os.environ.get('RP_BAG_DIR') or data_dir('bags'))
BAG_TOPICS = ['/robot_state', '/des_value', '/aruco_detector/pose', '/aruco_detector/pose_stamped', '/visual_servo/debug',
              '/board_target', '/serial_stats', '/rosout']


def servo_node():
    return Node(package='visual_servo', executable='servo_node', output='screen',
                parameters=[{'camera': LaunchConfiguration('camera')}])


def port_users(port):
    target = os.path.realpath(port)
    users = []
    for pid in os.listdir('/proc'):
        if not pid.isdigit():
            continue
        try:
            for fd in os.listdir(f'/proc/{pid}/fd'):
                if os.path.realpath(f'/proc/{pid}/fd/{fd}') == target:
                    users.append(int(pid))
                    break
        except OSError:
            continue
    return users


def bag_recorder(context):
    if context.perform_substitution(LaunchConfiguration('record')).lower() != 'true':
        return []
    topics = list(BAG_TOPICS)
    if context.perform_substitution(LaunchConfiguration('record_image')).lower() == 'true':
        topics += ['/camera/camera/infra1/image_rect_raw', '/camera/camera/infra1/camera_info']
    bag_dir = context.perform_substitution(LaunchConfiguration('bag_dir'))
    return [ExecuteProcess(cmd=['ros2', 'bag', 'record', '-o', bag_dir] + topics, output='screen')]


def camera_nodes(context):
    camera = context.perform_substitution(LaunchConfiguration('camera')).lower()
    if camera == 'ir':
        params = {'enable_color': False, 'enable_depth': False, 'enable_infra1': True, 'enable_infra2': False,
                  'depth_module.infra_profile': context.perform_substitution(LaunchConfiguration('infra_profile')),
                  'depth_module.emitter_enabled': 0}
    elif camera == 'color':
        params = {'enable_color': True, 'enable_depth': False, 'enable_infra1': False, 'enable_infra2': False,
                  'rgb_camera.color_profile': context.perform_substitution(LaunchConfiguration('color_profile'))}
    else:
        raise RuntimeError(f"camera must be 'ir' or 'color', not {camera!r}")
    return [
        Node(package='realsense2_camera', executable='realsense2_camera_node', namespace='camera', name='camera',
             output='screen', parameters=[params]),
        Node(package='marker_detection', executable='detection_realsense', output='screen',
             parameters=[{'camera': camera,
                          'marker_id': ParameterValue(LaunchConfiguration('marker_id'), value_type=int),
                          'marker_length': ParameterValue(LaunchConfiguration('marker_length'), value_type=float),
                          'view': ParameterValue(LaunchConfiguration('view'), value_type=bool)}]),
    ]


def after_home(event, context):
    if context.perform_substitution(LaunchConfiguration('servo')).lower() != 'true':
        return []
    if event.returncode == 0:
        return [LogInfo(msg='Home reached: starting the visual servo.'), servo_node()]
    return [LogInfo(msg=f'Homing failed (exit {event.returncode}): visual servo NOT started.')]


def start_servo_without_home(context):
    if context.perform_substitution(LaunchConfiguration('servo')).lower() == 'true':
        return [servo_node()]
    return []


def robot_actions(context):
    port = context.perform_substitution(LaunchConfiguration('port'))
    users = port_users(port)
    if users:
        return [LogInfo(msg=f'ERROR: {port} is already used by process {users}: another bringup is running. '
                            'Stop it (Ctrl+C in its terminal) and launch again. Nothing was started.'),
                Shutdown(reason='robot port busy')]
    rviz = LaunchConfiguration('rviz')
    home = LaunchConfiguration('home')
    home_node = Node(package='visual_servo', executable='home_node', output='screen', condition=IfCondition(home))
    return [
        Node(package='twolink_control', executable='serial_node', output='screen',
             sigterm_timeout='25', sigkill_timeout='5',
             parameters=[{'port': LaunchConfiguration('port'),
                          'park_on_exit': ParameterValue(LaunchConfiguration('park'), value_type=bool),
                          'command_rate': ParameterValue(LaunchConfiguration('command_rate'), value_type=float),
                          'max_command_rate': ParameterValue(LaunchConfiguration('max_command_rate'),
                                                             value_type=float),
                          'state_rate': ParameterValue(LaunchConfiguration('state_rate'), value_type=float),
                          'publish_on_receive': ParameterValue(LaunchConfiguration('publish_on_receive'),
                                                               value_type=bool)}]),
        OpaqueFunction(function=camera_nodes),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                PathJoinSubstitution([FindPackageShare('twolink_gazebo'), 'launch', 'gazebo.launch.py'])),
            launch_arguments={'use_gazebo': 'false'}.items(),
            condition=IfCondition(rviz)),
        Node(package='twolink_gazebo', executable='joint_publisher.py', output='screen', condition=IfCondition(rviz)),
        OpaqueFunction(function=bag_recorder),
        home_node,
        RegisterEventHandler(OnProcessExit(target_action=home_node, on_exit=after_home)),
        OpaqueFunction(function=start_servo_without_home, condition=UnlessCondition(home)),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('port', default_value='/dev/ttyACM0', description='Serial port of the robot board'),
        DeclareLaunchArgument('rviz', default_value='false', description='Show the robot model in RViz'),
        DeclareLaunchArgument('record', default_value='false', description='Record a rosbag of the servo topics'),
        DeclareLaunchArgument('record_image', default_value='false',
                              description='With record:=true also record the IR image (about 23 MB/s)'),
        DeclareLaunchArgument('servo', default_value='false', description='Also start the visual servo controller'),
        DeclareLaunchArgument('home', default_value='true', description='Move to the home pose (0, pi/2) at start'),
        DeclareLaunchArgument('park', default_value='true',
                              description='On Ctrl+C move slowly back to the home pose (unwinds the cable) before exit'),
        DeclareLaunchArgument('bag_dir', default_value=os.path.join(BAG_ROOT, time.strftime('servo_%Y%m%d_%H%M%S')),
                              description='Output folder of the rosbag'),
        DeclareLaunchArgument('command_rate', default_value='50.0',
                              description='Joint-command rate to the robot in Hz (0 = stock 10 Hz; 50 chosen by the '
                                          'command rate sweep of 2026-11-30)'),
        DeclareLaunchArgument('max_command_rate', default_value='50.0',
                              description='Upper limit for command_rate, also when changed at run time'),
        DeclareLaunchArgument('state_rate', default_value='50.0',
                              description='Joint-state requests per second (10 = stock; 50 chosen by the state sweep '
                                          'of 2026-11-30)'),
        DeclareLaunchArgument('publish_on_receive', default_value='true',
                              description='Publish /robot_state as soon as the reply is decoded (false = stock, '
                                          'one request period late)'),
        DeclareLaunchArgument('camera', default_value='ir',
                              description='Image used for the marker: ir (left infrared, emitter off) or color'),
        DeclareLaunchArgument('infra_profile', default_value='848,480,60',
                              description='RealSense infrared stream width,height,fps (also 1280,720,30)'),
        DeclareLaunchArgument('color_profile', default_value='848,480,30',
                              description='RealSense colour stream width,height,fps (848 wide = full horizontal view)'),
        DeclareLaunchArgument('view', default_value='false',
                              description='Show the camera image with the detected marker in a window'),
        DeclareLaunchArgument('marker_length', default_value='0.06',
                              description='Measured side of the printed black marker square [m]'),
        DeclareLaunchArgument('marker_id', default_value='-1',
                              description='ArUco id to follow (-1 = the only marker in view)'),
        OpaqueFunction(function=robot_actions),
    ])
