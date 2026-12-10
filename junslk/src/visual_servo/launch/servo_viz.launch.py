"""Robot + camera + visual servo, visualised in RViz like tools/rerun_viz.py.

    ros2 launch visual_servo servo_viz.launch.py            # follow the marker
    ros2 launch visual_servo servo_viz.launch.py servo:=false   # view only, robot holds home
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command, FindExecutable, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare

PASS_THROUGH = ['port', 'servo', 'home', 'park', 'camera', 'marker_id', 'record', 'record_image', 'view']


def generate_launch_description():
    camera = LaunchConfiguration('camera')
    robot_description = ParameterValue(Command([
        FindExecutable(name='xacro'), ' ',
        PathJoinSubstitution([FindPackageShare('twolink_gazebo'), 'urdf', 'twolinkbot.urdf.xacro'])]), value_type=str)
    return LaunchDescription([
        DeclareLaunchArgument('port', default_value='/dev/ttyACM0'),
        DeclareLaunchArgument('servo', default_value='true', description='Start the visual servo controller'),
        DeclareLaunchArgument('home', default_value='true'),
        DeclareLaunchArgument('park', default_value='true'),
        DeclareLaunchArgument('camera', default_value='ir', description='ir or color'),
        DeclareLaunchArgument('marker_id', default_value='-1'),
        DeclareLaunchArgument('record', default_value='false'),
        DeclareLaunchArgument('record_image', default_value='false'),
        DeclareLaunchArgument('view', default_value='false', description='Extra OpenCV window from the detector'),
        DeclareLaunchArgument('plane_distance', default_value='0.12',
                              description='Distance of the image plane drawn inside the camera frustum (m)'),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                PathJoinSubstitution([FindPackageShare('visual_servo'), 'launch', 'bringup.launch.py'])),
            launch_arguments=[(name, LaunchConfiguration(name)) for name in PASS_THROUGH] + [('rviz', 'false')]),
        Node(package='robot_state_publisher', executable='robot_state_publisher', output='log',
             parameters=[{'robot_description': robot_description}]),
        Node(package='visual_servo', executable='rviz_viz', output='screen',
             parameters=[{'camera': camera,
                          'plane_distance': ParameterValue(LaunchConfiguration('plane_distance'), value_type=float)}]),
        Node(package='rviz2', executable='rviz2', output='log',
             arguments=['-d', PathJoinSubstitution([FindPackageShare('visual_servo'), 'config', 'servo_viz.rviz'])]),
    ])
