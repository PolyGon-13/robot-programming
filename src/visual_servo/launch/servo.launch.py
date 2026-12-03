import os
import time

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, LogInfo, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from visual_servo.paths import data_dir, repo_root


def nodes(context):
    value = context.perform_substitution
    params = {}
    for name in ('v_max', 'a_max', 'image_delay', 'state_delay', 'range_tau', 'lead_time', 'lag_tau', 'spread_hysteresis', 'parallel_deadband_deg'):
        text = value(LaunchConfiguration(name)).strip()
        if text:
            params[name] = float(text)
    actions = [Node(package='visual_servo', executable='servo_node', output='screen', parameters=[params])]
    if value(LaunchConfiguration('rerun')).lower() != 'true':
        return actions
    root = repo_root()
    python = os.path.join(root, '.venv-rerun', 'bin', 'python') if root else ''
    tool = os.path.join(root, 'src', 'visual_servo', 'tools', 'rerun_viz.py') if root else ''
    if not (os.path.exists(python) and os.path.exists(tool)):
        return actions + [LogInfo(msg='Rerun environment not found (.venv-rerun): visual servo started without Rerun.')]
    cmd = [python, '-W', 'ignore', tool, '--image-rate', value(LaunchConfiguration('image_rate'))]
    if value(LaunchConfiguration('viewer')).lower() != 'true':
        cmd.append('--no-viewer')
    save = value(LaunchConfiguration('save'))
    if save.lower() == 'true':
        os.makedirs(data_dir('rerun'), exist_ok=True)
        cmd += ['--save', data_dir('rerun', time.strftime('servo_%Y%m%d_%H%M%S.rrd'))]
    elif save and save.lower() != 'false':
        cmd += ['--save', save]
    return actions + [ExecuteProcess(cmd=cmd, output='screen', name='rerun_viz')]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('rerun', default_value='true', description='Open the Rerun view next to the controller'),
        DeclareLaunchArgument('viewer', default_value='true',
                              description='Open the Rerun viewer window (false: only save, needs save)'),
        DeclareLaunchArgument('save', default_value='false',
                              description='true = also save the Rerun recording in data/rerun/, or give a .rrd path'),
        DeclareLaunchArgument('image_rate', default_value='15', description='Camera images per second sent to Rerun'),
        DeclareLaunchArgument('v_max', default_value='', description='Controller speed limit (rad/s), empty = default'),
        DeclareLaunchArgument('a_max', default_value='', description='Controller acceleration limit, empty = default'),
        DeclareLaunchArgument('parallel_deadband_deg', default_value='',
                              description='Parallel error ignored by the spread (deg), empty = default 2.5'),
        DeclareLaunchArgument('spread_hysteresis', default_value='',
                              description='Keep the current compromise unless another is cheaper by this much (2.0 suggested, empty/0 = off)'),
        DeclareLaunchArgument('state_delay', default_value='',
                              description='Joint feedback latency (s) for capture-time alignment, empty = default'),
        DeclareLaunchArgument('image_delay', default_value='', description='Fallback marker delay (s) when the capture stamp is unusable, empty = default'),
        DeclareLaunchArgument('range_tau', default_value='', description='Distance filter time constant (s), empty = default'),
        DeclareLaunchArgument('lead_time', default_value='', description='Marker look-ahead (s), empty = default'),
        DeclareLaunchArgument('lag_tau', default_value='', description='Robot lag compensation (s), empty = default'),
        OpaqueFunction(function=nodes),
    ])
