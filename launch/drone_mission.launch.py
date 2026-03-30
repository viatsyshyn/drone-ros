import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _as_bool(value: str) -> bool:
    return value.strip().lower() in ('1', 'true', 't', 'yes', 'y', 'on')


def _parse_drone_ids(raw_ids: str):
    return [drone_id.strip() for drone_id in raw_ids.split(',') if drone_id.strip()]


def _build_nodes(context, *args, **kwargs):
    use_multi = _as_bool(LaunchConfiguration('use_multi').perform(context))
    single_drone_id = LaunchConfiguration('drone_id').perform(context)
    multi_drone_ids = LaunchConfiguration('multi_drone_ids').perform(context)
    tcp_ip = LaunchConfiguration('tcp_ip').perform(context)
    base_tcp_port = int(LaunchConfiguration('base_tcp_port').perform(context))
    base_waypoints_port = int(LaunchConfiguration('base_waypoints_port').perform(context))
    base_core_index = int(LaunchConfiguration('base_core_index').perform(context))
    use_rl = _as_bool(LaunchConfiguration('use_rl').perform(context))
    sim_config_dir = LaunchConfiguration('sim_config_dir').perform(context).strip()

    obstacles_path = None
    mission_settings_path = None
    mines_path = None
    if sim_config_dir:
        obstacles_path = os.path.join(sim_config_dir, 'obstacles_positions.json')
        mission_settings_path = os.path.join(sim_config_dir, 'mission_settings.json')
        mines_path = os.path.join(sim_config_dir, 'mines_positions.json')

    if use_multi:
        drone_ids = _parse_drone_ids(multi_drone_ids)
    else:
        drone_ids = [single_drone_id.strip()]

    if not drone_ids:
        drone_ids = ['quadrotor']

    actions = []
    for i, drone_id in enumerate(drone_ids):
        tcp_port = base_tcp_port + (i * 100)
        waypoints_port = base_waypoints_port + i
        core_index = base_core_index - i

        mid_level_params = {
            'drone_id': drone_id,
            'waypoints_port': waypoints_port,
            'rl_enabled': use_rl,
        }
        high_level_params = {
            'drone_id': drone_id,
        }
        if obstacles_path:
            mid_level_params['obstacles_path'] = obstacles_path
            high_level_params['obstacles_path'] = obstacles_path

        actions.extend([
            Node(
                package='my_drone_pkg',
                executable='low_level_controller',
                name=f'low_level_controller_{drone_id}',
                output='screen',
                parameters=[{
                    'drone_id': drone_id,
                    'tcp_ip': tcp_ip,
                    'tcp_port': tcp_port,
                    'core_index': core_index,
                }],
            ),
            Node(
                package='my_drone_pkg',
                executable='mid_level_controller',
                name=f'mid_level_controller_{drone_id}',
                output='screen',
                parameters=[mid_level_params],
            ),
            Node(
                package='my_drone_pkg',
                executable='high_level_controller',
                name=f'high_level_controller_{drone_id}',
                output='screen',
                parameters=[high_level_params],
            ),
        ])

    mines_detector_params = []
    if mission_settings_path:
        mines_detector_params.append({'mission_settings_path': mission_settings_path})

    actions.append(
        Node(
            package='my_drone_pkg',
            executable='mines_detector_default',
            name='mines_detector_default',
            output='screen',
            parameters=mines_detector_params,
        )
    )

    episode_manager_params = [{'drones_ids': drone_ids}]
    if mission_settings_path:
        episode_manager_params.append({'mission_settings_path': mission_settings_path})
    if mines_path:
        episode_manager_params.append({'mines_path': mines_path})

    actions.append(
        Node(
            package='my_drone_pkg',
            executable='episode_manager',
            name='episode_manager',
            output='screen',
            parameters=episode_manager_params,
        )
    )

    mismatch_logger_params = [{'drones_ids': drone_ids}]
    if mission_settings_path:
        mismatch_logger_params.append({'mission_settings_path': mission_settings_path})

    actions.append(
        Node(
            package='my_drone_pkg',
            executable='mismatch_logger',
            name='mismatch_logger',
            output='screen',
            parameters=mismatch_logger_params,
        )
    )

    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('use_multi', default_value='false'),
        DeclareLaunchArgument('drone_id', default_value='quadrotor'),
        DeclareLaunchArgument('multi_drone_ids', default_value='quadrotor,quadrotor_01,quadrotor_02'),
        DeclareLaunchArgument('tcp_ip', default_value='127.0.0.1'),
        DeclareLaunchArgument('base_tcp_port', default_value='5762'),
        DeclareLaunchArgument('base_waypoints_port', default_value='5010'),
        DeclareLaunchArgument('base_core_index', default_value='20'),
        DeclareLaunchArgument('use_rl', default_value='false'),
        DeclareLaunchArgument('sim_config_dir', default_value=''),
        OpaqueFunction(function=_build_nodes),
    ])
