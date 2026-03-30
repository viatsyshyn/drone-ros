import json
import os
import signal
import time
from functools import partial

import rclpy
from rclpy.node import Node
from std_msgs.msg import String

from .helpers.plot_file_helper import save_mismatch_to_file
from .helpers.paths import get_mission_settings_path


class MismatchLoggerNode(Node):
    def __init__(self):
        super().__init__('mismatch_logger')

        self.declare_parameter('drone_id', 'quadrotor')
        self.declare_parameter('drones_ids', ['quadrotor'])
        self.declare_parameter('mission_settings_path', str(get_mission_settings_path()))

        fallback_drone_id = self.get_parameter('drone_id').get_parameter_value().string_value
        drones_ids = list(self.get_parameter('drones_ids').get_parameter_value().string_array_value)
        mission_settings_path = self.get_parameter('mission_settings_path').get_parameter_value().string_value
        self.drones_ids = [d for d in drones_ids if d] or [fallback_drone_id]

        with open(mission_settings_path, 'r') as f:
            self.mission_settings = json.load(f)

        self.current_seed = self.mission_settings['seed']
        self.mission_type = self.mission_settings['mission_type']
        self.obstacles_count = self.mission_settings['obstacles_count']
        self.obstacles_distance = self.mission_settings['obstacles_distance']

        self.start_time_str = None
        self.position_mismatch = {drone_id: [] for drone_id in self.drones_ids}
        self.has_saved_this_episode = False

        for drone_id in self.drones_ids:
            self.create_subscription(
                String,
                f'/{drone_id}/mismatch_telemetry',
                partial(self.telemetry_callback, drone_id=drone_id),
                100,
            )

        self.create_subscription(String, '/start_time', self.start_time_callback, 10)
        self.create_subscription(String, '/global_mission_command', self.global_cmd_callback, 10)

        self.get_logger().info(f'Mismatch Logger started for drones: {self.drones_ids}')

    def telemetry_callback(self, msg: String, drone_id: str):
        try:
            data = json.loads(msg.data)
            self.position_mismatch[drone_id].append(data)
        except Exception as e:
            self.get_logger().error(f'Failed to parse telemetry: {e}')

    def start_time_callback(self, msg: String):
        self.start_time_str = msg.data
        self.get_logger().info(f'Received start time: {self.start_time_str}', throttle_duration_sec=2.0)

    def _save_episode_data(self):
        total_records = sum(len(records) for records in self.position_mismatch.values())
        self.get_logger().info(f'Saving {total_records} mismatch records...')

        while self.start_time_str is None:
            self.get_logger().info('Waiting for start time...', throttle_duration_sec=2.0)
            time.sleep(0.5)

        try:
            save_mismatch_to_file(
                self.current_seed,
                self.start_time_str,
                self.mission_type,
                self.obstacles_count,
                self.obstacles_distance,
                self.position_mismatch,
            )
            self.get_logger().info(f'Success! Data saved for seed {self.current_seed}.')
        except Exception as e:
            self.get_logger().error(f'Failed to save mismatch data to file: {e}')

        self.position_mismatch = {drone_id: [] for drone_id in self.drones_ids}
        self.current_seed += 1

    def global_cmd_callback(self, msg: String):
        if msg.data == 'RESET':
            self._save_episode_data()
        elif msg.data == 'SHUTDOWN':
            self.get_logger().info('[RX global_mission_command] SHUTDOWN triggered. Terminating node...')
            os.kill(os.getpid(), signal.SIGINT)


def main(args=None):
    rclpy.init(args=args)
    node = MismatchLoggerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info('Shutting down Mismatch Logger...')
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
