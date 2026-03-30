"""
Episode Manager Node for UAV (ROS 2)

Manages the sequence of missions, resets, logging, and the MinesDetector.
"""

import os
import time
import json
import threading
from functools import partial
from datetime import datetime
import numpy as np
import socket

import rclpy
from rclpy.node import Node
from std_msgs.msg import String, Bool, Float64
from nav_msgs.msg import Odometry, Path
import signal

import sys


from .helpers.logger import CustomLogger
from .helpers.managers.mines_manager import MinesManager
from .helpers.paths import get_mines_config_path, get_mission_settings_path

# File saving helpers
from .helpers.plot_file_helper import (
    save_mines_positions_to_file,
    save_mines_with_names_to_file,
    save_mines_detections_to_file
)

VELOCITY_COEF = 1.554

class EpisodeManagerNode(Node):
    def __init__(self):
        super().__init__('episode_manager')

        self.declare_parameter('mission_settings_path', str(get_mission_settings_path()))
        self.declare_parameter('mines_path', str(get_mines_config_path()))
        self.declare_parameter('drones_ids', ['quadrotor'])
        
        self.settings_path = self.get_parameter('mission_settings_path').get_parameter_value().string_value
        self.mines_path = self.get_parameter('mines_path').get_parameter_value().string_value
        self.drones_ids = self.get_parameter('drones_ids').get_parameter_value().string_array_value

        # --- Publishers & Subscribers ---
        # Listen to the main drone's state to know when the mission ends
        for drone_id in self.drones_ids:
            self.create_subscription(String, f'/{drone_id}/mission_state', partial(self.mission_state_callback, name=f'{drone_id}'), 10)
            self.create_subscription(Bool, f'/{drone_id}/success', partial(self.mission_success_callback, name=f'{drone_id}'), 10)

        
        # Publisher to tell all drones to reset for the next episode
        self.mission_command_pub = self.create_publisher(String, '/global_mission_command', 10)
        self.start_high_pub = self.create_publisher(Bool, f'/start_high', 10)
        self.start_time_pub = self.create_publisher(String, f'/start_time', 10)
        self.episode_start_time_pub = self.create_publisher(Float64, f'/mission_start_time', 10)
        self.target_odom_pub = self.create_publisher(Odometry, f'/target/odom', 10)
        self.drones_states_pub = self.create_publisher(String, '/drones_states', 10)
        
        self.socket_thread_active = False
        self.init_sockets()
        # --- Load Settings ---
        with open(self.settings_path, "r") as f:
            self.mission_settings = json.load(f)

        self.seed = self.mission_settings["seed"]
        self.missions_count = self.mission_settings["missions_count"]
        self.mission_type = self.mission_settings["mission_type"]
        self.obstacles_count = self.mission_settings['obstacles_count']
        self.obstacles_distance = self.mission_settings['obstacles_distance']
        self.mines_count = self.mission_settings['mines_count']

        self.start_time_str = datetime.now().isoformat()
        self.successes = []
        self.times = []
        
        self.current_mission_state = "GROUNDED"
        self.episode_start_time = time.time()
        self.episode_completed = {drone_id : False for drone_id in self.drones_ids}

        self.drones_successes = {drone_id : None for drone_id in self.drones_ids}

        self.target_pos = [0, 0, 0]

        # --- Initialize External Modules ---
        self.logger = CustomLogger(self.mission_settings, 'LQR')
        self.logger.log_mission_initialization()

        self.mission_mines = MinesManager.load_mines(self.mines_path)
        self.mission_mines_with_names = MinesManager.load_mines_with_names(self.mines_path)

        # Start the episodic manager thread
        self.manager_thread = threading.Thread(target=self.episode_loop, daemon=True)
        self.manager_thread.start()


    def init_sockets(self):
        self.socket_thread_active = True
        self.pos_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.pos_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.pos_sock.bind(('127.0.0.1', 5008))
        self.pos_sock.settimeout(0.01)

        self.target_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.target_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.target_sock.bind(('127.0.0.1', 5007))
        self.target_sock.settimeout(0.01)

        threading.Thread(target=self.drone_socket_loop, daemon=True).start()
        threading.Thread(target=self.target_socket_loop, daemon=True).start()
    
    def drone_socket_loop(self):
        while self.socket_thread_active:
            try:
                data, _ = self.pos_sock.recvfrom(2048)
                msgs = json.loads(data.decode("utf-8"))
                
                # Create the dictionary to hold the fleet's state
                drones_states_dict = {}

                for msg in msgs:
                    d_id = msg["id"]
                   
                    # --- 2. Populate the dictionary for ALL drones (Converted to CM for your Mid-Level logic) ---
                    drones_states_dict[d_id] = {
                        "current_position": {
                            "x": float(msg["x"]) * 100.0, 
                            "y": float(msg["y"]) * 100.0, 
                            "z": float(msg["z"]) * 100.0
                        },
                        "current_orientation": {
                            "qw": float(msg["qw"]), 
                            "qx": float(msg["qx"]), 
                            "qy": float(msg["qy"]), 
                            "qz": float(msg["qz"])
                        },
                        "current_velocity": {
                            "vx": float(msg.get("vx", 0.0) / VELOCITY_COEF) * 100.0, 
                            "vy": float(msg.get("vy", 0.0) / VELOCITY_COEF) * 100.0, 
                            "vz": float(msg.get("vz", 0.0) / VELOCITY_COEF) * 100.0
                        }
                    }

                # --- 3. Publish the entire dictionary as a JSON string ---
                dict_msg = String()
                dict_msg.data = json.dumps(drones_states_dict)
                self.drones_states_pub.publish(dict_msg)

            except socket.timeout: pass
            except Exception: pass

    def target_socket_loop(self):
        # target_pos = [0, 0, 0]
        while self.socket_thread_active:
            try:
                data, _ = self.target_sock.recvfrom(1024)
                msg = json.loads(data.decode("utf-8"))
                self.target_pos[0] = msg["x"] * 100.0
                self.target_pos[1] = msg["y"] * 100.0
                self.target_pos[2] = msg["z"] * 100.0
                
            except socket.timeout: pass
            except Exception: break
        
    def publish_target_odom(self):
        odom_msg = Odometry()
        odom_msg.header.stamp = self.get_clock().now().to_msg()
        odom_msg.header.frame_id = "map"
        
        odom_msg.pose.pose.position.x = float(self.target_pos[0])
        odom_msg.pose.pose.position.y = float(self.target_pos[1])
        odom_msg.pose.pose.position.z = float(self.target_pos[2])
        # self.get_logger().info(f"Target odom published: {self.target_pos}", throttle_duration_sec=2.0)

        self.target_odom_pub.publish(odom_msg)

    def mission_state_callback(self, msg: String, name):
        if msg.data == 'END' and not self.episode_completed[name]:
            self.episode_completed[name] = True

    def mission_success_callback(self, msg: Bool, name):
        if self.drones_successes[name] is None:
            self.drones_successes[name] = msg.data

    def publish_global_command(self, cmd_str):
        msg = String()
        msg.data = cmd_str
        self.mission_command_pub.publish(msg)

    def publish_high_start(self, start_status: Bool):
        msg = Bool()
        msg.data = start_status
        self.get_logger().info(f"Start Status: {msg.data}")
        self.start_high_pub.publish(msg)

    def publish_start_time(self):
        msg = String()
        msg.data = self.start_time_str
        self.get_logger().info(f"Start Time: {msg.data}")
        self.start_time_pub.publish(msg)

    def publish_mission_start(self):
        msg = Float64()
        msg.data = self.episode_start_time
        self.get_logger().info(f"Episode Start Time: {msg.data}")
        self.episode_start_time_pub.publish(msg)

    def episode_loop(self):
        """Runs the sequential logic for multiple episodes."""
        time.sleep(6)
        self.publish_start_time()
        for i in range(self.missions_count):
            self.get_logger().info(f"=== Starting Mission {i + 1}/{self.missions_count} ===")
            self.episode_completed = {drone_id : False for drone_id in self.drones_ids}
            self.publish_high_start(True)
            self.episode_start_time = time.time()
            self.drones_successes = {drone_id : None for drone_id in self.drones_ids}
            self.publish_target_odom()
            self.publish_mission_start()
            
            # Wait for the High-Level Controller to reach the "END" state
            while (not all(list(self.episode_completed.values())) 
                   or any([success is None for success in list(self.drones_successes.values())]) is None):
                time.sleep(0.5)
            
            self.get_logger().info(f"Episode completed: {list(self.episode_completed.values())}")
            self.get_logger().info(f"Drones successes: {list(self.drones_successes.values())}")
            duration = time.time() - self.episode_start_time
            
            mission_success = all(list(self.drones_successes.values()))

            self.successes.append(mission_success)
            self.times.append(duration)
            
            self.get_logger().info(f"Mission {i+1} finished. Duration: {duration:.1f}s")

            # --- Logging & Saving ---
            self.logger.log_current_mission(
                i, self.seed, mission_success, duration, self.successes, 
                mines_enabled=False, mines_found=0, mines_overall=self.mines_count
            )

            threading.Thread(target=save_mines_positions_to_file,
                             args=(self.seed, self.start_time_str, self.mission_type, self.obstacles_count, self.obstacles_distance, self.mission_mines), 
                             daemon=True).start()
            threading.Thread(target=save_mines_with_names_to_file,
                             args=(self.seed, self.start_time_str, self.mission_type, self.obstacles_count, self.obstacles_distance, self.mission_mines_with_names), 
                             daemon=True).start()

            
            # NOTE: Path and mismatch data saving was removed here because those lived inside
            # the mid-level controller's memory. In ROS 2, the mid-level planner should handle 
            # its own logging upon receiving the 'END' state, or publish it.

            self.seed += 1
            
            # Reset Phase
            self.publish_global_command("RESET")
            self.publish_high_start(False)
            self.get_logger().info("Reset command broadcasted to fleet.")
            self.get_logger().info("Waiting 10 seconds before next mission...")
            time.sleep(10)


        self.get_logger().info("All missions completed.")
        self.logger.log_results(self.successes, self.times)
        self.publish_global_command("SHUTDOWN")

        time.sleep(1.0) 
        
        self.get_logger().info("Shutting down Episode Manager.")
        os.kill(os.getpid(), signal.SIGINT)

def main(args=None):
    rclpy.init(args=args)
    node = EpisodeManagerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Keyboard Interrupt. Shutting down Episode Manager.")
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
