"""
High-Level Strategic Controller Node for UAV (ROS 2)
"""

import os
import json
import time
import math
import socket
import threading
import numpy as np
from scipy.spatial.transform import Rotation

import rclpy
from rclpy.node import Node
from std_msgs.msg import String, Bool, Float64
from geometry_msgs.msg import PoseStamped, Point
from nav_msgs.msg import Odometry, Path
import signal

from .helpers.trajectory.waypoints_planning_helpers import generate_trajectory_from_image
from .helpers.managers.obstacle_manager import ObstacleManager
from .helpers.paths import get_obstacles_config_path

# --- Constants ---
TACTICAL_UPDATE_INTERVAL_S = 0.5 
MAIN_MISSION_DURATION_S = 600 
TAKEOFF_ALTITUDE_CM = 500.0
TAKEOFF_TIME = 1.2

VELOCITY_COEF = 1.554

class HighLevelControllerNode(Node):
    def __init__(self):
        super().__init__('high_level_controller')

        self.declare_parameter('drone_id', 'quadrotor')
        self.declare_parameter('mission_type', 'FOLLOW_WAYPOINTS')
        self.declare_parameter('obstacles_path', str(get_obstacles_config_path()))
        
        self.drone_id = self.get_parameter('drone_id').get_parameter_value().string_value
        self.mission_type_to_run = self.get_parameter('mission_type').get_parameter_value().string_value
        obstacles_path = self.get_parameter('obstacles_path').get_parameter_value().string_value

        self.waypoints_pub = self.create_publisher(Path, f'/{self.drone_id}/target_waypoints', 10)
        self.mission_state_pub = self.create_publisher(String, f'/{self.drone_id}/mission_state', 10)
        self.arm_pub = self.create_publisher(Bool, f'/{self.drone_id}/arm_cmd', 10)
        self.success_pub = self.create_publisher(Bool, f'/{self.drone_id}/success', 10)

        self.mission_mode = 'GROUNDED'
        self.armed = False
        self.last_plan_time = 0.0
        self.main_mission_start_time = 0.0
        self.initial_start_time = time.time()
        
        self.current_pos = np.array([0.0, 0.0, 300.0])
        self.current_quat = [1.0, 0.0, 0.0, 0.0]
        self.target_pos = np.array([0.0, 0.0, TAKEOFF_ALTITUDE_CM])
        
        self.mid_level_reached_wp = False
        self.bump_check = False
        self.success = False
        self.success_sent = False
        self.socket_thread_active = False

        
        
        self.create_subscription(String, f'/drones_states', self.drones_states_callback, 10)
        self.create_subscription(Odometry, '/target/odom', self.target_odom_callback, 10)

        try:
            # self.obstacles = ObstacleManager.load_obstacles(obstacles_path)
            self.obstacles = ObstacleManager.load_obstacles_without_leaves(obstacles_path)
        except Exception as e:
            self.obstacles = []
            
        self.path_generated = False
        self.target_position_received = False
        self.mission_waypoints = []
        self.current_waypoint_index = 0

        self.create_subscription(Bool, f'/{self.drone_id}/waypoint_reached', self.wp_reached_callback, 10)
        self.create_subscription(Bool, f'/{self.drone_id}/arm_status', self.arm_status_callback, 10)
        self.is_armed_feedback = False

        time.sleep(5)

        self.takeoff_timer = None

        # Listen for episode restarts
        self.create_subscription(String, '/global_mission_command', self.global_cmd_callback, 10)
        
        self.started = False
        self.create_subscription(Bool, f'/start_high', self.start_status_callback, 10)
        self.create_subscription(Bool, f'/{self.drone_id}/reset', self.reset_callback, 10)
        self.create_subscription(Float64, f'/mission_start_time', self.mission_start_time_callback, 10)

        # self.timer = self.create_timer(1.0 / 15.0, self.control_loop)
        self.timer = self.create_timer(1.0 / 15.0, self.control_loop)
        

    def drones_states_callback(self, msg: String):
        """
        Decodes the JSON string containing all drones' states and extracts 
        friendly drones for dynamic obstacle avoidance.
        """
        try:
            drones_states = json.loads(msg.data)
                        
            # Extract position and velocity for everyone EXCEPT this drone
            for d_id, state in drones_states.items():
                pos = state.get("current_position", {})
                vel = state.get("current_velocity", {})
                orient = state.get("current_orientation", {})
                if d_id == self.drone_id:
                    self.current_pos[0] = pos.get("x", 0.0)
                    self.current_pos[1] = pos.get("y", 0.0)
                    self.current_pos[2] = pos.get("z", 0.0)

                    self.current_quat = [orient.get("qw", 0.0), orient.get("qx", 0.0), orient.get("qy", 0.0), orient.get("qz", 0.0)]
            # Update the state variable used when launching the planner worker
            
        except json.JSONDecodeError:
            self.get_logger().error("Failed to decode /drones_states JSON.")
        except Exception as e:
            self.get_logger().error(f"Error processing /drones_states: {e}")


    def target_socket_loop(self):
        while self.socket_thread_active:
            try:
                data, _ = self.target_sock.recvfrom(1024)
                msg = json.loads(data.decode("utf-8"))
                self.target_pos[0] = msg["x"] * 100.0
                self.target_pos[1] = msg["y"] * 100.0
                self.target_pos[2] = msg["z"] * 100.0
                self.target_position_received = True
            except socket.timeout: pass
            except Exception: pass

    def stop_sockets(self):
        self.socket_thread_active = False
        if hasattr(self, 'pos_sock'): self.pos_sock.close()
        if hasattr(self, 'target_sock'): self.target_sock.close()

    # --- ROS 2 CALLBACKS ---
    def arm_status_callback(self, msg: Bool):
        if self.is_armed_feedback != msg.data:
            self.get_logger().info(f"[RX arm_status] {msg.data}")
            self.is_armed_feedback = msg.data
    
    def start_status_callback(self, msg: Bool):
        if self.started != msg.data:
            self.get_logger().info(f"[RX start_status] {msg.data}")
            self.started = msg.data
    
    def odom_callback(self, msg: Odometry):
        self.current_pos[0] = msg.pose.pose.position.x * 100.0 
        self.current_pos[1] = msg.pose.pose.position.y * 100.0
        self.current_pos[2] = msg.pose.pose.position.z * 100.0
        self.current_quat = [msg.pose.pose.orientation.w, msg.pose.pose.orientation.x, msg.pose.pose.orientation.y, msg.pose.pose.orientation.z]
        self.get_logger().info(f"[RX odom] Z: {self.current_pos[2]:.1f}", throttle_duration_sec=2.0)

    def target_odom_callback(self, msg: Odometry):
        self.target_pos[0] = msg.pose.pose.position.x
        self.target_pos[1] = msg.pose.pose.position.y
        self.target_pos[2] = msg.pose.pose.position.z
        self.target_position_received = True

    def wp_reached_callback(self, msg: Bool):
        self.mid_level_reached_wp = msg.data

    # --- PUBLISHERS & LOGIC ---
    def publish_waypoints(self, wps_list):
        path_msg = Path()
        path_msg.header.stamp = self.get_clock().now().to_msg()
        path_msg.header.frame_id = "map"
        for wp in wps_list:
            pose = PoseStamped()
            pose.header = path_msg.header
            pose.pose.position.x = float(wp['x'] / 100.0) 
            pose.pose.position.y = float(wp['y'] / 100.0)
            pose.pose.position.z = float(wp['alt'] / 100.0)
            path_msg.poses.append(pose)
        
        self.waypoints_pub.publish(path_msg)

    def set_arm_state(self, state: bool):
        self.get_logger().info(f"[TX arm_cmd] {state}")
        msg = Bool()
        msg.data = state
        self.arm_pub.publish(msg)

    def publish_mission_state(self):
        msg = String()
        msg.data = self.mission_mode
        self.mission_state_pub.publish(msg)

    def publish_mission_success(self):
        msg = Bool()
        msg.data = self.success
        self.success_pub.publish(msg)

    def control_loop(self):
        if not self.started:
            self.get_logger().info("Waiting...", throttle_duration_sec=1.0)
            self.mission_mode = 'GROUNDED'
            return

        current_time = time.time()
        self.publish_mission_state()

        if self.mission_mode == 'END':
            if not self.success_sent:
                self.publish_mission_success()
                self.success_sent = True
            return

        if self.mission_mode == 'GROUNDED':
            if not self.armed:
                self.set_arm_state(True)
                self.armed = True
                self.initial_start_time = current_time
            
            if self.is_armed_feedback:
                if not self.target_position_received:
                    self.get_logger().warning("Armed, waiting for target...", throttle_duration_sec=2.0)
                    return
                
                if not self.path_generated:
                    script_dir = os.path.dirname(os.path.abspath(__file__))
                    waypoints_dict = generate_trajectory_from_image(
                        map_image_path=f"{script_dir}/helpers/trajectory/images/drone_trajectory_experimental.png",
                        map_bounds=[[500, -10000], [20500, 10000]],
                        start=np.array([0, 0, 300]), target=self.target_pos, step_dist=1000
                    )
                    
                    if self.drone_id == "quadrotor": 
                        self.mission_waypoints = waypoints_dict["leader"]
                    elif self.drone_id == "quadrotor_01": 
                        self.mission_waypoints = waypoints_dict["left"]
                    else: 
                        self.mission_waypoints = waypoints_dict["right"]
                        
                    self.path_generated = True

                self.mission_mode = 'TAKEOFF'
                self.mid_level_reached_wp = False 
                self.get_logger().info("Transitioning to TAKEOFF")
                self.takeoff_timer = time.time()

        elif self.mission_mode == 'TAKEOFF':
            if time.time() - self.takeoff_timer > 1.3:
                self.mission_mode = self.mission_type_to_run
                self.main_mission_start_time = current_time
                self.last_plan_time = 0.0
                self.mid_level_reached_wp = False
                self.get_logger().info(f"Takeoff Reached! Transitioning to {self.mission_type_to_run}")
                
        elif self.mission_mode == 'FOLLOW_TARGET':
            if current_time - self.main_mission_start_time > MAIN_MISSION_DURATION_S:
                self.set_arm_state(False)
                self.mission_mode = 'END'
                return
            if current_time - self.last_plan_time > TACTICAL_UPDATE_INTERVAL_S:
                wp = [{'x': self.target_pos[0], 'y': self.target_pos[1], 'alt': self.target_pos[2]}]
                self.publish_waypoints(wp)
                self.last_plan_time = current_time
            if self.mid_level_reached_wp and not self.bump_check:
                self.success = True
                self.get_logger().info("Target reached!")

        elif self.mission_mode == 'FOLLOW_WAYPOINTS':
            if current_time - self.main_mission_start_time > MAIN_MISSION_DURATION_S:
                self.set_arm_state(False)
                self.mission_mode = 'END'
                return

            if self.mid_level_reached_wp:
                self.current_waypoint_index += 1
                self.last_plan_time = 0.0
                self.mid_level_reached_wp = False 

                if self.current_waypoint_index >= len(self.mission_waypoints):
                    self.mission_mode = 'END'
                    self.success = True
                    self.current_waypoint_index = len(self.mission_waypoints) - 1
                    self.end_time = time.time()
                    self.get_logger().info(f"Success! Time: {self.end_time - self.main_mission_start_time} s")

            self.current_waypoint_index = min(self.current_waypoint_index, len(self.mission_waypoints) - 1)

            if current_time - self.last_plan_time > TACTICAL_UPDATE_INTERVAL_S:
                guidance_wp = self.mission_waypoints[self.current_waypoint_index]
                goal_index = min(self.current_waypoint_index + 1, len(self.mission_waypoints)- 1)
                goal_wp = self.mission_waypoints[goal_index]
                
                mapped_waypoints = [
                    {'x': guidance_wp[0], 'y': guidance_wp[1], 'alt': guidance_wp[2]},
                    {'x': goal_wp[0], 'y': goal_wp[1], 'alt': goal_wp[2]}
                ]
                self.publish_waypoints(mapped_waypoints)
                self.last_plan_time = current_time

        elif self.mission_mode == 'LANDING':
            wp = [{'x': self.current_pos[0], 'y': self.current_pos[1], 'alt': 0.0}]
            self.publish_waypoints(wp)
            self.mission_mode = 'AWAIT_LANDING_COMPLETE'

        elif self.mission_mode == 'AWAIT_LANDING_COMPLETE':
            if self.mid_level_reached_wp:
                self.set_arm_state(False)
                self.mission_mode = 'END'

    def reset_callback(self, msg: Bool):
        if msg.data == True and self.mission_mode != "GROUNDED":
            self.mission_mode = 'END'
    
    def mission_start_time_callback(self, msg: Float64):
        # if self.mission != msg.data:
        self.get_logger().info(f"Received Episode Start Time: {msg.data}")
        self.main_mission_start_time = msg.data

    def global_cmd_callback(self, msg: String):
        if msg.data == "RESET":
            self.get_logger().info("[RX global_mission_command] RESET triggered. Returning to GROUNDED.")
            self.mission_mode = 'GROUNDED'
            self.armed = False
            self.path_generated = False
            self.target_position_received = False
            self.mid_level_reached_wp = False
            self.is_armed_feedback = False
            self.success = False
            self.success_sent = False
            self.current_waypoint_index = 0
            self.mission_waypoints = []
            
            # Failsafe the physical motors
            self.set_arm_state(False)
            self.initial_start_time = time.time()
        elif msg.data == "SHUTDOWN":
            self.get_logger().info("[RX global_mission_command] SHUTDOWN triggered. Terminating node...")
            # Send a Ctrl+C signal to this node's own process to trigger a clean exit
            os.kill(os.getpid(), signal.SIGINT)

def main(args=None):
    rclpy.init(args=args)
    node = HighLevelControllerNode()
    try: rclpy.spin(node)
    except KeyboardInterrupt: pass
    finally:
        node.set_arm_state(False)
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__': main()
