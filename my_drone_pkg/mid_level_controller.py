"""
Mid-Level Tactical Controller Node for UAV (ROS 2)

Listens for strategic waypoints, generates collision-free Catmull-Rom splines 
using D* Lite in a background process, and publishes setpoints to the Low-Level Controller.
"""
import os
import time
import math
import threading
import numpy as np
from multiprocessing import Process, Queue, Manager
from scipy.ndimage import distance_transform_edt
import socket
import json
import signal

import rclpy
from rclpy.node import Node
from std_msgs.msg import String, Bool, Float32, Float64
from nav_msgs.msg import Odometry, Path
from geometry_msgs.msg import PoseStamped

# INFO: Custom Imports (Ensure these are in your package/PYTHONPATH)
from .helpers.trajectory.grid import Grid3D
from .helpers.trajectory.dstar_lite import DStarLitePlanner
from .helpers.trajectory.trajectory_helper import catmull_rom_spline, generate_trajectory_from_spline, rasterize_cylinders_into_grid
from .helpers.trajectory.mid_level_pathing import (
    calculate_dynamic_hazards,
    get_nearest_obstacles as filter_nearest_obstacles,
    greedy_path_shortcut as greedy_shortcut,
    line_segment_collides as path_segment_collides,
    theta_star_shortcut as theta_shortcut,
)
from .helpers.managers.obstacle_manager import ObstacleManager
from .rl.controller_logic import RLPlannerLogic
from .helpers.paths import get_obstacles_config_path


CRUISE_SPEED_CM_S_LIST = [
    {
        "value": 100,
        "timestamp": 10
    },
    {
        "value": 200,
        "timestamp": 20
    },
    {
        "value": 400,
        "timestamp": 30
    },
    # {
    #     "value": 800,
    #     "timestamp": 40
    # }
]
TRAJECTORY_TIMESTEP = 0.1

class MidLevelPlannerNode(Node):
    def __init__(self):
        super().__init__('mid_level_controller')

        # --- Parameters ---
        self.declare_parameter('drone_id', 'quadrotor')
        self.declare_parameter('obstacles_path', str(get_obstacles_config_path()))
        self.declare_parameter('waypoints_port', 5010) # <-- NEW PARAMETER
        self.declare_parameter('rl_enabled', False)

        self.drone_id = self.get_parameter('drone_id').get_parameter_value().string_value
        self.obstacles_path = self.get_parameter('obstacles_path').get_parameter_value().string_value
        self.waypoints_port = self.get_parameter('waypoints_port').get_parameter_value().integer_value
        self.rl_enabled = self.get_parameter('rl_enabled').get_parameter_value().bool_value
        # --- UDP Socket Setup ---
        self.ip = "127.0.0.1"
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

        # --- Publishers ---
        # Tells High-Level we reached the target
        self.reached_pub = self.create_publisher(Bool, f'/{self.drone_id}/waypoint_reached', 10)
        # Tells Low-Level where to go right now
        self.desired_odom_pub = self.create_publisher(Odometry, f'/{self.drone_id}/desired_odom', 10)
        self.current_odom_pub = self.create_publisher(Odometry, f'/{self.drone_id}/odom', 10)
        self.reset_pub = self.create_publisher(Bool, f'/{self.drone_id}/reset', 10)

        # --- Subscribers ---
        # self.create_subscription(Odometry, f'/{self.drone_id}/odom', self.odom_callback, 10)
        self.create_subscription(Path, f'/{self.drone_id}/target_waypoints', self.waypoints_callback, 10)
        self.create_subscription(String, f'/{self.drone_id}/mission_state', self.mission_state_callback, 10)
        self.create_subscription(Float32, f'/{self.drone_id}/yaw', self.yaw_callback, 10)
        # Listen for global episode restarts
        self.create_subscription(String, '/global_mission_command', self.global_cmd_callback, 10)
        self.create_subscription(String, '/drones_states', self.drones_states_callback, 10)
        self.create_subscription(Float64, f'/mission_start_time', self.mission_start_time_callback, 10)

        # --- State Variables ---
        self.mission = "GROUNDED"
        self.mode = 'HOLD'
        self.target_reached_tolerance_cm = 70.0
        self.safety_radius_cm = 30.0

        self.current_position = {'x': 0.0, 'y': 0.0, 'z': 0.0}
        self.previous_position = {'x': 0.0, 'y': 0.0, 'z': 0.0}
        self.current_orientation = {"qw": 1, 'qx': 0, 'qy': 0, 'qz': 0}
        self.current_velocity = {"vx": 0.0, "vy": 0.0, "vz": 0.0}
        self.start_yaw = -90

        self.waypoints = []
        self.mission_trajectory = []
        self.raw_mission_trajectory = []
        self.mission_start_time = 0.0

        self.friendly_drones = [] # For dynamic obstacle avoidance (Expand via TF or topics later)
        
        try:
            self.obstacles = ObstacleManager.load_obstacles(self.obstacles_path)
        except Exception as e:
            self.get_logger().warn(f"Failed to load obstacles: {e}")
            self.obstacles = []

        # --- Multiprocessing Setup ---
        self.started_generation = False
        self.queue = Queue()
        self.raw_trajectory_queue = Queue()
        self.manager = Manager()
        self.shared_data = self.manager.dict()
        self.shared_data['all_shortcut_sessions'] = self.manager.list()
        self.shared_data['planner'] = None

        self.trajectory_check = True
        self.forced_check = False
        self.double_replanning = False
        self.current_goal = None
        self.previous_goal = None
        self.current_yaw = self.start_yaw
        self.main_mission_start_time = None

        self.rl_logic = RLPlannerLogic(self, self.rl_enabled)


        # (Add this below your other publishers)
        self.mismatch_pub = self.create_publisher(String, f'/{self.drone_id}/mismatch_telemetry', 10)
        self.iteration_count = 0

        # --- Tactical Loop ---
        self.timer = self.create_timer(1.0 / 15.0, self.tactical_cycle)
        self.get_logger().info(f"Mid-Level Planner started for {self.drone_id}")


    def send_waypoints(self, addr, waypoints):
        def sender():
            try:
                # Convert waypoints to list of dicts with standard Python floats
                data = [{"x": float(pos[0]), "y": float(pos[1]), "z": float(pos[2]), "yaw": float(pos[3])} for pos in waypoints]

                msg = json.dumps(data).encode("utf-8")
                self.sock.sendto(msg, addr)
            except socket.timeout:
                pass
            except Exception as e:
                pass

        threading.Thread(target=sender, daemon=True).start()

    def drones_states_callback(self, msg: String):
        """
        Decodes the JSON string containing all drones' states and extracts 
        friendly drones for dynamic obstacle avoidance.
        """
        try:
            drones_states = json.loads(msg.data)
            
            friendly_drones_list = []
            
            # Extract position and velocity for everyone EXCEPT this drone
            for d_id, state in drones_states.items():
                pos = state.get("current_position", {})
                orient = state.get("current_orientation", {})
                vel = state.get("current_velocity", {})

                if d_id == self.drone_id:
                    self.current_position['x'] = pos.get("x", 0.0)
                    self.current_position['y'] = pos.get("y", 0.0)
                    self.current_position['z'] = pos.get("z", 0.0)

                    self.current_orientation['qw'] = orient.get("qw", 0.0)
                    self.current_orientation['qx'] = orient.get("qx", 0.0)
                    self.current_orientation['qy'] = orient.get("qy", 0.0)
                    self.current_orientation['qz'] = orient.get("qz", 0.0)

                    self.current_velocity['vx'] = vel.get("vx", 0.0)
                    self.current_velocity['vy'] = vel.get("vy", 0.0)
                    self.current_velocity['vz'] = vel.get("vz", 0.0)
                else:
                    friendly_drones_list.append({
                        "pos": [pos.get("x", 0.0), pos.get("y", 0.0), pos.get("z", 0.0)],
                        "vel": [vel.get("vx", 0.0), vel.get("vy", 0.0), vel.get("vz", 0.0)]
                    })
            
            # Update the state variable used when launching the planner worker
            self.friendly_drones = friendly_drones_list
            
        except json.JSONDecodeError:
            self.get_logger().error("Failed to decode /drones_states JSON.")
        except Exception as e:
            self.get_logger().error(f"Error processing /drones_states: {e}")

    # --- Callbacks ---
    def odom_callback(self, msg: Odometry):
        self.current_position['x'] = msg.pose.pose.position.x * 100.0
        self.current_position['y'] = msg.pose.pose.position.y * 100.0
        self.current_position['z'] = msg.pose.pose.position.z * 100.0

        self.current_orientation['qw'] = msg.pose.pose.orientation.w
        self.current_orientation['qx'] = msg.pose.pose.orientation.x
        self.current_orientation['qy'] = msg.pose.pose.orientation.y
        self.current_orientation['qz'] = msg.pose.pose.orientation.z

        self.current_velocity['vx'] = msg.twist.twist.linear.x * 100.0
        self.current_velocity['vy'] = msg.twist.twist.linear.y * 100.0
        self.current_velocity['vz'] = msg.twist.twist.linear.z * 100.0
        # self.get_logger().info(f"[RX odom] Planner internal Z: {self.current_position['z']:.1f}", throttle_duration_sec=2.0)

    def mission_state_callback(self, msg: String):
        self.mission = msg.data

    def yaw_callback(self, msg: Float32):
        self.current_yaw = msg.data

    def waypoints_callback(self, msg: Path):
        """Receives new mission from High-Level Controller and triggers D*"""
        # self.get_logger().info(f"[RX target_waypoints] Received {len(msg.poses)} points")
        new_waypoints = []
        for pose in msg.poses:
            new_waypoints.append({
                'x': pose.pose.position.x * 100.0,
                'y': pose.pose.position.y * 100.0,
                'alt': pose.pose.position.z * 100.0
            })
        
        self.waypoints = new_waypoints
        
        if self.trajectory_check or self.forced_check:
            self.generate_mission_trajectory()

    def set_reset_state(self, reset: Bool):
        msg = Bool()
        msg.data = reset
        self.reset_pub.publish(msg)
    
    # --- Path Planning ---
    def generate_mission_trajectory(self):
        if not self.started_generation:
            self.started_generation = True
            
            self.previous_goal = self.current_goal
            # --- Gather all necessary data to send to the worker ---
            # The worker process cannot access 'self', so we must pass everything it needs.
            
            # Get current state
            current_pos_values = list(self.current_position.values())
            waypoints_list = [wp for wp in self.waypoints]

            # Get obstacles
            nearest_obstacles, nearest_obstacles_distances = self.get_nearest_obstacles()
            friendly_drones_list = self.friendly_drones
            # Get parameters
            safety_radius_cm = getattr(self, 'safety_radius_cm', 100)

            if self.rl_enabled:
                goal_wp = waypoints_list[-1]
                self.rl_logic.update_velocity(nearest_obstacles, nearest_obstacles_distances, goal_wp)
                self.current_goal = waypoints_list[-1]

            if self.previous_goal is None or self.previous_goal != self.current_goal:
                self.shared_data["planner"] = None
                self.grid = None
                self.double_replanning = True

            if self.grid is None:
                start_w = np.array(current_pos_values)
                path_waypoints = [start_w] + [np.array([wp['x'], wp['y'], wp['alt']]) for wp in waypoints_list]
                
                all_hazards = nearest_obstacles

                # --- Build the grid (same logic as before) ---
                all_points = list(path_waypoints) + [h[0] for h in all_hazards]
                pts = np.vstack(all_points)
                margin = 300
                min_pt, max_pt = np.min(pts, axis=0) - margin, np.max(pts, axis=0) + margin * 2
                cell_size = safety_radius_cm * 2
                # cell_size = 100
                grid_min = min_pt - cell_size
                spans = max_pt - min_pt + 2 * cell_size
                nx, ny, nz = (int(math.ceil(s / cell_size)) for s in spans)

                self.grid = Grid3D(grid_min.tolist(), (nx, ny, nz), cell_size)

            # Spawn Worker Process
            process = Process(target=self.generate_mission_worker,
                              args=(self.shared_data, self.queue, self.raw_trajectory_queue, current_pos_values, waypoints_list,
                                    nearest_obstacles, friendly_drones_list, safety_radius_cm, self.raw_mission_trajectory))
            process.start()

    @staticmethod
    def line_segment_collides(p1, p2, obstacles, safety_radius):
        return path_segment_collides(p1, p2, obstacles, safety_radius)
    
    def theta_star_shortcut(self, path, obstacles, safety_radius):
        return theta_shortcut(path, obstacles, safety_radius)
    
    def greedy_path_shortcut(self, original_path, path, obstacles, safety_radius):
        return greedy_shortcut(original_path, path, obstacles, safety_radius)
   
    def _calculate_dynamic_hazards(self, friendly_drones_list, safety_radius_cm):
        return calculate_dynamic_hazards(friendly_drones_list, safety_radius_cm)
    
    def generate_mission_worker(self, shared_data, queue, raw_trajectory_queue, current_position_values, waypoints_list,
                                nearest_obstacles, friendly_drones_list, safety_radius_cm, prev_trajectory):
        """
        This function runs in a separate process to perform heavy path planning.
        It accesses and updates a persistent D* Lite planner via a shared dictionary.
        """
        start_time = time.time()
        # --- Reconstruct the state needed for planning ---
        start_w = np.array(current_position_values)
        path_waypoints = [start_w] + [np.array([wp['x'], wp['y'], wp['alt']]) for wp in waypoints_list]
        
        if not self.rl_enabled:
            all_hazards = nearest_obstacles
        
            dynamic_hazards = self._calculate_dynamic_hazards(friendly_drones_list, safety_radius_cm)
            all_hazards.extend(dynamic_hazards)

            grid = self.grid

            rasterize_cylinders_into_grid(grid, all_hazards, safety_radius_cm) # Assume rasterize is available
            clearance_grid = distance_transform_edt(~grid.occ, sampling=grid.cell_size)

            z_indices = np.arange(grid.dims[2])
            # Calculate the world height for each Z-index
            heights_1d = grid.origin[2] + (z_indices + 0.5) * grid.cell_size
            # Broadcast this 1D array of heights into a full 3D grid
            height_grid = np.broadcast_to(heights_1d.reshape(1, 1, -1), grid.dims)
            # --- D* LITE PLANNER: INITIALIZE OR REPLAN ---
            def find_nearest_safe_cell(target_idx, reference_idx=None):
                """
                Checks if target is safe. If unsafe, iteratively projects forward 
                (away from reference) by 3 cells until safe or out of bounds.
                """
                # Helper to determine safety
                def is_safe(idx):
                    if not grid.in_bounds(idx): return False
                    
                    return (not grid.occ[idx]) and (clearance_grid[idx] >= 100)

                # Return immediately if safe
                if is_safe(target_idx):
                    return target_idx, 0

                if reference_idx is None:
                    return target_idx, 0 # Cannot project without reference

                # Calculate Direction
                vec = np.array(target_idx) - np.array(reference_idx)
                dist = np.linalg.norm(vec)
                if dist < 1e-6: return target_idx, 0
                
                direction = vec / dist
                step_size_cells = 3.0 
                max_attempts = 20 

                # Iterative Projection Loop
                for i in range(1, max_attempts + 1):
                    current_step_dist = step_size_cells * i
                    move_vec = direction * current_step_dist
                    new_pos_float = np.array(target_idx) + move_vec
                    candidate_idx = tuple(np.round(new_pos_float).astype(int))

                    if not grid.in_bounds(candidate_idx):
                        print(f"{candidate_idx}: grid out of bounds, cannot move target")
                        return target_idx, 0 # Out of bounds, revert
                    
                    if is_safe(candidate_idx):
                        # print(f"Snapping: Moved unsafe target forward {current_step_dist} cells.")
                        return candidate_idx, current_step_dist
                
                return target_idx, 0 # Fallback

            penalties = {'height': 30.0, 'proximity': 50.0, 'clearance': 25.0, 'angle': 1.25, 'backward': 1.5, 'guidance': 1.5, 'consistency': 100}

            # Initialize the grid with a default penalty of 1.0 (no penalty)
            clearance_incentive_grid = np.ones(grid.dims, dtype=np.float32)
            clearance_penalty_weight = penalties['clearance']

            nx, ny, nz = grid.dims
            for ix in range(nx):
                for iy in range(ny):
                    # Find the Z-index of the first obstacle from the top down in this column
                    first_obstacle_z = -1
                    for iz in range(nz - 1, -1, -1):
                        if grid.occ[ix, iy, iz]:
                            first_obstacle_z = iz
                            break
                    
                    # If an obstacle was found in this column...
                    if first_obstacle_z != -1:
                        #...apply a penalty to all cells below it.
                        for iz in range(first_obstacle_z):
                            # The penalty is higher the closer the cell is to the obstacle above it
                            z_offset = first_obstacle_z - iz
                            if z_offset <= 4: # Only apply penalty for up to 4 cells below
                                clearance_incentive_grid[ix, iy, iz] += clearance_penalty_weight / z_offset


            # INFO: D* PLANNING
            planner = shared_data['planner']

            raw_start_idx = grid.world_to_idx(start_w)
            
            # Original requested Goal and Guidance
            raw_goal_w = path_waypoints[-1]
            raw_guidance_w = path_waypoints[1]
            
            raw_goal_idx = grid.world_to_idx(raw_goal_w)
            raw_guidance_idx = grid.world_to_idx(raw_guidance_w)

            # Snap Goal and Guidance using Start as the "Reference" (Back) point
            safe_goal_idx, step_distance = find_nearest_safe_cell(raw_goal_idx, reference_idx=raw_start_idx)
            safe_guidance_idx, _ = find_nearest_safe_cell(raw_guidance_idx, reference_idx=raw_start_idx)

            # Convert back to World Coordinates for the Planner API
            goal_w = raw_goal_w.copy()
            goal_w[0] += step_distance * 100
            guidance_point_w = grid.idx_to_world_center(safe_guidance_idx)

            goal_w_planner = grid.idx_to_world_center(safe_goal_idx)

            if planner is None:
                # First run: Initialize the D* Lite planner
                planner = DStarLitePlanner(grid, clearance_grid, height_grid, clearance_incentive_grid, start_w, goal_w_planner, guidance_point_w, safety_radius_cm, penalties, prev_trajectory)
            else:
                # Subsequent runs: Update the existing planner
                planner.update_start(start_w)
                planner.clearance_grid = clearance_grid
                planner.height_grid = height_grid
                planner.clearance_incentive_grid = clearance_incentive_grid
                planner.update_history_path(prev_trajectory)

            # # --- Compute the path ---

            # INFO: USING DIRECT SEGMENT IF WAY CLEAR
            if self.line_segment_collides(start_w, goal_w, all_hazards, safety_radius_cm):
                raw_path, calculated_points = planner.plan()
            else:
                raw_path = [start_w, goal_w]
            shared_data['planner'] = planner
            # INFO: END OF D* PLANNING

            if raw_path is None:
                print("[Worker] Path planner failed; using direct segment.")
                raw_path = [start_w, goal_w]
        
        else:
            goal_w = path_waypoints[-1]
            orientation = [self.current_orientation["qw"], self.current_orientation["qx"], self.current_orientation["qy"], self.current_orientation["qz"]]
            raw_path, debug_info = self.rl_logic.generate_raw_rl_path(start_w, goal_w, orientation)


        raw_path[-1] = goal_w.copy()
        # raw_path[-1] = path_waypoints[-1].copy()
        raw_path = np.concat((path_waypoints[:1], raw_path))
        
        raw_trajectory_queue.put(raw_path)
        
        if not self.rl_enabled:
            greedy_waypoints = self.theta_star_shortcut(raw_path, all_hazards, safety_radius_cm)       
            spline_pts = catmull_rom_spline(np.array(greedy_waypoints), num_points=100)
        else:
            spline_pts = catmull_rom_spline(np.array(raw_path), num_points=100)
            

        spline_pts = np.concat((np.array(path_waypoints[:1]), spline_pts[1:], np.array([goal_w])))

        current_yaw = self.current_yaw

        current_speed = None

        if self.main_mission_start_time is not None:
            for speed in CRUISE_SPEED_CM_S_LIST:
                if time.time() - self.main_mission_start_time <= speed['timestamp']:
                    current_speed = speed["value"]
                    break
        else:
            current_speed = CRUISE_SPEED_CM_S_LIST[0]["value"]

        if current_speed is None:
            current_speed = CRUISE_SPEED_CM_S_LIST[-1]["value"]
        # self.get_logger().info(f"Current speed: {current_speed}", throttle_duration_sec=2.0)
        current_trajectory = generate_trajectory_from_spline(spline_pts, self.start_yaw, TRAJECTORY_TIMESTEP, current_speed, current_yaw, start_time=0.0)

        queue.put(current_trajectory)

    def get_nearest_obstacles(self, k=30):
        return filter_nearest_obstacles(self.current_position, self.waypoints, self.obstacles, k)

    def get_trajectory_setpoint(self, elapsed_time):
        """Finds the desired state from the trajectory for a given time and sends it via UDP."""
        
        index = elapsed_time / TRAJECTORY_TIMESTEP

        # INFO: (ADDED) SENDING TO PORT
        if self.mission_trajectory:
            # We use np.concatenate to match the arrays
            waypoints = [[index, 0.0, 0.0, -90.0]] + [
                np.concatenate((point["position"], [point.get("yaw", -90.0)])) 
                for point in self.mission_trajectory
            ]
            self.send_waypoints((self.ip, self.waypoints_port), waypoints=waypoints)
        
        if not self.mission_trajectory:
            return {
                "timestamp": elapsed_time, 
                "position": [self.current_position['x'], self.current_position['y'], self.current_position['z']], 
                "velocity": [0.0, 0.0, 0.0], 
                "orientation": [1.0, 0.0, 0.0, 0.0], 
                "yaw": -90.0
            }

        for point in reversed(self.mission_trajectory):
            if elapsed_time >= point['timestamp']:
                return point
                
        return self.mission_trajectory[0]

    def get_current_drone_state(self):
        if self.current_orientation["qw"] > 0:
            self.current_orientation["qw"] *= -1
            self.current_orientation["qx"] *= -1
            self.current_orientation["qy"] *= -1
            self.current_orientation["qz"] *= -1

        state = [
            self.current_position["x"] / 100, self.current_position["y"] / 100, self.current_position["z"] / 100,
            self.current_orientation["qw"], self.current_orientation["qx"], self.current_orientation["qy"], self.current_orientation["qz"], 
            self.current_velocity["vx"] / 100, self.current_velocity["vy"] / 100, self.current_velocity["vz"] / 100, 
        ]

        return state
    
    def get_target_drone_state(self, target_setpoint):
        if target_setpoint["orientation"][0] > 0:
            target_setpoint["orientation"][0] *= -1
            target_setpoint["orientation"][1] *= -1
            target_setpoint["orientation"][2] *= -1
            target_setpoint["orientation"][3] *= -1

        state = [
            target_setpoint["position"][0] / 100, target_setpoint["position"][1] / 100, target_setpoint["position"][2] / 100,
            target_setpoint["orientation"][0], target_setpoint["orientation"][1], target_setpoint["orientation"][2], target_setpoint["orientation"][3],
            target_setpoint["velocity"][0] / 100, target_setpoint["velocity"][1] / 100, target_setpoint["velocity"][2] / 100, 
        ]

        return state
    
    def publish_current_odom(self):
        odom_msg = Odometry()
        odom_msg.header.stamp = self.get_clock().now().to_msg()
        odom_msg.header.frame_id = "map"

        # Target Position (Convert CM to M)
        odom_msg.pose.pose.position.x = float(self.current_position['x'] / 100.0)
        odom_msg.pose.pose.position.y = float(self.current_position['y'] / 100.0)
        odom_msg.pose.pose.position.z = float(self.current_position['z'] / 100.0)
        
        # Target Velocity (Convert CM/S to M/S)
        odom_msg.twist.twist.linear.x = float(self.current_velocity['vx'] / 100.0)
        odom_msg.twist.twist.linear.y = float(self.current_velocity['vy'] / 100.0)
        odom_msg.twist.twist.linear.z = float(self.current_velocity['vz'] / 100.0)
        
        # Target Orientation
        odom_msg.pose.pose.orientation.w = float(self.current_orientation['qw'])
        odom_msg.pose.pose.orientation.x = float(self.current_orientation['qx'])
        odom_msg.pose.pose.orientation.y = float(self.current_orientation['qy'])
        odom_msg.pose.pose.orientation.z = float(self.current_orientation['qz'])
    
        # self.get_logger().info(f"[TX desired_odom] Z: {target_state['position'][2]:.1f}", throttle_duration_sec=2.0)
        self.current_odom_pub.publish(odom_msg)

    def publish_desired_odom(self, target_state):
        odom_msg = Odometry()
        odom_msg.header.stamp = self.get_clock().now().to_msg()
        odom_msg.header.frame_id = "map"
        
        # Target Position (Convert CM to M)
        odom_msg.pose.pose.position.x = float(target_state['position'][0] / 100.0)
        odom_msg.pose.pose.position.y = float(target_state['position'][1] / 100.0)
        odom_msg.pose.pose.position.z = float(target_state['position'][2] / 100.0)
        
        # Target Velocity (Convert CM/S to M/S)
        odom_msg.twist.twist.linear.x = float(target_state['velocity'][0] / 100.0)
        odom_msg.twist.twist.linear.y = float(target_state['velocity'][1] / 100.0)
        odom_msg.twist.twist.linear.z = float(target_state['velocity'][2] / 100.0)
        
        # Target Orientation
        if 'orientation' in target_state:
            odom_msg.pose.pose.orientation.w = float(target_state['orientation'][0])
            odom_msg.pose.pose.orientation.x = float(target_state['orientation'][1])
            odom_msg.pose.pose.orientation.y = float(target_state['orientation'][2])
            odom_msg.pose.pose.orientation.z = float(target_state['orientation'][3])
        
        self.desired_odom_pub.publish(odom_msg)

    # --- Tactical Loop ---
    def tactical_cycle(self):
        """Runs continuously at 50Hz"""
        distance_pos = np.linalg.norm(np.array(list(self.current_position.values())) - np.array(list(self.previous_position.values())))
        if distance_pos > 300:
            self.set_reset_state(True)
        else:
            self.set_reset_state(False)

        self.previous_position = self.current_position.copy()
        
        # 1. Process new trajectories from worker
        if not self.queue.empty() and self.started_generation:
            self.mission_trajectory = self.queue.get()
            self.raw_mission_trajectory = self.raw_trajectory_queue.get()
            self.mission_start_time = time.time()
            self.started_generation = False

        # 2. Get current setpoint
        elapsed_time = time.time() - self.mission_start_time
        target_state = self.get_trajectory_setpoint(elapsed_time)

        # 3. Publish Desired State to Low-Level Controller
        if self.mission not in ["LANDING", "GROUNDED", "AWAIT_LANDING_COMPLETE", "END"]:
            self.publish_current_odom()
            self.publish_desired_odom(target_state)
            
            self.iteration_count += 1
            if self.iteration_count % 10 == 0:
                nearest_obstacles, nearest_obstacles_distances = self.get_nearest_obstacles()

                position_data = {
                    "current_state": self.get_current_drone_state(),
                    "target_state": self.get_target_drone_state(target_state),
                    "obstacles": nearest_obstacles,
                    "time": time.time()
                }
                msg = String()
                msg.data = json.dumps(position_data)
                self.mismatch_pub.publish(msg)

        # 4. Check if we reached the waypoint
        if self.mission_trajectory:
            final_wp_pos = list(self.waypoints[0].values())
            current_pos_vec = np.array(list(self.current_position.values()))
            dist = np.linalg.norm(final_wp_pos - current_pos_vec)
            
            if dist < self.target_reached_tolerance_cm or final_wp_pos[0] + 200 < current_pos_vec[0]:
                msg = Bool()
                msg.data = True
                self.reached_pub.publish(msg)
    
    def global_cmd_callback(self, msg: String):
        if msg.data == "RESET":
            self.get_logger().info("[RX global_mission_command] RESET triggered. Resetting Mid-Level Planner.")
            self.mission = "GROUNDED"
            self.mode = 'HOLD'
            self.waypoints = []
            self.mission_trajectory = []
            self.raw_mission_trajectory = []
            self.mission_start_time = 0.0
            
            # Kill any active pathfinding worker process
            if hasattr(self, 'worker_process') and self.worker_process.is_alive():
                self.worker_process.terminate()
                self.worker_process.join(timeout=1.0)

            self.current_position = {'x': 0.0, 'y': 0.0, 'z': 0.0}
            self.previous_position = {'x': 0.0, 'y': 0.0, 'z': 0.0}
             
            self.started_generation = False
            self.trajectory_check = True
            self.forced_check = False
            self.double_replanning = False
            self.current_goal = None
            self.previous_goal = None
            self.grid = None  # Force a full grid rebuild for the new episode
            
            if self.rl_enabled:
                self.rl_logic.reset_state()

            try:
                self.obstacles = ObstacleManager.load_obstacles(self.obstacles_path)
            except Exception as e:
                self.get_logger().warn(f"Failed to load obstacles: {e}")
                self.obstacles = []
            # Flush communication queues
            
            while not self.queue.empty(): self.queue.get()
            while not self.raw_trajectory_queue.empty(): self.raw_trajectory_queue.get()
            
            # Reset shared memory for D* Lite
            self.shared_data['planner'] = None
            self.shared_data['all_shortcut_sessions'][:] = []

        elif msg.data == "SHUTDOWN":
            self.get_logger().info("[RX global_mission_command] SHUTDOWN triggered. Terminating node...")
            os.kill(os.getpid(), signal.SIGINT)

    def mission_start_time_callback(self, msg: Float64):
        self.get_logger().info(f"Received Episode Start Time: {msg.data}")
        self.main_mission_start_time = msg.data

def main(args=None):
    rclpy.init(args=args)
    node = MidLevelPlannerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Shutting down Planner...")
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
