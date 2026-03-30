import gymnasium

import cosysairsim as airsim
import numpy as np
import math
import time
import os
from argparse import ArgumentParser
import subprocess
import multiprocessing
import threading
import gymnasium as gym
from gymnasium import spaces

from gymnasium.envs.registration import register
import random

from sympy import false
from shapely.geometry import LineString, Polygon, box

aim_name = "Cone_new"
point_1_name = "T_point_1"
point_2_name = "T_point_2"
point_3_name = "T_point_3"

scale_vec = airsim.Vector3r(0.5, 0.5, 2)

obstacle_scale_vec = airsim.Vector3r(0.35, 0.35, 10)
obstacle_name = "Obstacle"

camera_name = "main_cam"
image_type = airsim.ImageType.Scene
vehicle_name = "Drone1"
drone_coord = (-4.3, 13.4)

parameters_dict = {
    0 : {
        "aim_x_range": [-18, -22],
        "aim_y_range": [-10, 10],
        "obstacle_count" : 0,
        "obstacle_x_range": [0, 0],
        "obstacle_y_range": [0, 0],
        "collision_reward": -10,
        "movable_obstacles": 0,
        "spawn_intensity" : 10,
        "collision_restart": True
    },
    100000: {
        "aim_x_range": [-18, -22],
        "aim_y_range": [-10, 10],
        "obstacle_count" : 4,
        "obstacle_x_range": [-7, -15],
        "obstacle_y_range": [-13, 13],
        "collision_reward": -10,
        "movable_obstacles": 4,
        "spawn_intensity" : 5,
        "collision_restart": True
    },
    600000: {
        "aim_x_range": [-22, -25],
        "aim_y_range": [-15, 15],
        "obstacle_count" : 7,
        "obstacle_x_range": [-7, -20],
        "obstacle_y_range": [-20, 20],
        "collision_reward": -10,
        "movable_obstacles": 4,
        "spawn_intensity" : 5,
        "collision_restart": True
    },
    1100000: {
        "aim_x_range": [-28, -35],
        "aim_y_range": [-20, 20],
        "obstacle_count" : 10,
        "obstacle_x_range": [-7, -25],
        "obstacle_y_range": [-20, 20],
        "collision_reward": -10,
        "movable_obstacles": 5,
        "spawn_intensity" : 5,
        "collision_restart": True
    },
    1600000: {
        "aim_x_range": [-35, -50],
        "aim_y_range": [-25, 25],
        "obstacle_count" : 15,
        "obstacle_x_range": [-7, -30],
        "obstacle_y_range": [-25, 25],
        "collision_reward": -10,
        "movable_obstacles": 7,
        "spawn_intensity": 5,
        "collision_restart": True
    },
    2300000: {
        "aim_x_range": [-65, -75],
        "aim_y_range": [-30, 30],
        "obstacle_count" : 30,
        "obstacle_x_range": [-10, -60],
        "obstacle_y_range": [-30, 30],
        "collision_reward": -10,
        "movable_obstacles": 10,
        "spawn_intensity": 5,
        "collision_restart": True
    }
}


class EnvCode(gymnasium.Env):
    def __init__(self, ip_address, step_length, seed_x, seed_y, step_count):
        super().__init__()
        self.step_length = step_length

        self.rng_x = random.Random(seed_x)
        self.rng_y = random.Random(seed_y)

        self.aim_velocity_rng_x = random.Random(seed_x)
        self.aim_velocity_rng_y = random.Random(seed_y)

        self.seed_x = seed_x
        self.seed_y = seed_y

        self.global_step_count = step_count

        self.step_count = 0


        self.max_speed = 1


        param_keys = parameters_dict.keys()

        self.parameters_keys = list(reversed(param_keys))

        self.movable_obstacles = []
        self.movable_obstacles_velocities = []
        self.movable_obstacles_lifetimes = []

        for key in self.parameters_keys:
            if key <= self.global_step_count:
                self.params = parameters_dict[key]
                break

        self.obstacle_count = self.params["obstacle_count"]
        self.movable_obstacles_count = self.params["movable_obstacles"]
        self.spawn_intensity = self.params["spawn_intensity"]

        self.state = {
            "position": np.zeros(3),
            "collision": False,
            "prev_position": np.zeros(3),
            "aim_distances": np.zeros(3),
            "drone_distances": np.zeros(3),
            "accumulated_reward": 0
        }

        self.state["position"][2] = 5
        self.state["prev_position"][2] = 5

        self.action_space = spaces.Box(
            low=np.array([-self.step_length, -self.step_length, -self.step_length / 5], dtype=np.float32),
            high=np.array([self.step_length, self.step_length, self.step_length / 5], dtype=np.float32),
            dtype=np.float32
        )


        self.observation_space = spaces.Dict(
            {"obstacle_vectors": spaces.Box(low=-np.inf, high=np.inf, shape=(6,), dtype=np.float32),
             "obstacle_distances": spaces.Box(low=-np.inf, high=np.inf, shape=(3,), dtype=np.float32),
             "aim_vector": spaces.Box(low=-np.inf, high=np.inf, shape=(2,), dtype=np.float32),
             "aim_distance": spaces.Box(low=-np.inf, high=np.inf, shape=(1,), dtype=np.float32),
             "velocity": spaces.Box(low=-np.inf, high=np.inf, shape=(3,), dtype=np.float32),
             "height": spaces.Box(low=-np.inf, high=np.inf, shape=(1,), dtype=np.float32),
             "movable_obstacles_vectors": spaces.Box(low=-np.inf, high=np.inf, shape=(9,), dtype=np.float32),
             "movable_obstacles_distances": spaces.Box(low=-np.inf, high=np.inf, shape=(3,), dtype=np.float32),
             "movable_obstacles_velocities": spaces.Box(low=-np.inf, high=np.inf, shape=(9,), dtype=np.float32)
             }
        )

        self.check_init = False
        self.obstacle_reward = 0

        self.movable_collision_count = 0
        self.height_collision_count = 0
        self.obstacle_collision_count = 0


        self.current_velocity = (0, 0, 0)

        self.drone_pos = np.zeros(3)
        self.drone_pos[2] = 3

        self.try_count = 0

        self.first_obs = True

        self.success = True
        print("Preflight complete")
        print("Init complete")

    def __del__(self):
        print("Environment results")
        print("Seed X:", self.seed_x)
        print("Seed Y:", self.seed_y)
        print("Step count:", self.global_step_count)
        print("Height collision count:", self.height_collision_count)
        print("Obstacle collision count:", self.obstacle_collision_count)
        print("Movable collision count:", self.movable_collision_count)

    def _setup_flight(self):
        self.current_velocity = (0, 0, 0)

        self.previous_pos = np.zeros(3)
        self.previous_pos[2] = 5

        self.state["position"] = np.zeros(3)
        self.state["position"][2] = 5
        self.state["prev_position"] = np.zeros(3)
        self.state["prev_position"][2] = 5

        self.drone_pos = np.zeros(3)
        self.drone_pos[2] = 5
        for key in self.parameters_keys:
            if key <= self.global_step_count:
                self.params = parameters_dict[key]
                break

        self.step_count = 0
        self.state["accumulated_reward"] = 0
        self.movable_obstacles_count = self.params["movable_obstacles"]
        self.spawn_intensity = self.params["spawn_intensity"]

        self.current_reward = 0

        self.current_aim_velocity_x = self.aim_velocity_rng_x.uniform(-0.1, 0)
        self.current_aim_velocity_y = self.aim_velocity_rng_y.uniform(-0.1, 0.1)

        self.reached_thresholds = {
            0.05: False,
            0.1: False,
            0.2: False,
            0.3: False,
            0.4: False,
            0.5: False,
            0.6: False,
            0.7: False,
            0.8: False,
            0.9: False,
        }

        self.movable_obstacles = []
        self.movable_obstacles_velocities = []
        self.movable_obstacles_lifetimes = []

        if self.try_count > 50:
            self.success = True
            self.try_count = 0
            print("map manually changed")

        if self.success:
            aim_x_range = self.params["aim_x_range"]
            aim_y_range = self.params["aim_y_range"]

            aim_pose_vec = (self.rng_x.uniform(aim_x_range[0], aim_x_range[1]),
                                           self.rng_y.uniform(aim_y_range[0], aim_y_range[1]))

            self.aim_position_vec = aim_pose_vec
            self.initial_aim_position_vec = aim_pose_vec

            obstacles_positions = []

            self.obstacle_count = self.params["obstacle_count"]
            for i in range(self.obstacle_count):
                while True:
                    collision = False
                    obstacle_x_range = self.params["obstacle_x_range"]
                    obstacle_y_range = self.params["obstacle_y_range"]

                    current_obstacle_point = (self.rng_x.uniform(obstacle_x_range[0], obstacle_x_range[1]),
                                              self.rng_y.uniform(obstacle_y_range[0], obstacle_y_range[1]))

                    for obstacle in obstacles_positions:
                        if self.get_distance(obstacle, current_obstacle_point) < 5:
                            collision = True
                            break
                    if not collision:
                        break
                obstacles_positions.append(current_obstacle_point)

            if self.check_init:
                self.seed_x += 1
                self.seed_y += 1

            aim_pos_arr = aim_pose_vec

            self.aim_pos = aim_pos_arr

            self.obstacles_positions = obstacles_positions

            self.start_distance = self.get_distance(aim_pos_arr, np.array([0.0, 0.0]))

        self.current_max_distance = self.start_distance

        self.previous_distance = self.start_distance
        self.aim_position_vec = self.initial_aim_position_vec


        self.check_init = True


    @staticmethod
    def get_distance(point1, point2):
        return math.dist(point1, point2)

    @staticmethod
    def normalize_vector(v):
        norm = np.linalg.norm(v)
        return v / norm if norm != 0 else v

    @staticmethod
    def get_speed(v):
        norm = np.linalg.norm(v)
        return norm

    def estimated_position(self, steps_count):
        # TODO: Real estimation implementation
        estimated_position = self.state["position"]
        velocity_estimation = (self.current_velocity[0] * steps_count,
                               self.current_velocity[1] * steps_count,
                               self.current_velocity[2] * steps_count)

        x_estimated = estimated_position[0] + velocity_estimation[0]
        y_estimated = estimated_position[1] + velocity_estimation[1]
        z_estimated = estimated_position[2] + velocity_estimation[2]

        return x_estimated, y_estimated, z_estimated

    def spawn_movable_obstacles(self):

        x_spawn = self.state["position"][0]
        y_spawn = self.state["position"][1]
        z_spawn = self.state["position"][2]

        steps_count = 10
        x_predicted, y_predicted, z_predicted = self.estimated_position(steps_count)

        spawn_radius = 12

        while True:
            theta = random.uniform(0, 2 * math.pi)
            phi = random.uniform(0, math.pi)

            dx = spawn_radius * math.sin(phi) * math.cos(theta)
            dy = spawn_radius * math.sin(phi) * math.sin(theta)
            dz = spawn_radius * math.cos(phi)

            x_pos = x_spawn + dx
            y_pos = y_spawn + dy
            z_pos = z_spawn + dz

            if z_pos >= 0:
                break

        self.movable_obstacles.append([x_pos, y_pos, z_pos])

        obstacle_velocity = (
            (x_pos - x_predicted) / steps_count,
            (y_pos - y_predicted) / steps_count,
            (z_pos - z_predicted) / steps_count)

        obstacle_velocity = (
            obstacle_velocity[0] if -1 <= obstacle_velocity[0] <= 1 else (-1 if obstacle_velocity[0] < -1 else 1),
            obstacle_velocity[1] if -1 <= obstacle_velocity[1] <= 1 else (-1 if obstacle_velocity[1] < -1 else 1),
            obstacle_velocity[2] if -1 <= obstacle_velocity[2] <= 1 else (-1 if obstacle_velocity[2] < -1 else 1)
        )

        self.movable_obstacles_velocities.append(obstacle_velocity)
        self.movable_obstacles_lifetimes.append(self.params["movable_obstacles"] * self.params["spawn_intensity"])
        
    def _get_obstacles_obs_true(self):
        obstacles = []

        for i in range(self.obstacle_count):
            new_point = self.obstacles_positions[i]
            vector = (new_point[0] - self.state["position"][0], new_point[1] - self.state["position"][1])
            distance = self.get_distance(new_point, (self.state["position"][0], self.state["position"][1]))
            if distance > 10:
                continue

            obstacles.append({
                "position": self.normalize_vector(np.array(vector)),
                "name": f"Obstacle_{i}",
                "distance": [distance],
            })

        obstacles.sort(key=lambda x: x["distance"], reverse=False)

        while len(obstacles) < 3:
            obstacles.append({
                "position" : (1, 0),
                "distance" : [100],
            })

        if obstacles[0]["distance"][0] < 2.5:
            self.obstacle_reward = -2
        else:
            self.obstacle_reward = 0

        return obstacles[:3]


    def _get_movable_obstacles_obs_true(self):
        obstacles = []

        for i in range(len(self.movable_obstacles)):
            new_point = self.movable_obstacles[i]
            vector = (new_point[0] - self.state["position"][0], new_point[1] - self.state["position"][1], new_point[2] - self.state["position"][2])
            distance = self.get_distance(new_point, (self.state["position"][0], self.state["position"][1], self.state["position"][2]))
            if distance > 15:
                continue

            obstacles.append({
                "position": self.normalize_vector(np.array(vector)),
                "name": f"Obstacle_{i}",
                "distance": [distance],
                "velocity": self.movable_obstacles_velocities[i],
            })

        obstacles.sort(key=lambda x: x["distance"], reverse=False)

        while len(obstacles) < 3:
            obstacles.append({
                "position" : (1, 0, 0),
                "distance" : [100],
                "velocity" : (0, 0, 0),
            })

        if obstacles[0]["distance"][0] < 4:
            self.obstacle_reward = -2
        else:
            self.obstacle_reward = 0

        return obstacles[:3]


    def _calculate_collision(self):
        start_pos = self.previous_pos
        end_pos = self.drone_pos

        x_s, y_s, z_s = start_pos
        x_e, y_e, z_s = end_pos

        start_box = box(x_s - 0.5, y_s - 0.5, x_s + 0.5, y_s + 0.5)
        end_box = box(x_e - 0.5, y_e - 0.5, x_e + 0.5, y_e + 0.5)

        swept_area = Polygon(list(start_box.exterior.coords) + list(end_box.exterior.coords))

        for x_o, y_o in self.obstacles_positions:
            obstacle_box = box(x_o - 0.4, y_o - 0.4, x_o + 0.4, y_o + 0.4)

            if swept_area.intersects(obstacle_box):
                return True  # Collision detected

        return False  # No collision

    def _calculate_movable_collision(self):
        for i in range(len(self.movable_obstacles)):
            new_point = self.movable_obstacles[i]
            end_pos = self.drone_pos
            if self.get_distance(new_point, end_pos) < 3:
                print("collision by movable obstacle")
                return True

        return False


    def _get_obs(self):
        self.state["prev_position"] = self.state["position"]

        self.state["position"] = np.array([self.drone_pos[0], self.drone_pos[1], self.drone_pos[2]])

        aim_pos_curr = self.aim_position_vec

        aim_pos_arr = aim_pos_curr

        movable_collision = self._calculate_movable_collision()
        if movable_collision:
            self.movable_collision_count += 1
            print("movable collision")

        default_collision = self._calculate_collision()
        if default_collision:
            self.obstacle_collision_count += 1
            print("obstacle collision")

        height_collision = self.state["position"][2] >= 10 or self.state["position"][2] <= 0.3

        if height_collision:
            self.height_collision_count +=1
            print("height collision")

        if self.global_step_count % 10000 == 0:
            print("Height collision count:", self.height_collision_count)
            print("Obstacle collision count:", self.obstacle_collision_count)
            print("Movable collision count:", self.movable_collision_count)

        collision = default_collision or movable_collision or height_collision

        aim_distance = self.get_distance(aim_pos_arr, (self.state["position"][0], self.state["position"][1]))

        aim_vector = (aim_pos_arr[0] - self.state["position"][0], aim_pos_arr[1] - self.state["position"][1])

        aim_vector_normalized = self.normalize_vector(np.array([aim_vector[0], aim_vector[1]]))

        self.state["collision"] = collision

        obstacle_obs = self._get_obstacles_obs_true()

        obstacle_vectors = np.concatenate(np.array([obstacle["position"] for obstacle in obstacle_obs]))
        obstacle_distances = np.concatenate(np.array([obstacle["distance"] for obstacle in obstacle_obs]))

        movable_obs = self._get_movable_obstacles_obs_true()

        movable_obstacle_vectors = np.concatenate(np.array([obstacle["position"] for obstacle in movable_obs]))
        movable_obstacle_distances = np.concatenate(np.array([obstacle["distance"] for obstacle in movable_obs]))
        movable_obstacle_velocities = np.concatenate(np.array([obstacle["velocity"] for obstacle in movable_obs]))
        # normalized_velocity = self.normalize_vector(np.array([self.current_velocity[0], self.current_velocity[1], self.current_velocity[2]]))

        current_speed = self.get_speed(np.array([self.current_velocity[0], self.current_velocity[1], self.current_velocity[2]]))
        height = self.drone_pos[2] / 10
        obs = {
            "obstacle_vectors": obstacle_vectors,
            "obstacle_distances": obstacle_distances,
            "aim_vector": aim_vector_normalized,
            "aim_distance": aim_distance,
            "velocity": self.current_velocity,
            "height": height,
            "movable_obstacles_vectors": movable_obstacle_vectors,
            "movable_obstacles_distances": movable_obstacle_distances,
            "movable_obstacles_velocities": movable_obstacle_velocities,
        }

        return obs

    def _do_action(self, action):
        quad_offset = self.interpret_action(action)

        new_velocity_x = self.current_velocity[0] + quad_offset[0]
        new_velocity_y = self.current_velocity[1] + quad_offset[1]
        new_velocity_z = self.current_velocity[2] + quad_offset[2]


        xy_restrict = 1
        z_restrict = 0.2
        self.current_velocity = (
            new_velocity_x if -xy_restrict <= new_velocity_x <= xy_restrict else (-xy_restrict if new_velocity_x < -xy_restrict else xy_restrict),
            new_velocity_y if -xy_restrict <= new_velocity_y <= xy_restrict else (-xy_restrict if new_velocity_y < -xy_restrict else xy_restrict),
            new_velocity_z if -z_restrict <= new_velocity_z <= z_restrict else (-z_restrict if new_velocity_z < -z_restrict else z_restrict)
        )

        # Store previous position
        self.previous_pos = self.drone_pos

        # Update drone position with velocity and small noise
        self.drone_pos = [
            self.drone_pos[0] + self.current_velocity[0] + random.uniform(-xy_restrict / 5, xy_restrict / 5),
            self.drone_pos[1] + self.current_velocity[1] + random.uniform(-xy_restrict / 5, xy_restrict / 5),
            self.drone_pos[2] + self.current_velocity[2] + random.uniform(-z_restrict / 5, z_restrict / 5)
        ]


    def _compute_reward(self):
        done = False

        reward = 0
        aim_pos_curr = self.aim_position_vec
        aim_pos_arr = aim_pos_curr

        distance_to_target = self.get_distance((self.state["position"][0], self.state["position"][1]), aim_pos_arr)

        self.current_max_distance = self.get_distance(np.array([0.0, 0.0]), aim_pos_arr)
        
        for threshold in sorted(self.reached_thresholds.keys(), reverse=True):
            if not self.reached_thresholds[threshold] and distance_to_target < threshold * self.current_max_distance:
                self.reached_thresholds[threshold] = True
                reward += 5 * (1 - threshold) * 10  # Give reward based on the threshold
                break
            elif self.reached_thresholds[threshold] and distance_to_target > threshold * self.current_max_distance:
                self.reached_thresholds[threshold] = False
                reward -= 5 * (1 - threshold) * 10  # Give reward based on the threshold
                break

        reward += self.obstacle_reward

        if distance_to_target <= 5:
            for threshold in sorted(self.reached_thresholds.keys(), reverse=True):
                if not self.reached_thresholds[threshold]:
                    reward += 5 * (1 - threshold) * 10
            reward += 300 - (self.step_count / 5)
            print("WIN!")
            self.success = True
            self.try_count = 0
            done = True
        elif self.state["collision"]:
            if self.params["collision_restart"]:
                done = True
                self.success = False
                reward += self.params["collision_reward"]
            else:
                reward += self.params["collision_reward"]
            self.try_count += 1

        if self.state["position"][2] > 8 or self.state["position"][2] < 2:
            reward -= 2

        self.state["accumulated_reward"] += reward
        return reward, done

    def step(self, action):
        self._do_action(action)
        new_aim_position_vec_x = self.aim_position_vec[0] + self.current_aim_velocity_x
        new_aim_position_vec_y = self.aim_position_vec[1] + self.current_aim_velocity_y

        bound_size = 5

        self.aim_position_vec = [
            new_aim_position_vec_x if self.params["aim_x_range"][0] + bound_size >= new_aim_position_vec_x >= self.params["aim_x_range"][1] - bound_size else (self.params["aim_x_range"][0] + bound_size if new_aim_position_vec_x > self.params["aim_x_range"][0] + bound_size else self.params["aim_x_range"][1] - bound_size),
            new_aim_position_vec_y if self.params["aim_y_range"][0] - bound_size <= new_aim_position_vec_y <= self.params["aim_y_range"][1] + bound_size else (self.params["aim_y_range"][0] - bound_size if new_aim_position_vec_y < self.params["aim_y_range"][0] - bound_size else self.params["aim_y_range"][1] + bound_size),
        ]

        i = 0

        while i < len(self.movable_obstacles):
            self.movable_obstacles[i][0] += self.movable_obstacles_velocities[i][0]
            self.movable_obstacles[i][1] += self.movable_obstacles_velocities[i][1]
            self.movable_obstacles[i][2] += self.movable_obstacles_velocities[i][2]
            self.movable_obstacles_lifetimes[i] -= 1
            if self.movable_obstacles_lifetimes[i] < 0:
                self.movable_obstacles.pop(i)
                self.movable_obstacles_lifetimes.pop(i)
                self.movable_obstacles_velocities.pop(i)
            else:
                i += 1

        if self.step_count % self.spawn_intensity == 0 and len(self.movable_obstacles) < self.movable_obstacles_count:
            self.spawn_movable_obstacles()

        obs = self._get_obs()
        reward, done = self._compute_reward()
        truncated = False
        self.step_count += 1
        if self.step_count >= 300:
            self.success = False
            truncated = True
        else:
            self.global_step_count += 1

        return obs, reward, done, truncated, {}

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        print("Accumulated reward:", self.state["accumulated_reward"])
        self.state["accumulated_reward"] = 0

        self.step_count = 0

        self._setup_flight()
        return self._get_obs(), {}

    def interpret_action(self, action):
        """
        Interprets a continuous action vector (dx, dy, dz), where:
        - dx, dy ∈ [-step_length, step_length]
        - dz ∈ [-step_length/5, step_length/5]
        """
        dx = float(np.clip(action[0], -self.step_length, self.step_length))
        dy = float(np.clip(action[1], -self.step_length, self.step_length))
        dz = float(np.clip(action[2], -self.step_length / 5, self.step_length / 5))

        quad_offset = (dx, dy, dz)
        return quad_offset
    