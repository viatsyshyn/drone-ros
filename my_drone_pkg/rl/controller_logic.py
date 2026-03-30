import os
import math

import gymnasium as gym
import numpy as np
from gymnasium.envs.registration import register
from scipy.spatial.transform import Rotation as R
from stable_baselines3 import SAC
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize


class RLPlannerLogic:
    def __init__(self, node, enabled):
        self.node = node
        self.enabled = enabled
        self.rl_env = None
        self.rl_predict_model = None
        self.rl_velocity = [0.0, 0.0, 0.0]
        self.rl_velocity_bounds = [1, 1, 0.2]

        if self.enabled:
            self._initialize_models()

    def _initialize_models(self):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        env_id = "airsim-drone-sac-0"

        try:
            register(id=env_id, entry_point="my_drone_pkg.rl.env_code:EnvCode")
        except Exception:
            pass

        self.rl_env = DummyVecEnv(
            [
                lambda: Monitor(
                    gym.make(
                        env_id,
                        ip_address="127.0.0.1",
                        step_length=0.1,
                        seed_x=100000,
                        seed_y=110000,
                        step_count=20000000,
                    )
                )
            ]
        )

        self.rl_env = VecNormalize.load(os.path.join(script_dir, "sac_vecnormalize.pkl"), self.rl_env)
        self.rl_predict_model = SAC.load(
            os.path.join(script_dir, "sac_predict_model.zip"),
            env=self.rl_env,
            device="cuda",
        )

    def reset_state(self):
        self.rl_velocity = [0.0, 0.0, 0.0]
        self.rl_velocity_bounds = [1, 1, 0.2]

    @staticmethod
    def normalize_vector(vector):
        norm = np.linalg.norm(vector)
        return vector / norm if norm != 0 else vector

    def get_obstacles_obs(self, nearest_obstacles, nearest_obstacles_distances):
        if len(nearest_obstacles) == 0:
            return [1, 0, 1, 0, 1, 0], [100, 100, 100]

        obstacles_distances = [distance / 100 for distance in nearest_obstacles_distances[:3]]

        drone_position = [-self.node.current_position["x"] / 100, self.node.current_position["y"] / 100]
        obstacles_positions = [[-o[0][0] / 100, o[0][1] / 100] for o in nearest_obstacles[:3]]

        obstacles_vectors = np.array(
            [self.normalize_vector((o[0] - drone_position[0], o[1] - drone_position[1])) for o in obstacles_positions]
        )

        obstacles_vectors = obstacles_vectors.flatten().tolist()

        while len(obstacles_distances) < 3:
            obstacles_distances.append(100)
            obstacles_vectors.append(1)
            obstacles_vectors.append(0)

        return obstacles_vectors, obstacles_distances

    def get_aim_obs(self, goal_wp):
        aim_pos = np.array([-goal_wp["x"] / 100, goal_wp["y"] / 100])
        drone_pos = np.array([-self.node.current_position["x"] / 100, self.node.current_position["y"] / 100])
        distance = math.dist(aim_pos, drone_pos)
        vector = aim_pos - drone_pos
        normalized_vector = self.normalize_vector(vector)
        return normalized_vector, distance

    def get_velocity_obs(self):
        return [-self.rl_velocity[0], self.rl_velocity[1], self.rl_velocity[2]]

    def get_height_obs(self):
        return self.node.current_position["z"] / 100 / 10

    def get_current_obs(self, nearest_obstacles, nearest_obstacles_distances, goal_wp):
        obstacle_vectors, obstacle_distances = self.get_obstacles_obs(nearest_obstacles, nearest_obstacles_distances)
        aim_vector_normalized, aim_distance = self.get_aim_obs(goal_wp)
        velocity = self.get_velocity_obs()
        height = self.get_height_obs()
        movable_obstacle_vectors = [1, 0, 0, 1, 0, 0, 1, 0, 0]
        movable_obstacle_distances = [100, 100, 100]
        movable_obstacle_velocities = np.zeros(9)

        obs = {
            "obstacle_vectors": obstacle_vectors,
            "obstacle_distances": obstacle_distances,
            "aim_vector": aim_vector_normalized,
            "aim_distance": aim_distance * 5,
            "velocity": velocity,
            "height": height,
            "movable_obstacles_vectors": movable_obstacle_vectors,
            "movable_obstacles_distances": movable_obstacle_distances,
            "movable_obstacles_velocities": movable_obstacle_velocities,
        }
        return obs

    def update_velocity(self, nearest_obstacles, nearest_obstacles_distances, goal_wp):
        normalized_obs = self.rl_env.normalize_obs(
            self.get_current_obs(nearest_obstacles, nearest_obstacles_distances, goal_wp)
        )
        action, _ = self.rl_predict_model.predict(normalized_obs)

        action[0] = -action[0]
        action[2] = 0

        self.rl_velocity = [action[i] + velocity for i, velocity in enumerate(self.rl_velocity)]
        for i, velocity in enumerate(self.rl_velocity):
            bound = self.rl_velocity_bounds[i]
            if -bound < action[i] + velocity < bound:
                self.rl_velocity[i] = action[i] + velocity
            elif action[i] + velocity < -bound:
                self.rl_velocity[i] = -bound
            else:
                self.rl_velocity[i] = bound

    def generate_raw_rl_path(self, start_w, goal_w, current_orientation):
        raw_path_global = [start_w.copy()]
        raw_path_body = [start_w.copy()]

        current_pos_global = start_w.copy()
        current_pos_body = start_w.copy()

        local_vel = [velocity * 100 for velocity in self.rl_velocity]
        if np.linalg.norm(local_vel) < 1e-3:
            local_vel = np.array([20.0, 0.0, 0.0])

        w, x, y, z = current_orientation
        rotation = R.from_quat([x, y, z, w])

        global_vel = rotation.inv().apply(local_vel)
        global_vel[2] = 0.0
        body_vel_raw = local_vel.copy()

        for _ in range(20):
            current_pos_global = current_pos_global + global_vel
            raw_path_global.append(current_pos_global.copy())
            if current_pos_global[0] >= goal_w[0]:
                break

            if np.linalg.norm(current_pos_global - start_w) > (np.linalg.norm(goal_w - start_w) + 500):
                break

        for _ in range(20):
            current_pos_body = current_pos_body + body_vel_raw
            raw_path_body.append(current_pos_body.copy())
            if len(raw_path_body) >= len(raw_path_global):
                break

        debug_data = {
            "start_pos": start_w.tolist(),
            "orientation": [w, x, y, z],
            "velocity_body": local_vel,
            "velocity_global": global_vel,
            "goal_w": goal_w,
            "path_before_rotation": [raw_path_body[0].tolist(), raw_path_body[-1].tolist()],
            "path_after_rotation": [raw_path_global[0].tolist(), raw_path_global[-1].tolist()],
        }

        return raw_path_body, debug_data
