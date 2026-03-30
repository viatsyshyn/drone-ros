import math

import numpy as np


def line_segment_collides(p1, p2, obstacles, safety_radius):
    p1 = np.array(p1, dtype=float)
    p2 = np.array(p2, dtype=float)
    line_vec = p2 - p1
    line_len_sq = np.dot(line_vec, line_vec)
    if line_len_sq < 1e-12:
        return False

    for obs_center, obs_radius, obs_height in obstacles:
        obs_center = np.array(obs_center, dtype=float)
        combined_radius_sq = (obs_radius + safety_radius) ** 2
        p1_to_obs = obs_center - p1
        t = np.dot(p1_to_obs, line_vec) / (line_len_sq + 1e-9)
        closest_point_on_segment = p1 + np.clip(t, 0, 1) * line_vec

        if np.sum((closest_point_on_segment[:2] - obs_center[:2]) ** 2) < combined_radius_sq:
            obs_z_min = obs_center[2] - obs_height / 2.0
            obs_z_max = obs_center[2] + obs_height / 2.0
            seg_z_min = min(p1[2], p2[2]) - safety_radius
            seg_z_max = max(p1[2], p2[2]) + safety_radius
            if max(obs_z_min, seg_z_min) <= min(obs_z_max, seg_z_max):
                return True
    return False


def greedy_path_shortcut(original_path, path, obstacles, safety_radius):
    if len(path) < 3:
        return np.array(path)

    optimized_path = [path[0]]
    original_indices = {tuple(p): i for i, p in enumerate(path)}
    current_path_index = 0

    while current_path_index < len(path) - 1:
        best_next_index = -1
        for anchor_point in optimized_path:
            anchor_original_index = original_indices[tuple(anchor_point)]
            for test_index in range(len(path) - 1, anchor_original_index, -1):
                collides = line_segment_collides(anchor_point, path[test_index], obstacles, safety_radius)
                if not collides:
                    if test_index > best_next_index:
                        best_next_index = test_index
                    break

        if best_next_index <= current_path_index:
            current_path_index += 1
            optimized_path.append(path[current_path_index])
        else:
            optimized_path.append(path[best_next_index])
            current_path_index = best_next_index

    return np.array(optimized_path)


def theta_star_shortcut(path, obstacles, safety_radius):
    if len(path) < 3:
        return np.array(path)

    def heuristic(p1, p2):
        return np.linalg.norm(np.array(p1) - np.array(p2))

    optimized_path = [path[0]]
    original_indices = {tuple(p): i for i, p in enumerate(path)}
    current_path_index = 0
    goal_point = path[-1]

    while current_path_index < len(path) - 1:
        min_total_cost = float("inf")
        best_shortcut_end_index = -1

        anchor_point = optimized_path[-1]
        anchor_original_index = original_indices[tuple(anchor_point)]

        for test_index in range(anchor_original_index + 1, len(path)):
            collides = line_segment_collides(anchor_point, path[test_index], obstacles, safety_radius)

            if collides:
                break

            cost_to_reach = np.linalg.norm(np.array(path[test_index]) - np.array(anchor_point))
            cost_to_go = heuristic(path[test_index], goal_point)
            total_cost = cost_to_reach + cost_to_go

            if total_cost < min_total_cost:
                min_total_cost = total_cost
                best_shortcut_end_index = test_index

            if test_index == len(path) - 1:
                break

        if best_shortcut_end_index > anchor_original_index:
            next_point_index = best_shortcut_end_index
        else:
            next_point_index = anchor_original_index + 1

        optimized_path.append(path[next_point_index])
        current_path_index = next_point_index

    return greedy_path_shortcut(path, np.array(optimized_path), obstacles, safety_radius)


def calculate_dynamic_hazards(friendly_drones_list, safety_radius_cm):
    dynamic_hazards = []
    prediction_time = 1.0
    step_dist = max(safety_radius_cm, 10.0)

    for drone in friendly_drones_list:
        if "pos" not in drone:
            continue

        pos = np.array(drone["pos"], dtype=float)
        vel = np.array(drone.get("vel", [0, 0, 0]), dtype=float)
        future_pos = pos + vel * prediction_time
        dist = np.linalg.norm(future_pos - pos)

        if dist < 1.0:
            dynamic_hazards.append((pos, 50, 100))
            continue

        num_steps = int(dist / step_dist) + 1
        for i in range(num_steps + 1):
            t = i / max(num_steps, 1)
            p = pos + (future_pos - pos) * t
            dynamic_hazards.append((p, 50, 100))

    return dynamic_hazards


def get_nearest_obstacles(current_position, waypoints, obstacles, k=30):
    pos_list = list(current_position.values())
    if not pos_list:
        return [], []

    p_drone = np.array(pos_list)
    if not waypoints:
        return [], []

    target_wp = waypoints[-1]
    p_target = np.array([target_wp["x"] + 600, target_wp["y"], target_wp["alt"]])

    path_vec = p_target - p_drone
    path_len = np.linalg.norm(path_vec)
    if path_len < 1e-6:
        return [], []
    path_dir = path_vec / path_len

    relevant_obstacles = []
    corridor_width = 1000.0
    rear_buffer = 50.0

    for obs in obstacles:
        p_obs, obs_radius, _ = np.array(obs[0]), obs[1], obs[2]
        obs_vec = p_obs - p_drone
        t = np.dot(obs_vec, path_dir)

        if t < -(obs_radius + rear_buffer) or t > path_len + obs_radius:
            continue

        closest_point_on_line = p_drone + t * path_dir
        perpendicular_dist = np.linalg.norm(p_obs - closest_point_on_line)
        if perpendicular_dist > (obs_radius + corridor_width):
            continue

        dist_to_drone = np.linalg.norm(obs_vec)
        relevant_obstacles.append((dist_to_drone, obs))

    relevant_obstacles.sort(key=lambda x: x[0])
    return [obs for dist, obs in relevant_obstacles[:k]], [dist for dist, obs in relevant_obstacles[:k]]
