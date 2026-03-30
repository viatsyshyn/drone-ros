import numpy as np
import math
import time
import heapq

from .grid import Grid3D
from scipy.spatial.transform import Rotation, Slerp

from scipy.spatial.transform import Rotation as R

import matplotlib.pyplot as plt
from collections import deque

def generate_trajectory_from_spline(
    spline_pts, start_yaw, trajectory_timestep, cruise_speed_cm_s,
    current_yaw, start_time=0.0,
    yaw_hold_threshold_deg=30, yaw_hold_per_10deg=5, shift_index=4
):
    """
    Convert spline points into a smooth, time-stamped trajectory.
    Adds hold points if current_orientation differs strongly from path start direction.
    """

    spline_pts = np.array(spline_pts)
    deltas = np.linalg.norm(np.diff(spline_pts, axis=0), axis=1)
    distances = np.insert(np.cumsum(deltas), 0, 0)
    total_length = distances[-1]

    dt = trajectory_timestep
    speed = cruise_speed_cm_s
    spacing_factor = 1.0
    num_samples = max(int(total_length / (speed * dt * spacing_factor)), 2)

    new_distances = np.linspace(0, total_length, num_samples)
    new_spline = np.zeros((num_samples, 3))
    for i in range(3):
        new_spline[:, i] = np.interp(new_distances, distances, spline_pts[:, i])

    # --- Compute yaw along path ---
    yaws = np.zeros(num_samples)
    for i in range(num_samples - 1):
        dx, dy = new_spline[i + 1, 0] - new_spline[i, 0], new_spline[i + 1, 1] - new_spline[i, 1]
        yaws[i] = math.degrees(math.atan2(dy, dx))
    yaws[-1] = yaws[-2]
    yaws = np.unwrap(np.radians(yaws))
    yaws = np.degrees(yaws)

    # --- Convert yaws to quaternions ---
    orientations = []
    for yaw_deg in yaws:
        r = Rotation.from_euler('ZYX', [yaw_deg, 0, 0], degrees=True)
        quat_xyzw = r.as_quat()
        quat_wxyz = [quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]]
        orientations.append(quat_wxyz)

    # --- Hemisphere correction ---
    for i in range(1, len(orientations)):
        q1, q2 = np.array(orientations[i-1]), np.array(orientations[i])
        if np.dot(q1, q2) < 0:
            orientations[i] = (-q2).tolist()

    final_yaws_deg = np.unwrap(np.deg2rad(start_yaw - yaws))
    final_yaws_deg = np.rad2deg(final_yaws_deg)

    # --- Build trajectory ---
    current_time = start_time
    trajectory = []

    for i in range(num_samples):
        position = new_spline[i]
        velocity = np.zeros(3)
        if i > 0:
            velocity = (new_spline[i] - new_spline[i - 1]) / dt
        trajectory.append({
            'timestamp': current_time,
            'position': position.tolist(),
            'velocity': velocity.tolist(),
            'acceleration': [0.0, 0.0, 0.0],
            'orientation': orientations[i],
            'yaw': final_yaws_deg[i]
        })
        current_time += dt

    if len(trajectory) > 5:
        trajectory = shift_trajectory_time(trajectory, start_index=shift_index)

    final_yaws_deg = final_yaws_deg[shift_index:]

    enhanced_trajectory = []
    time_shift = 0.0

    for i in range(len(trajectory)):
        # always add the current point
        p = trajectory[i].copy()
        p['timestamp'] += time_shift
        enhanced_trajectory.append(p)

    trajectory = enhanced_trajectory
    return trajectory


def show_yaw_plot(yaws, new_spline, num_samples):
    print("Calculated yaws:", yaws)
    
    plt.figure(figsize=(10, 6))
    plt.plot(new_spline[:, 0], new_spline[:, 1], 'b-', linewidth=2, label="Trajectory path")
    plt.scatter(new_spline[:, 0], new_spline[:, 1], c='orange', s=20, label="Points")

    # Add arrows for yaw direction (every Nth point to reduce clutter)
    skip = max(1, num_samples // 25)
    arrow_len = np.mean(np.linalg.norm(np.diff(new_spline[:, :2], axis=0), axis=1)) * 20
    for i in range(0, num_samples, skip):
        yaw_rad = math.radians(yaws[i])
        dx = math.cos(yaw_rad) * arrow_len
        dy = math.sin(yaw_rad) * arrow_len
        plt.arrow(new_spline[i, 0], new_spline[i, 1], dx, dy,
                head_width=arrow_len * 0.3, head_length=arrow_len * 0.4,
                fc='red', ec='red', alpha=0.8)

    plt.xlabel("X [m]")
    plt.ylabel("Y [m]")
    plt.title("2D Spline Trajectory with Yaw Directions")
    plt.axis("equal")
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.show()


def shift_trajectory_time(traj, shift=-0.5, start_index=4):
    return [
        {**point, "timestamp": point["timestamp"] + shift}
        for point in traj[start_index:]
    ]

def convert_accel_to_attitude(accel_sp_world, g_accel, max_tilt_angle):
    """Converts a desired acceleration vector to roll/pitch setpoints."""
    ax_sp, ay_sp = accel_sp_world[0], accel_sp_world[1]
    ax_sp_body = ax_sp
    ay_sp_body = ay_sp

    pitch_sp_rad = np.clip(ax_sp_body / g_accel, -1, 1)
    roll_sp_rad = np.clip(ay_sp_body / g_accel, -1, 1)

    pitch_sp_deg = math.degrees(math.asin(pitch_sp_rad))
    roll_sp_deg = math.degrees(math.asin(roll_sp_rad))
    pitch_sp_deg_clipped = np.clip(pitch_sp_deg, -max_tilt_angle, max_tilt_angle)
    roll_sp_deg_clipped = np.clip(roll_sp_deg, -max_tilt_angle, max_tilt_angle)
    return roll_sp_deg_clipped, pitch_sp_deg_clipped


def catmull_rom_spline(points, num_points=50, alpha=0.5):
    pts = np.asarray(points, dtype=float)

    # Remove consecutive duplicates
    clean_pts = [pts[0]]
    for p in pts[1:]:
        if np.linalg.norm(p - clean_pts[-1]) > 1e-8:
            clean_pts.append(p)
    pts = np.array(clean_pts)

    n = len(pts)
    if n < 2:
        return pts.copy()
    if n == 2:
        t = np.linspace(0, 1, num_points)
        return np.outer(1 - t, pts[0]) + np.outer(t, pts[1])
    if n == 3:
        pts = np.vstack([pts[0], pts, pts[-1]])
        n = 4

    def tj(ti, pi, pj):
        d = np.linalg.norm(pj - pi)
        if d < 1e-8:  # avoid zero-length
            d = 1e-8
        return ti + d ** alpha

    out = []
    for i in range(n - 3):
        p0, p1, p2, p3 = pts[i], pts[i + 1], pts[i + 2], pts[i + 3]
        t0 = 0.0
        t1 = tj(t0, p0, p1)
        t2 = tj(t1, p1, p2)
        t3 = tj(t2, p2, p3)

        t_values = np.linspace(t1, t2, num_points, endpoint=False)
        for t in t_values:
            A1 = (t1 - t) / (t1 - t0) * p0 + (t - t0) / (t1 - t0) * p1
            A2 = (t2 - t) / (t2 - t1) * p1 + (t - t1) / (t2 - t1) * p2
            A3 = (t3 - t) / (t3 - t2) * p2 + (t - t2) / (t3 - t2) * p3

            B1 = (t2 - t) / (t2 - t0) * A1 + (t - t0) / (t2 - t0) * A2
            B2 = (t3 - t) / (t3 - t1) * A2 + (t - t1) / (t3 - t1) * A3

            C = (t2 - t) / (t2 - t1) * B1 + (t - t1) / (t2 - t1) * B2
            out.append(C)

    out.append(pts[-2])  # ensure last control point included
    return np.array(out)


def rasterize_cylinders_into_grid(grid: Grid3D, obstacles: object, safety_radius_m: object) -> None:
    nx, ny, nz = grid.dims
    for (cx, cy, cz), r, h in obstacles:
        rtot = r + safety_radius_m
        zmin = cz - h / 2.0
        zmax = cz + h / 2.0

        # Compute index bounds
        min_idx = np.maximum(grid.world_to_idx([cx - rtot, cy - rtot, zmin]), (0, 0, 0))
        max_idx = np.minimum(grid.world_to_idx([cx + rtot, cy + rtot, zmax]), (nx - 1, ny - 1, nz - 1))

        ix_range = np.arange(min_idx[0], max_idx[0] + 1)
        iy_range = np.arange(min_idx[1], max_idx[1] + 1)
        iz_range = np.arange(min_idx[2], max_idx[2] + 1)

        X, Y, Z = np.meshgrid(ix_range, iy_range, iz_range, indexing='ij')
        centers = grid.idx_to_world_center_vec(X, Y, Z)

        # XY distance
        dist_xy = np.sqrt((centers[..., 0] - cx) ** 2 + (centers[..., 1] - cy) ** 2)

        inside_xy = dist_xy <= rtot
        inside_z = (centers[..., 2] >= zmin) & (centers[..., 2] <= zmax)
        mask = inside_xy & inside_z

        grid.occ[ix_range[:, None, None],
        iy_range[None, :, None],
        iz_range[None, None, :]] |= mask


def astar_grid(grid: Grid3D, clearance_grid, start_w, goal_w, obstacles, safety_radius, backward_penalty=1.5,
               angle_penalty=1.2):
    """
    Optimized A* with intelligent penalties for smooth, safe, and efficient UAV paths,
    including a preference for a specific altitude range.
    """
    start_time = time.time()

    # --- Tunable weights for penalties ---
    vertical_heuristic_weight = 3.0
    clearance_incentive_weight = 5.0
    proximity_penalty_weight = 2.0
    # NEW: Controls how strongly to penalize paths outside the 2-5m range.
    height_penalty_weight = 1.5
    max_penalty_distance = safety_radius * 3.0

    # --- Setup and Locals ---
    start_idx = grid.world_to_idx(start_w)
    goal_idx = grid.world_to_idx(goal_w)
    if not grid.in_bounds(start_idx) or not grid.in_bounds(goal_idx):
        return None

    cell_size = grid.cell_size
    occ = grid.occ
    in_bounds = grid.in_bounds
    idx_to_world = grid.idx_to_world_center

    # --- Height-Aware Heuristic ---
    def heuristic(a, b):
        dx = (a[0] - b[0]) * cell_size
        dy = (a[1] - b[1]) * cell_size
        dz = (a[2] - b[2]) * cell_size
        # weight = vertical_heuristic_weight if dz < 0 else 1.0
        return math.sqrt(dx**2 + dy**2 + (dz)**2)
    
    nbrs = []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                if dx == 0 and dy == 0 and dz == 0: continue
                dist = math.sqrt(dx*dx + dy*dy + dz*dz) * cell_size
                inv = 1.0 / (dist + 1e-12)
                nbrs.append(((dx, dy, dz), dist, (dx * inv, dy * inv, dz * inv)))

    # --- A* Data Structures ---
    open_heap = []
    g_score = {}
    parent = {}
    heading = {}

    start_key = tuple(start_idx)
    goal_key = tuple(goal_idx)
    g_score[start_key] = 0.0
    heading[start_key] = (0.0, 0.0, 0.0)
    f0 = heuristic(start_key, goal_key)
    heapq.heappush(open_heap, (f0, 0.0, start_key))

    closed = set()
    max_iters = 500000
    iters = 0

    if occ[goal_key]: return None

    # --- A* Main Loop ---
    while open_heap and iters < max_iters:
        iters += 1
        f, gcur, node = heapq.heappop(open_heap)

        if gcur > g_score.get(node, float('inf')): continue

        if node == goal_key:
            path = [idx_to_world(goal_key)]
            cur = node
            while cur in parent:
                cur = parent[cur]
                path.append(idx_to_world(cur))
            # print(f"A* time: {time.time() - start_time}")
            return path[::-1]

        closed.add(node)

        prev_h = heading.get(node, (0.0, 0.0, 0.0))
        phx, phy, phz = prev_h
        nx0, ny0, nz0 = node

        for (dx, dy, dz), base_move_cost, dir_unit in nbrs:
            nb = (nx0 + dx, ny0 + dy, nz0 + dz)
            if not in_bounds(nb) or occ[nb]: continue

            tentative_g = gcur + base_move_cost
            dux, duy, duz = dir_unit

            # 1. Angle and Backward Penalty
            angle_cost, back_cost = 1.0, 1.0
            if (phx*phx + phy*phy + phz*phz)**0.5 > 1e-6:
                cosang = max(-1.0, min(1.0, phx * dux + phy * duy + phz * duz))
                angle = math.acos(cosang)
                angle_cost = 1.0 + (angle / math.pi) * (angle_penalty - 1.0)
                if cosang < 0:
                    back_cost = backward_penalty

            # 2. Clearance Incentive (Penalizes flying low under obstacles)
            clearance_incentive = 1.0
            for z_offset in range(1, 5):
                check_cell = (nb[0], nb[1], nb[2] + z_offset)
                if in_bounds(check_cell) and occ[check_cell]:
                    clearance_incentive += clearance_incentive_weight / z_offset
                    break

            # 3. Proximity Penalty (Fast lookup from pre-computed map)
            dist_to_obstacle = clearance_grid[nb]
            proximity_penalty = 1.0
            if dist_to_obstacle < max_penalty_distance:
                proximity_penalty = 1.0 + proximity_penalty_weight * ((max_penalty_distance - dist_to_obstacle) / max_penalty_distance)

            # 4. NEW: Height Preference Penalty
            height_preference_penalty = 1.0
            neighbor_height = idx_to_world(nb)[2]
            target_height_min = 200
            target_height_max = 500
            if neighbor_height < target_height_min:
                deviation = target_height_min - neighbor_height
                height_preference_penalty = 1.0 + height_penalty_weight * deviation
            elif neighbor_height > target_height_max:
                deviation = neighbor_height - target_height_max
                height_preference_penalty = 1.0 + height_penalty_weight * deviation

            # --- Combine all costs ---
            total_g = tentative_g * angle_cost * back_cost * clearance_incentive * proximity_penalty * height_preference_penalty

            if total_g < g_score.get(nb, float('inf')):
                g_score[nb] = total_g
                parent[nb] = node
                heading[nb] = dir_unit
                fnb = total_g + heuristic(nb, goal_key)
                heapq.heappush(open_heap, (fnb, total_g, nb))

    return None

def astar_grid_heading(self, grid: Grid3D, clearance_grid, start_w, goal_w, obstacles, safety_radius, backward_penalty=1.5,
                angle_penalty=1.2):
    """
    Optimized A* with a hard constraint that prevents any backward movement,
    ensuring the path always moves in a generally forward direction.
    """
    start_time = time.time()

    # --- Tunable weights for penalties (unchanged) ---
    vertical_heuristic_weight = 3.0
    clearance_incentive_weight = 5.0
    proximity_penalty_weight = 2.0
    height_penalty_weight = 1.5
    max_penalty_distance = safety_radius * 3.0

    # --- Setup and Locals (unchanged) ---
    start_idx = grid.world_to_idx(start_w)
    goal_idx = grid.world_to_idx(goal_w)
    if not grid.in_bounds(start_idx) or not grid.in_bounds(goal_idx):
        return None

    cell_size = grid.cell_size
    occ = grid.occ
    in_bounds = grid.in_bounds
    idx_to_world = grid.idx_to_world_center

    # --- Heuristic (unchanged) ---
    def heuristic(a, b):
        dx = (a[0] - b[0]) * cell_size
        dy = (a[1] - b[1]) * cell_size
        dz = (a[2] - b[2]) * cell_size
        return math.sqrt(dx**2 + dy**2 + (dz)**2)

    # Precompute neighbors (unchanged)
    nbrs = []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                if dx == 0 and dy == 0 and dz == 0: continue
                dist = math.sqrt(dx*dx + dy*dy + dz*dz) * cell_size
                inv = 1.0 / (dist + 1e-12)
                nbrs.append(((dx, dy, dz), dist, (dx * inv, dy * inv, dz * inv)))

    # --- A* Data Structures ---
    open_heap = []
    g_score = {}
    parent = {}
    heading = {}

    start_key = tuple(start_idx)
    goal_key = tuple(goal_idx)
    g_score[start_key] = 0.0
    # MODIFICATION: Initialize heading to a non-zero vector to start the search.
    # This assumes a general "forward" direction initially.
    heading[start_key] = np.array([1.0, 0.0, 0.0], dtype=float)
    f0 = heuristic(start_key, goal_key)
    heapq.heappush(open_heap, (f0, 0.0, start_key))

    closed = set()
    max_iters = 500000
    iters = 0

    if occ[goal_key]: return None

    # --- A* Main Loop ---
    while open_heap and iters < max_iters:
        iters += 1
        f, gcur, node = heapq.heappop(open_heap)

        if gcur > g_score.get(node, float('inf')): continue

        if node == goal_key:
            path = [idx_to_world(goal_key)]
            cur = node
            while cur in parent:
                cur = parent[cur]
                path.append(idx_to_world(cur))
            return path[::-1]

        closed.add(node)

        current_heading = heading.get(node)
        nx0, ny0, nz0 = node

        for (dx, dy, dz), base_move_cost, dir_unit in nbrs:
            nb = (nx0 + dx, ny0 + dy, nz0 + dz)
            if not in_bounds(nb) or occ[nb]: continue

            # --- NEW: HARD CONSTRAINT FOR FORWARD MOVEMENT ---
            new_direction = np.array(dir_unit, dtype=float)

            # Calculate the dot product between the current heading and the new direction.
            # If it's negative, the angle is > 90 degrees, so it's a backward move.
            if np.dot(current_heading, new_direction) < 0:
                continue # Prune this neighbor, it's a backward move.
            # --- END OF NEW LOGIC ---

            tentative_g = gcur + base_move_cost
            
            # The soft backward penalty is no longer needed
            angle_cost, back_cost = 1.0, 1.0

            # Other penalties remain the same
            clearance_incentive = 1.0
            for z_offset in range(1, 5):
                check_cell = (nb[0], nb[1], nb[2] + z_offset)
                if in_bounds(check_cell) and occ[check_cell]:
                    clearance_incentive += clearance_incentive_weight / z_offset
                    break

            dist_to_obstacle = clearance_grid[nb]
            proximity_penalty = 1.0
            if dist_to_obstacle < max_penalty_distance:
                proximity_penalty = 1.0 + proximity_penalty_weight * ((max_penalty_distance - dist_to_obstacle) / max_penalty_distance)

            height_preference_penalty = 1.0
            neighbor_height = idx_to_world(nb)[2] # In cm
            target_height_min = 200.0
            target_height_max = 500.0
            if neighbor_height < target_height_min:
                deviation = target_height_min - neighbor_height
                height_preference_penalty = 1.0 + height_penalty_weight * deviation
            elif neighbor_height > target_height_max:
                deviation = neighbor_height - target_height_max
                height_preference_penalty = 1.0 + height_penalty_weight * deviation

            # --- Combine all costs ---
            total_g = tentative_g * angle_cost * back_cost * clearance_incentive * proximity_penalty * height_preference_penalty

            if total_g < g_score.get(nb, float('inf')):
                g_score[nb] = total_g
                parent[nb] = node
                heading[nb] = new_direction # Store the valid, forward direction
                fnb = total_g + heuristic(nb, goal_key)
                heapq.heappush(open_heap, (fnb, total_g, nb))

    return None

def find_nearest_safe_cell(grid, clearance_grid, start_idx, safety_radius_cm):
    """
    Finds the closest cell to start_idx that is not occupied AND
    is at least safety_radius_cm away from any obstacle.
    """
    # Check if the start cell is already safe
    if not grid.occ[start_idx] and clearance_grid[start_idx] >= 2 * safety_radius_cm:
        return start_idx

    q = deque([start_idx])
    visited = {start_idx}
    
    # Pre-generate 3D neighbor offsets
    nbrs = []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                if dx == 0 and dy == 0 and dz == 0: continue
                nbrs.append((dx, dy, dz))

    while q:
        current_idx = q.popleft()
        
        for (dx, dy, dz) in nbrs:
            nb_idx = (current_idx[0] + dx, current_idx[1] + dy, current_idx[2] + dz)
            
            if not grid.in_bounds(nb_idx) or nb_idx in visited:
                continue
                
            # --- THIS IS THE NEW SAFETY CHECK ---
            if not grid.occ[nb_idx] and clearance_grid[nb_idx] >= 2 * safety_radius_cm:
                print(f"[Worker] Snapped unsafe point {start_idx} to safe cell {nb_idx}")
                return nb_idx
                
            visited.add(nb_idx)
            q.append(nb_idx)
    
    print(f"[Worker] Warning: Could not find any safe cell near {start_idx}. Using original point.")
    return start_idx # Failsafe

def snap_waypoint_to_safe_cell(grid, start_point_w, target_point_w):
    """
    Checks if a target point is in an occupied cell. If so, "snaps" it
    to the closest safe cell along the line-of-sight from the start point.
    """
    target_idx = grid.world_to_idx(target_point_w)
    
    # 1. If the target is already safe, just return it.
    if not grid.occ[target_idx]:
        return target_point_w

    print(f"[Worker] Warning: Waypoint at {target_point_w} is in an occupied cell (safety radius). Snapping...")

    # 2. If it's occupied, sample along the line from start to target
    # We sample in reverse, from target back to start
    SAMPLE_POINTS = 20 # Number of points to check along the line
    for i in range(SAMPLE_POINTS):
        # Linearly interpolate between start and target
        # i=0 -> t=0.0 (at the target)
        # i=19 -> t=0.95 (near the start)
        t = (i / SAMPLE_POINTS)
        snapped_point_w = target_point_w * (1.0 - t) + start_point_w * t
        
        snapped_idx = grid.world_to_idx(snapped_point_w)
        
        # 3. Return the first point we find that is NOT occupied
        if not grid.occ[snapped_idx]:
            print(f"[Worker] Snapped point to {snapped_point_w}")
            return snapped_point_w

    # 4. Failsafe: If the entire line is occupied (e.g., start is also in an obstacle),
    # just return the original (unsafe) point and let the planner fail,
    # which is safer than returning a nonsensical point.
    print(f"[Worker] Failsafe: Entire line to waypoint is occupied. Using original unsafe point.")
    return target_point_w
