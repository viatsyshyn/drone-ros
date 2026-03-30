import numpy as np
import math
from scipy.interpolate import interp1d
import cv2
import os

FORMATION_OFFSET_BEHIND = 200  # How far behind the leader
FORMATION_OFFSET_SIDE = 200   # How far to the side

def generate_formation_waypoints(start, target, step_dist, formation_type = None, formation_distance = None):
    """
    Generates waypoint arrays for a 3-drone formation.

    Returns:
        dict: A dictionary containing 'leader', 'left', and 'right' waypoint lists.
    """
    waypoints = {'leader': [], 'left': [], 'right': []}

    # --- 1. Calculate Path Vector and Direction ---
    path_vector = target - start
    total_distance = np.linalg.norm(path_vector)
    print(f"Target: {target}, start: {start}, step_dist: {step_dist}")
    print(total_distance)

    
    # Handle zero distance case
    if total_distance < 1e-6:
        waypoints['leader'].append(start)
        waypoints['left'].append(start) # All drones stack at the start
        waypoints['right'].append(start)
        return waypoints

    path_direction = path_vector / total_distance
    print(path_direction)

    # --- 2. Calculate Path Yaw and Rotation Matrix ---
    # Get the yaw (heading) of the path in the XY plane
    path_yaw_rad = np.arctan2(path_direction[1], path_direction[0])
    
    # Create the 2D rotation matrix to orient the formation
    c, s = np.cos(path_yaw_rad), np.sin(path_yaw_rad)
    rotation_matrix_2d = np.array([[c, -s], 
                                   [s,  c]])

    # --- 3. Generate Leader Waypoints ---
    # Create a list of distances along the path
    # e.g., [10.0, 20.0, 30.0, 40.0, 50.0]
    segment_distances = np.arange(step_dist, total_distance, step_dist)
    
    # Add the final target point. This handles the "less than 10 meters" case.
    all_distances = np.append(segment_distances, total_distance)
    
    # Calculate all leader waypoints
    for dist in all_distances:
        waypoints['leader'].append(start + path_direction * dist)
        
    # --- 4. Calculate Wingman Waypoints ---
    for leader_pos in waypoints['leader']:
        left_pos, right_pos = _calculate_wingman_pos(leader_pos, rotation_matrix_2d, leader_pos[2], formation_type, formation_distance)
        waypoints['left'].append(left_pos)
        waypoints['right'].append(right_pos)

    return waypoints

def generate_circle_formation_waypoints(center, radius, step_dist, start_angle_deg=0, total_angle_deg=360, height=5.0, formation_type=None, formation_distance=None):
    """
    Generates waypoints for a 3-drone formation flying in a circle.

    Args:
        center (list/np.array): [x, y] center of the circle.
        radius (float): Radius of the circle in meters.
        step_dist (float): Approximate distance between waypoints along the arc.
        start_angle_deg (float): Starting angle in degrees (0 is East/Right).
        total_angle_deg (float): Total arc to cover (360 for full circle).
        height (float): Altitude for the circle.
        formation_type (str): Type of formation (passed to wingman calc).
        formation_distance (float): Distance for wingmen.

    Returns:
        dict: A dictionary containing 'leader', 'left', and 'right' waypoint lists.
    """
    waypoints = {'leader': [], 'left': [], 'right': []}
    
    center = np.array(center[:2]) # Ensure we only use X, Y for center calculation
    
    # 1. Calculate number of steps
    circumference = 2 * np.pi * radius * (total_angle_deg / 360.0)
    num_steps = int(np.ceil(circumference / step_dist))
    
    # Generate angles
    angles = np.linspace(
        math.radians(start_angle_deg), 
        math.radians(start_angle_deg + total_angle_deg), 
        num_steps
    )
    
    for i, theta in enumerate(angles):
        # --- 2. Calculate Leader Position ---
        # Parametric circle equation: x = cx + r*cos(t), y = cy + r*sin(t)
        lx = center[0] + radius * np.cos(theta)
        ly = center[1] + radius * np.sin(theta)
        lz = height
        
        leader_pos = np.array([lx, ly, lz])
        waypoints['leader'].append(leader_pos)
        
        # --- 3. Calculate Heading (Tangent to Circle) ---
        # The tangent vector direction is (-sin(t), cos(t)) for counter-clockwise
        # We need this to orient the formation correctly
        
        # Tangent vector (velocity direction)
        tangent_x = -np.sin(theta)
        tangent_y = np.cos(theta)
        
        # Yaw angle of the tangent
        path_yaw_rad = np.arctan2(tangent_y, tangent_x)
        
        # Create rotation matrix for this specific waypoint
        c, s = np.cos(path_yaw_rad), np.sin(path_yaw_rad)
        rotation_matrix_2d = np.array([[c, -s], 
                                       [s,  c]])
        
        # --- 4. Calculate Wingman Waypoints ---
        left_pos, right_pos = _calculate_wingman_pos(
            leader_pos, 
            rotation_matrix_2d, 
            height, 
            formation_type, 
            formation_distance
        )
        
        waypoints['left'].append(left_pos)
        waypoints['right'].append(right_pos)

    return waypoints

def _calculate_wingman_pos(leader_pos, rotation_matrix, altitude, formation_type = None, formation_distance = None):
    """
    Calculates the world-frame positions for the left and right wingmen.
    """
    # Define offsets in the leader's body-frame
    # [X (forward), Y (left)]
    match formation_type:
        case "triangle":
            second = [-formation_distance, formation_distance]
            third = [-formation_distance, -formation_distance]
        case "key":
            second = [-formation_distance, formation_distance]
            third = [formation_distance, -formation_distance]
        case "row":
            second = [0.0, formation_distance]
            third = [0.0, -formation_distance]

    if formation_type is None:
        left_offset_body = np.array([-FORMATION_OFFSET_BEHIND, FORMATION_OFFSET_SIDE])
        right_offset_body = np.array([-FORMATION_OFFSET_BEHIND, -FORMATION_OFFSET_SIDE])
    else:
        left_offset_body = second
        right_offset_body = third
    # Rotate offsets to match the leader's world-frame yaw
    left_offset_world = rotation_matrix.dot(left_offset_body)
    right_offset_world = rotation_matrix.dot(right_offset_body)
    
    # Create the 3D positions, matching the leader's altitude
    left_pos = np.array([
        leader_pos[0] + left_offset_world[0],
        leader_pos[1] + left_offset_world[1],
        leader_pos[2]
    ])
    right_pos = np.array([
        leader_pos[0] + right_offset_world[0],
        leader_pos[1] + right_offset_world[1],
        leader_pos[2]
    ])
    
    return left_pos, right_pos

def generate_trajectory_from_image(map_image_path, map_bounds, start, target, step_dist, formation_type="triangle", formation_distance=200.0, save_img=False):
    """
    Parses a green trajectory line from an image, generates formation waypoints,
    and saves a debug image showing the leader points.
    
    Args:
        map_image_path (str): Path to the PNG with the green trajectory.
        map_bounds (list): [[min_x, min_y, min_z], [max_x, max_y, max_z]] defining world scale.
        start (np.array): Start position [x, y, z] (Used to determine path direction).
        target (np.array): Target position [x, y, z] (Used to define end of path).
        step_dist (float): Distance between waypoints in meters.
    """
    waypoints = {'leader': [], 'left': [], 'right': []}

    # --- 1. Load and Process Image ---
    img = cv2.imread(map_image_path)
    if img is None:
        print(f"Error: Could not load map {map_image_path}")
        return waypoints

    # Convert to RGB for color masking
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Define Green Color Range (Bright green line)
    lower_green = np.array([0, 150, 0])
    upper_green = np.array([100, 255, 100])
    mask = cv2.inRange(img_rgb, lower_green, upper_green)

    # Find pixel coordinates of the green line
    # pixel_v (rows) -> World X
    # pixel_u (cols) -> World Y
    pixel_v, pixel_u = np.where(mask > 0)
    
    if len(pixel_v) == 0:
        print("Error: No green trajectory found in image.")
        return waypoints

    # --- 2. Map Pixels to World Coordinates ---
    # Unpack bounds
    min_x, min_y = map_bounds[0][0], map_bounds[0][1]
    max_x, max_y = map_bounds[1][0], map_bounds[1][1]
    range_x = max_x - min_x
    range_y = max_y - min_y
    height_pix, width_pix = img.shape[:2]

    # Group pixels by Row (V) to find the center of the line width
    unique_v = np.unique(pixel_v)
    path_points = []

    for v in unique_v:
        # Get all U (width) indices for this row V
        u_indices = pixel_u[pixel_v == v]
        avg_u = np.mean(u_indices)
        
        # Convert Pixel -> World
        # V (Height) -> X 
        # U (Width) -> Y
        norm_x = v / (height_pix - 1)
        norm_y = avg_u / (width_pix - 1)
        
        wx = norm_x * range_x + min_x
        wy = norm_y * range_y + min_y
        
        path_points.append([wx, wy])

    path_points = np.array(path_points)

    # --- 3. Sort and Filter Path ---
    # Sort points by X to create a monotonic line
    path_points = path_points[path_points[:, 0].argsort()]

    # Determine direction based on 'start' and 'target' args
    if start[0] > target[0]:
        path_points = path_points[::-1] # Reverse

    # Crop path to only be between start and target X
    x_min_limit = min(start[0], target[0])
    x_max_limit = max(start[0], target[0])
    
    # Apply buffer
    mask_limit = (path_points[:, 0] >= x_min_limit - 1) & (path_points[:, 0] <= x_max_limit + 1)
    path_points = path_points[mask_limit]
    
    if len(path_points) < 2:
        print("Error: Path too short after cropping.")
        return waypoints

    # --- 4. Interpolate for Even Step Distance ---
    # Calculate cumulative distance along the raw jagged path
    diffs = np.diff(path_points, axis=0)
    dists = np.linalg.norm(diffs, axis=1)
    cumulative_dist = np.insert(np.cumsum(dists), 0, 0)
    total_path_len = cumulative_dist[-1]

    # Create Interpolators: Distance -> X, Distance -> Y
    fx = interp1d(cumulative_dist, path_points[:, 0], kind='linear')
    fy = interp1d(cumulative_dist, path_points[:, 1], kind='linear')

    # Generate new distance steps
    steps = np.arange(0, total_path_len, step_dist)
    
    lookahead = max(step_dist * 0.5, 100.0) 
    
    for s in steps:
        # 1. Get Position
        curr_x = float(fx(s))
        curr_y = float(fy(s))
        curr_z = start[2] # Maintain constant altitude from start
        
        leader_pos = np.array([curr_x, curr_y, curr_z])
        waypoints['leader'].append(leader_pos)
        
        # 2. Calculate Orientation (Yaw)
        s_next = min(s + lookahead, total_path_len)
        
        # Fallback: If at the very end of the line, look backward to find the final tangent
        if s_next == s:
            s_prev = max(s - lookahead, 0)
            dx = curr_x - float(fx(s_prev))
            dy = curr_y - float(fy(s_prev))
        else:
            dx = float(fx(s_next)) - curr_x
            dy = float(fy(s_next)) - curr_y
        
        # Yaw angle
        yaw = np.arctan2(dy, dx)
        c, si = np.cos(yaw), np.sin(yaw)
        rot_matrix = np.array([[c, -si], [si, c]])
        
        # 3. Calculate Wingmen
        l_pos, r_pos = _calculate_wingman_pos(leader_pos, rot_matrix, curr_z, formation_type, formation_distance)
        waypoints['left'].append(l_pos)
        waypoints['right'].append(r_pos)
        
    left_target = [target[0] - formation_distance, target[1] + formation_distance, target[2]]
    right_target = [target[0] - formation_distance, target[1] - formation_distance, target[2]]

    waypoints['leader'].append(target)
    waypoints['left'].append(left_target)
    waypoints['right'].append(right_target)
    print(f"Generated {len(waypoints['leader'])} waypoints from map.")

    # --- 6. Save Visualization Image ---
    # Use the original image to draw on
    if save_img:
        viz_img = img.copy() 
        
        for wp in waypoints['leader']:
            wx, wy = wp[0], wp[1]
            
            # Convert World back to Normalized 0.0-1.0
            norm_x = (wx - min_x) / range_x if range_x > 0 else 0
            norm_y = (wy - min_y) / range_y if range_y > 0 else 0
            
            # Convert Normalized back to Pixel (V=X, U=Y)
            pixel_v = int(norm_x * (height_pix - 1))
            pixel_u = int(norm_y * (width_pix - 1))
            
            # Clamp to image bounds just in case
            pixel_v = max(0, min(pixel_v, height_pix - 1))
            pixel_u = max(0, min(pixel_u, width_pix - 1))
            
            # Draw Red Dot (BGR format for cv2)
            # cv2.circle takes coordinates as (u, v) / (x, y)
            cv2.circle(viz_img, (pixel_u, pixel_v), radius=6, color=(0, 0, 255), thickness=-1)
            
        for wp in waypoints['left']:
            wx, wy = wp[0], wp[1]
            
            # Convert World back to Normalized 0.0-1.0
            norm_x = (wx - min_x) / range_x if range_x > 0 else 0
            norm_y = (wy - min_y) / range_y if range_y > 0 else 0
            
            # Convert Normalized back to Pixel (V=X, U=Y)
            pixel_v = int(norm_x * (height_pix - 1))
            pixel_u = int(norm_y * (width_pix - 1))
            
            # Clamp to image bounds just in case
            pixel_v = max(0, min(pixel_v, height_pix - 1))
            pixel_u = max(0, min(pixel_u, width_pix - 1))
            
            # Draw Red Dot (BGR format for cv2)
            # cv2.circle takes coordinates as (u, v) / (x, y)
            cv2.circle(viz_img, (pixel_u, pixel_v), radius=6, color=(0, 255, 255), thickness=-1)
        
        for wp in waypoints['right']:
            wx, wy = wp[0], wp[1]
            
            # Convert World back to Normalized 0.0-1.0
            norm_x = (wx - min_x) / range_x if range_x > 0 else 0
            norm_y = (wy - min_y) / range_y if range_y > 0 else 0
            
            # Convert Normalized back to Pixel (V=X, U=Y)
            pixel_v = int(norm_x * (height_pix - 1))
            pixel_u = int(norm_y * (width_pix - 1))
            
            # Clamp to image bounds just in case
            pixel_v = max(0, min(pixel_v, height_pix - 1))
            pixel_u = max(0, min(pixel_u, width_pix - 1))
            
            # Draw Red Dot (BGR format for cv2)
            # cv2.circle takes coordinates as (u, v) / (x, y)
            cv2.circle(viz_img, (pixel_u, pixel_v), radius=6, color=(255, 0, 255), thickness=-1)
            
        # Construct output filename
        base, ext = os.path.splitext(map_image_path)
        output_path = f"{base}_waypoints_debug{ext}"
        
        cv2.imwrite(output_path, viz_img)
        print(f"Saved waypoint visualization to: {output_path}")

    return waypoints