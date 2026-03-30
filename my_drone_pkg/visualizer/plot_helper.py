import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import Slider
from matplotlib.patches import Circle
import mpl_toolkits.mplot3d.art3d as art3d
import json
import matplotlib.cm as cm
from scipy.spatial.transform import Rotation
import os
from collections import defaultdict

def plot_paths(grid, path, astar_path, start_w, goal_w, calculated_points = [], show_free=False, x_expand=1.0, y_expand=2.0, downsample=1):
    """
    Visualize 3D grid with obstacles and two distinct A* paths with proper axis scaling.
    """
    fig = plt.figure(figsize=(13, 9))
    ax = fig.add_subplot(111, projection='3d')

    # --- Compute world extents from grid (code is unchanged) ---
    origin = np.array(grid.origin, dtype=float)
    nx, ny, nz = grid.dims
    cell = float(grid.cell_size)
    min_x, max_x = origin[0], origin[0] + nx * cell
    min_y, max_y = origin[1], origin[1] + ny * cell
    min_z, max_z = origin[2], origin[2] + nz * cell
    x_center, y_center = 0.5 * (min_x + max_x), 0.5 * (min_y + max_y)
    half_x, half_y = 0.5 * (max_x - min_x), 0.5 * (max_y - min_y)
    new_half_x, new_half_y = half_x * float(x_expand), half_y * float(y_expand)
    new_min_x, new_max_x = x_center - new_half_x, x_center + new_half_x
    new_min_y, new_max_y = y_center - new_half_y, y_center + new_half_y

    # --- Plot obstacles (code is unchanged) ---
    occ_idxs = np.argwhere(grid.occ)
    if occ_idxs.size:
        if downsample > 1:
            occ_idxs = occ_idxs[::downsample]
        occ_world = np.array([grid.idx_to_world_center(tuple(idx)) for idx in occ_idxs])
        ax.scatter(occ_world[:, 0], occ_world[:, 1], occ_world[:, 2],
                c='gray', marker='s', s=6, alpha=0.5, label='Obstacles')

    # --- Plot free cells (code is unchanged) ---
    if show_free:
        # ... (code for plotting free cells) ...
        pass

    # --- MODIFIED SECTION: Plot both paths with different styles ---

    # Plot the first path (e.g., the final, smoothed path) as a solid red line
    if path is not None and len(path) > 1:
        path_arr_1 = np.array(path)
        ax.plot(path_arr_1[:, 0], path_arr_1[:, 1], path_arr_1[:, 2],
                'r-', linewidth=3, label='Final Path') # Solid red line

    # Plot the second path (e.g., the raw A* path) as a dashed orange line
    if astar_path is not None and len(astar_path) > 1:
        path_arr_2 = np.array(astar_path)
        ax.plot(path_arr_2[:, 0], path_arr_2[:, 1], path_arr_2[:, 2],
                '#FFA500', linestyle='--', linewidth=2, label='Raw A* Path') # Dashed orange line

    # --- END OF MODIFIED SECTION ---
    if calculated_points is not None and len(calculated_points) > 0:
        # Convert grid indices to world coordinates
        expanded_world = np.array([grid.idx_to_world_center(idx) for idx in calculated_points])
        
        ax.scatter(expanded_world[:, 0], expanded_world[:, 1], expanded_world[:, 2],
                   c='purple', marker='.', s=1, alpha=0.5, label='Calculated Nodes')



    # --- Plot Start and Goal (code is unchanged) ---
    ax.scatter(start_w[0], start_w[1], start_w[2], c='green', s=100, marker='o', label='Start')
    ax.scatter(goal_w[0], goal_w[1], goal_w[2], c='blue', s=100, marker='^', label='Goal')

    # --- Apply limits and scaling (code is unchanged) ---
    ax.set_xlim(new_min_x, new_max_x)
    ax.set_ylim(new_min_y, new_max_y)
    ax.set_zlim(min_z, max_z)
    x_span, y_span, z_span = new_max_x - new_min_x, new_max_y - new_min_y, max_z - min_z
    ax.set_box_aspect((x_span, y_span, z_span))

    # --- Labels, title, and view (code is unchanged) ---
    ax.set_xlabel('X [cm]')
    ax.set_ylabel('Y [cm]')
    ax.set_zlabel('Z [cm]')
    ax.set_title('A* Path Planning Visualization (scaled X and Y)')
    ax.legend()
    ax.view_init(elev=30, azim=135)
    plt.tight_layout()
    plt.show()

def plot_astar_result(grid, path, start_w, goal_w, show_free=False, x_expand=1.0, y_expand=2.0, downsample=1):
    """
    Visualize 3D grid with obstacles and A* path with proper axis scaling.

    Args:
        grid: Grid3D object with .occ (bool ndarray), .origin (3,), .cell_size, .dims
        path: list of world points [[x,y,z], ...]
        start_w, goal_w: world coords (x,y,z)
        show_free: whether to show free cells (slow on large grids)
        x_expand: expand visual scale in X dimension (1.0 = real scale)
        y_expand: expand visual scale in Y dimension (1.0 = real scale)
        downsample: plot every Nth occupied cell to speed up rendering
    """
    fig = plt.figure(figsize=(13, 9))
    ax = fig.add_subplot(111, projection='3d')

    # --- Compute world extents from grid ---
    origin = np.array(grid.origin, dtype=float)
    nx, ny, nz = grid.dims
    cell = float(grid.cell_size)

    min_x = origin[0]
    max_x = origin[0] + nx * cell
    min_y = origin[1]
    max_y = origin[1] + ny * cell
    min_z = origin[2]
    max_z = origin[2] + nz * cell

    # --- Expand X and Y extents symmetrically ---
    x_center = 0.5 * (min_x + max_x)
    y_center = 0.5 * (min_y + max_y)

    half_x = 0.5 * (max_x - min_x)
    half_y = 0.5 * (max_y - min_y)

    new_half_x = half_x * float(x_expand)
    new_half_y = half_y * float(y_expand)

    new_min_x = x_center - new_half_x
    new_max_x = x_center + new_half_x
    new_min_y = y_center - new_half_y
    new_max_y = y_center + new_half_y

    # --- Plot obstacles (downsample for performance) ---
    occ_idxs = np.argwhere(grid.occ)
    if occ_idxs.size:
        if downsample and downsample > 1:
            occ_idxs = occ_idxs[::downsample]
        occ_world = np.array([grid.idx_to_world_center(tuple(idx)) for idx in occ_idxs])
        ax.scatter(occ_world[:, 0], occ_world[:, 1], occ_world[:, 2],
                    c='gray', marker='s', s=6, alpha=0.5, label='Obstacles')

    # --- Optional: plot free cells ---
    if show_free:
        free_idxs = np.argwhere(~grid.occ)
        if free_idxs.size and downsample and downsample > 1:
            free_idxs = free_idxs[::downsample * 5]
        if free_idxs.size:
            free_world = np.array([grid.idx_to_world_center(tuple(idx)) for idx in free_idxs])
            ax.scatter(free_world[:, 0], free_world[:, 1], free_world[:, 2],
                        c='lightblue', marker='.', s=2, alpha=0.08, label='Free')

    # --- Plot path ---
    if path is not None and len(path) > 1:
        path_arr = np.array(path)
        ax.plot(path_arr[:, 0], path_arr[:, 1], path_arr[:, 2],
                'r-', linewidth=3, label='Planned Path')
        
    
    # --- Start and Goal ---
    ax.scatter(start_w[0], start_w[1], start_w[2], c='green', s=100, marker='o', label='Start')
    ax.scatter(goal_w[0], goal_w[1], goal_w[2], c='blue', s=100, marker='^', label='Goal')

    # --- Apply limits ---
    ax.set_xlim(new_min_x, new_max_x)
    ax.set_ylim(new_min_y, new_max_y)
    ax.set_zlim(min_z, max_z)

    # --- Maintain true-to-scale 3D proportions ---
    x_span = new_max_x - new_min_x
    y_span = new_max_y - new_min_y
    z_span = max_z - min_z
    ax.set_box_aspect((x_span, y_span, z_span))

    # --- Labels, title, and view ---
    ax.set_xlabel('X [cm]')
    ax.set_ylabel('Y [cm]')
    ax.set_zlabel('Z [cm]')
    ax.set_title('A* Path Planning Visualization (scaled X and Y)')
    ax.legend()
    ax.view_init(elev=30, azim=135)
    plt.tight_layout()
    plt.show()

def visualize_all_shortcut_sessions(all_shortcut_sessions):
    """
    Creates an interactive plot with a SINGLE slider to visualize each
    planning session run during the flight, with correct and consistent axis scaling.
    """
    if len(all_shortcut_sessions) == 0:
        print("No shortcut sessions found to visualize. Run the simulation first.")
        return

    all_sessions = all_shortcut_sessions

    fig = plt.figure(figsize=(15, 12))
    ax = fig.add_subplot(111, projection='3d')
    plt.subplots_adjust(bottom=0.2) # Make space for the slider

    # --- 1. Calculate GLOBAL bounds for all sessions to keep the plot stable ---
    all_points = []
    for session in all_sessions:
        all_points.extend(session["original_path"])
    all_points = np.array(all_points)
    min_x, max_x = all_points[:, 0].min(), all_points[:, 0].max()
    min_y, max_y = all_points[:, 1].min(), all_points[:, 1].max()
    min_z, max_z = all_points[:, 2].min(), all_points[:, 2].max()

    # --- 2. Draw Static Elements (drawn only once) ---
    # We plot the obstacles from the first session as they are likely the same
    obstacles = all_sessions[0]["obstacles"]
    obstacle_plotted = False
    for (center, radius, height) in obstacles:
        # Generate points for the cylinder wall surface
        z_range = np.linspace(center[2] - height/2, center[2] + height/2, 2)
        theta_range = np.linspace(0, 2 * np.pi, 50)
        theta_grid, z_grid = np.meshgrid(theta_range, z_range)
        x_grid = center[0] + radius * np.cos(theta_grid)
        y_grid = center[1] + radius * np.sin(theta_grid)
        
        # Plot the cylindrical wall
        ax.plot_surface(x_grid, y_grid, z_grid, alpha=0.3, color='gray',
                        label='Obstacles' if not obstacle_plotted else "")
        obstacle_plotted = True
        
        # Plot the top and bottom caps for better visibility
        theta_cap = np.linspace(0, 2 * np.pi, 50)
        x_cap = center[0] + radius * np.cos(theta_cap)
        y_cap = center[1] + radius * np.sin(theta_cap)
        ax.plot(x_cap, y_cap, center[2] + height/2, color='dimgray', alpha=0.5)
        ax.plot(x_cap, y_cap, center[2] - height/2, color='dimgray', alpha=0.5)

    # --- 3. Set the Axis Scaling and Aspect Ratio ONCE ---
    x_span, y_span, z_span = max_x - min_x, max_y - min_y, max_z - min_z
    ax.set_box_aspect((x_span, y_span * 3, z_span)) # This is the key to fixing the shape
    ax.set_xlabel('X [cm]'); ax.set_ylabel('Y [cm]'); ax.set_zlabel('Z [cm]')

    # --- 4. Prepare for Dynamic Plotting ---
    dynamic_plots = []

    def update(val):
        """This function is called by the slider."""
        session_idx = int(session_slider.val)
        session = all_sessions[session_idx]

        # --- Instead of ax.cla(), just remove the old path plots ---
        for plot in dynamic_plots:
            plot.remove()
        dynamic_plots.clear()

        # Redraw the dynamic elements for the selected session
        original_path = session["original_path"]
        final_path = session["final_path"]
        safety_radius = session["safety_radius"]

        # Original A* Path for this session
        # plot, = ax.plot(original_path[:, 0], original_path[:, 1], original_path[:, 2], 'k--', linewidth=1, alpha=0.3, label='Original A* Path')
        # dynamic_plots.append(plot)
        # --- MODIFIED SECTION ---
        # 1. Plot the original A* path as a dashed line
        plot, = ax.plot(original_path[:, 0], original_path[:, 1], original_path[:, 2], 'k--',
                        linewidth=1, alpha=0.3, label='Original A* Path')
        dynamic_plots.append(plot)

        # 2. NEW: Plot all individual points from the original path
        plot = ax.scatter(original_path[:, 0], original_path[:, 1], original_path[:, 2],
                        c='gray', marker='.', s=15, alpha=0.5, label='A* Path Nodes')
        dynamic_plots.append(plot)
    # --- END OF MODIFIED SECTION ---
        # Final Shortcut Path for this session
        plot, = ax.plot(final_path[:, 0], final_path[:, 1], final_path[:, 2], 'b-', linewidth=3, marker='o', label='Final Shortcut Path')
        dynamic_plots.append(plot)

        # Start and Goal for this session
        start_point = original_path[0]
        # Create a circle patch
        p = Circle((start_point[0], start_point[1]), safety_radius, facecolor='lime', alpha=0.7, label='Start (Safety Radius)')
        # Add the patch to the 3D plot at the correct Z-height
        ax.add_patch(p)
        art3d.pathpatch_2d_to_3d(p, z=start_point[2], zdir="z")
        dynamic_plots.append(p) # Add patch to dynamic plots to be cleared

        # plot1 = ax.scatter(original_path[0][0], original_path[0][1], original_path[0][2], c='lime', s=150, label='Start')
        plot2 = ax.scatter(original_path[-1][0], original_path[-1][1], original_path[-1][2], c='cyan', s=150, label='Goal')
        # dynamic_plots.append(plot1)
        dynamic_plots.append(plot2)
        
        ax.set_title(f'Path Planning Session {session_idx + 1}/{len(all_sessions)}')
        ax.legend()
        ax.view_init(elev=30, azim=135)
        plt.tight_layout()
        fig.canvas.draw_idle()

    # --- 5. Create the SINGLE Slider ---
    ax_slider = plt.axes([0.25, 0.1, 0.65, 0.03])
    session_slider = Slider(
        ax=ax_slider,
        label='Planning Session',
        valmin=0,
        valmax=len(all_sessions) - 1,
        valinit=0,
        valstep=1
    )
    session_slider.on_changed(update)

    # Initial plot of the first session
    update(0)
    plt.show()

# INFO: SEQUENTUAL VERSION (STATIC SCALE - LOCAL MAP - DIFFERENT TARGET)
def visualize_sessions_from_file(filename):
    """
    Loads mission history and visualizes them sequentially.
    Implements a 'Panning Camera' with fixed zoom level and fixed Z-scale (0-1000).
    
    UPDATED: Marks ANY path ending at the final mission coordinates as a Gold Star.
    """
    # --- 1. Load Data ---
    try:
        with open(filename, 'r') as f:
            raw_data = json.load(f)
    except Exception as e:
        print(f"Error loading file: {e}")
        return

    # --- 2. Flatten Data & Identify Mission Goals ---
    all_flat_sessions = []
    
    # Helper to process a list of sessions for one drone
    def process_drone_sessions(drone_id, sessions):
        if not sessions: return
        
        # 1. Determine the "Ultimate Goal" from the very last session
        # We assume the last planned path goes to the actual mission end.
        ultimate_goal = None
        last_session = sessions[-1]
        
        # Try to find the goal point from final_path or original_path
        if last_session.get("final_path") and len(last_session["final_path"]) > 0:
            ultimate_goal = np.array(last_session["final_path"][-1])
        elif last_session.get("original_path") and len(last_session["original_path"]) > 0:
            ultimate_goal = np.array(last_session["original_path"][-1])
            
        # 2. Iterate through all sessions and check if they end at this Ultimate Goal
        for s in sessions:
            s['drone_id'] = drone_id
            is_mission_goal = False
            
            current_goal = None
            if s.get("final_path") and len(s["final_path"]) > 0:
                current_goal = np.array(s["final_path"][-1])
            elif s.get("original_path") and len(s["original_path"]) > 0:
                current_goal = np.array(s["original_path"][-1])
            
            # Compare with tolerance (e.g., 10cm)
            if current_goal is not None and ultimate_goal is not None:
                dist = np.linalg.norm(current_goal - ultimate_goal)
                if dist < 10.0: 
                    is_mission_goal = True
            
            s['is_mission_goal'] = is_mission_goal
            all_flat_sessions.append(s)

    # Handle data structure types
    if isinstance(raw_data, list):
        process_drone_sessions("Single Drone", raw_data)
    elif isinstance(raw_data, dict):
        for d_id, sess in raw_data.items():
            process_drone_sessions(d_id, sess)
    
    if not all_flat_sessions:
        print("No sessions found.")
        return

    # --- 3. Calculate Camera Constraints (Pre-computation) ---
    max_session_span = 0
    for s in all_flat_sessions:
        points = []
        if s.get("original_path"): points.extend(s["original_path"])
        if s.get("final_path"): points.extend(s["final_path"])
        
        if not points: continue
        pts = np.array(points)
        
        x_span = pts[:, 0].max() - pts[:, 0].min()
        y_span = pts[:, 1].max() - pts[:, 1].min()
        max_session_span = max(max_session_span, max(x_span, y_span))

    if max_session_span < 100: max_session_span = 500 

    # --- FORCE STATIC Z LIMITS ---
    global_z_min = 0
    global_z_max = 1000

    # --- Setup Plot ---
    fig = plt.figure(figsize=(15, 12))
    ax = fig.add_subplot(111, projection='3d')
    plt.subplots_adjust(bottom=0.2)
    
    ax.set_xlabel('X [cm]')
    ax.set_ylabel('Y [cm]')
    ax.set_zlabel('Z [cm]')
    ax.view_init(elev=30, azim=135)

    # --- Dynamic Plotting ---
    dynamic_plots = []

    def update(val):
        # Clear previous
        for p in dynamic_plots:
            try: p.remove()
            except: pass
        dynamic_plots.clear()

        idx = int(session_slider.val)
        session = all_flat_sessions[idx]
        
        drone_id = session.get('drone_id', 'Unknown')
        is_mission_goal = session.get('is_mission_goal', False) # Retrieved from pre-calc
        
        original_path = np.array(session["original_path"])
        final_path = np.array(session["final_path"])
        obstacles = session["obstacles"]
        safety_radius = session.get("safety_radius", 50) 

        # --- CAMERA LOGIC ---
        session_points = []
        if original_path.size > 0: session_points.extend(original_path)
        if final_path.size > 0: session_points.extend(final_path)
        
        if session_points:
            pts = np.array(session_points)
            center_x = (pts[:, 0].max() + pts[:, 0].min()) / 2
            center_y = (pts[:, 1].max() + pts[:, 1].min()) / 2
        else:
            center_x, center_y = 0, 0

        half_span = max_session_span / 2 * 1.2
        ax.set_xlim(center_x - half_span, center_x + half_span)
        ax.set_ylim(center_y - half_span, center_y + half_span)
        ax.set_zlim(global_z_min, global_z_max)
        
        z_range = global_z_max - global_z_min
        xy_range = half_span * 2
        if xy_range > 0:
            ax.set_box_aspect((1, 1, z_range / xy_range))
        else:
            ax.set_box_aspect((1, 1, 1))

        # --- DRAWING ---
        # 1. Obstacles
        if obstacles:
            for (center, radius, height) in obstacles:
                center = np.array(center)
                z = np.linspace(center[2] - height/2, center[2] + height/2, 2)
                theta = np.linspace(0, 2*np.pi, 20)
                theta_grid, z_grid = np.meshgrid(theta, z)
                x_grid = center[0] + radius * np.cos(theta_grid)
                y_grid = center[1] + radius * np.sin(theta_grid)
                
                surf = ax.plot_surface(x_grid, y_grid, z_grid, color='gray', alpha=0.2)
                dynamic_plots.append(surf)

        # 2. Original Path
        if original_path.size > 0:
            p1, = ax.plot(original_path[:,0], original_path[:,1], original_path[:,2], 
                          'k--', alpha=0.4, linewidth=1, label='Original D*')
            dynamic_plots.append(p1)
            
            p1_pts = ax.scatter(original_path[:,0], original_path[:,1], original_path[:,2], 
                                c='gray', marker='.', s=20, alpha=0.5)
            dynamic_plots.append(p1_pts)
            
            start = original_path[0]
            c = Circle((start[0], start[1]), safety_radius, color='green', alpha=0.3)
            ax.add_patch(c)
            art3d.pathpatch_2d_to_3d(c, z=start[2], zdir="z")
            dynamic_plots.append(c)

        # 3. Final Path
        if final_path.size > 0:
            p2, = ax.plot(final_path[:,0], final_path[:,1], final_path[:,2], 
                          'b-', linewidth=3, label='Optimized')
            dynamic_plots.append(p2)
            
            goal = final_path[-1]
            
            # --- GOAL MARKER LOGIC ---
            if is_mission_goal:
                # Large Gold Star for Final Destination
                p3 = ax.scatter(goal[0], goal[1], goal[2], c='gold', marker='*', s=350, edgecolors='black', label='Mission Target')
            else:
                # Smaller Blue Triangle for Intermediate Targets
                p3 = ax.scatter(goal[0], goal[1], goal[2], c='blue', marker='^', s=100, label='Waypoint')
            
            dynamic_plots.append(p3)

        ax.set_title(f"{filename.split('/')[-2]}\n{drone_id} | Seed {''.join(filename.split('/')[-1].split('.')[:-1])} | Session {idx+1}/{len(all_flat_sessions)}")
        fig.canvas.draw_idle()

    # --- Slider ---
    ax_slider = plt.axes([0.2, 0.05, 0.6, 0.03])
    session_slider = Slider(ax_slider, 'Event', 0, len(all_flat_sessions)-1, valinit=0, valstep=1)
    session_slider.on_changed(update)

    

    update(0)
    plt.show()

def visualize_mismatch_from_file(filename):
    """
    Visualizes the mismatch between Current Drone State and Target LQR State.
    - Main View: 3D Panning Camera with Fixed Scale (1500cm).
    - Left Sidebar: Telemetry Text + Error Graph over Time.
    """
    # --- 1. Load Data ---
    try:
        with open(filename, 'r') as f:
            raw_data = json.load(f)
    except Exception as e:
        print(f"Error loading file: {e}")
        return

    # --- 2. Structure Data ---
    drones_data = {}
    if isinstance(raw_data, list):
        drones_data["Single Drone"] = raw_data
    elif isinstance(raw_data, dict):
        drones_data = raw_data
    
    if not drones_data:
        print("No data found.")
        return

    max_frames = max(len(history) for history in drones_data.values())
    drone_ids = list(drones_data.keys())
    
    # Global Start Time
    start_times = []
    for history in drones_data.values():
        if len(history) > 0 and "time" in history[0]:
            start_times.append(history[0]["time"])
    global_start_time = min(start_times) if start_times else 0.0

    # Colors
    colormap = cm.get_cmap('tab10', len(drone_ids))
    drone_colors = {did: colormap(i) for i, did in enumerate(drone_ids)}

    # --- 3. Pre-calculate Graph Data ---
    # We calculate the full error history upfront for the 2D plot
    graph_data = {} # {drone_id: (times, errors)}
    
    for drone_id, history in drones_data.items():
        times = []
        errors = []
        for frame in history:
            if "current_state" not in frame or "target_state" not in frame: continue
            
            # Extract positions (Meters)
            c_pos = np.array(frame["current_state"][0:3])
            t_pos = np.array(frame["target_state"][0:3])
            
            # Calculate Signed Error (cm)
            abs_error = np.linalg.norm(c_pos - t_pos) * 100.0
            signed_error = abs_error
            if c_pos[0] > t_pos[0]: # X-axis overshoot check
                signed_error = -abs_error
                
            errors.append(signed_error)
            
            t = frame.get("time", 0)
            times.append(t - global_start_time)
            
        graph_data[drone_id] = (times, errors)

    # --- 4. Helper: State Extraction ---
    def extract_state(state_vector):
        pos = np.array(state_vector[0:3]) * 100.0
        quat_w, quat_x, quat_y, quat_z = state_vector[3:7]
        rot = Rotation.from_quat([quat_x, quat_y, quat_z, quat_w])
        heading_vec = rot.apply([1, 0, 0]) * 30.0 
        vel = np.array(state_vector[7:10]) * 100.0
        return pos, heading_vec, vel

    # --- 5. Constants ---
    WINDOW_SIZE = 1500.0 
    GLOBAL_Z_MIN = 0
    GLOBAL_Z_MAX = 1000

    # --- 6. Setup Plot ---
    fig = plt.figure(figsize=(16, 10))
    
    # 3D Axes (Main View)
    ax = fig.add_subplot(111, projection='3d')
    plt.subplots_adjust(bottom=0.15, left=0.25) # Reserve left side
    
    ax.set_xlabel('X [cm]')
    ax.set_ylabel('Y [cm]')
    ax.set_zlabel('Z [cm]')
    ax.view_init(elev=30, azim=135)

    # --- 7. Setup 2D Error Graph (Left Sidebar) ---
    # Position: [left, bottom, width, height]
    # Placing it below the text area
    ax_graph = fig.add_axes([0.02, 0.15, 0.20, 0.25])
    ax_graph.set_title("X-Signed Pos Error (cm)", fontsize=9)
    ax_graph.set_xlabel("Time (s)", fontsize=8)
    ax_graph.grid(True, linestyle='--', alpha=0.5)
    ax_graph.axhline(0, color='black', linewidth=1, alpha=0.3)

    # Plot static curves
    for d_id, (ts, errs) in graph_data.items():
        ax_graph.plot(ts, errs, color=drone_colors[d_id], linewidth=1.5, alpha=0.8)

    # Vertical Indicator Line
    time_line = ax_graph.axvline(0, color='red', linestyle='--', linewidth=1)

    # --- Text Info Overlay ---
    info_text = fig.text(0.02, 0.95, "", fontsize=9, family='monospace', verticalalignment='top')

    # --- Dynamic Plotting ---
    dynamic_plots = []

    def update(val):
        for p in dynamic_plots:
            try: p.remove()
            except: pass
        dynamic_plots.clear()

        frame_idx = int(time_slider.val)
        active_centers = []
        
        # Calculate Time
        current_sim_time = 0.0
        for h in drones_data.values():
            if frame_idx < len(h) and "time" in h[frame_idx]:
                current_sim_time = h[frame_idx]["time"]
                break
        elapsed = current_sim_time - global_start_time if current_sim_time > 0 else 0.0
        
        # UPDATE GRAPH INDICATOR
        time_line.set_xdata([elapsed])

        text_lines = [
            f"File: {filename.split('/')[-2]}",
            f"Frame: {frame_idx + 1}/{max_frames}",
            f"Time:  {elapsed:.2f} s"
        ]

        # Iterate all drones
        for drone_id, history in drones_data.items():
            if frame_idx >= len(history):
                continue 
            
            frame_data = history[frame_idx]
            color = drone_colors[drone_id]

            curr_vec = frame_data["current_state"]
            targ_vec = frame_data["target_state"]
            obstacles = frame_data.get("obstacles", [])

            c_pos, c_head, c_vel = extract_state(curr_vec)
            t_pos, t_head, t_vel = extract_state(targ_vec)
            
            active_centers.append(c_pos)

            pos_err = np.linalg.norm(t_pos - c_pos)
            vel_err = np.linalg.norm(t_vel - c_vel)
            
            text_lines.append(f"\n--- {drone_id} ---")
            text_lines.append(f"Pos Err: {pos_err:.2f} cm")
            text_lines.append(f"Vel Err: {vel_err:.2f} cm/s")
            # Compact vector strings
            text_lines.append(f"P: [{c_pos[0]:.0f},{c_pos[1]:.0f},{c_pos[2]:.0f}]->[{t_pos[0]:.0f},{t_pos[1]:.0f},{t_pos[2]:.0f}]")
            text_lines.append(f"V: [{c_vel[0]:.1f},{c_vel[1]:.1f},{c_vel[2]:.1f}]->[{t_vel[0]:.1f},{t_vel[1]:.1f},{t_vel[2]:.1f}]")

            # --- DRAWING ---
            if obstacles:
                for (center, radius, height) in obstacles:
                    c_obs = np.array(center)
                    z = np.linspace(c_obs[2] - height/2, c_obs[2] + height/2, 2)
                    theta = np.linspace(0, 2*np.pi, 12) 
                    theta_grid, z_grid = np.meshgrid(theta, z)
                    x_grid = c_obs[0] + radius * np.cos(theta_grid)
                    y_grid = c_obs[1] + radius * np.sin(theta_grid)
                    surf = ax.plot_surface(x_grid, y_grid, z_grid, color='gray', alpha=0.1)
                    dynamic_plots.append(surf)

            p_t = ax.scatter(t_pos[0], t_pos[1], t_pos[2], c='gold', marker='x', s=50, alpha=0.6)
            dynamic_plots.append(p_t)

            p_c = ax.scatter(c_pos[0], c_pos[1], c_pos[2], color=color, marker='o', s=80)
            dynamic_plots.append(p_c)
            
            q_c = ax.quiver(c_pos[0], c_pos[1], c_pos[2], c_head[0], c_head[1], c_head[2], color=color, length=1.0, normalize=False)
            dynamic_plots.append(q_c)

            line, = ax.plot([c_pos[0], t_pos[0]], [c_pos[1], t_pos[1]], [c_pos[2], t_pos[2]], 'r--', alpha=0.5)
            dynamic_plots.append(line)

            t_txt = ax.text(c_pos[0], c_pos[1], c_pos[2] + 20, drone_id, color=color, fontsize=9, fontweight='bold')
            dynamic_plots.append(t_txt)

        info_text.set_text("\n".join(text_lines))

        # --- CAMERA LOGIC ---
        if active_centers:
            pts = np.array(active_centers)
            center = np.mean(pts, axis=0)
            
            half_span = WINDOW_SIZE / 2.0
            ax.set_xlim(center[0] - half_span, center[0] + half_span)
            ax.set_ylim(center[1] - half_span, center[1] + half_span)
            ax.set_zlim(GLOBAL_Z_MIN, GLOBAL_Z_MAX)
            
            z_range = GLOBAL_Z_MAX - GLOBAL_Z_MIN
            xy_range = WINDOW_SIZE
            ax.set_box_aspect((1, 1, z_range / xy_range))

        seed_str = os.path.splitext(os.path.basename(filename))[0]
        ax.set_title(f"Mismatch Analysis | Seed {seed_str} | Frame {frame_idx + 1}/{max_frames}")
        fig.canvas.draw_idle()

    # --- Slider ---
    ax_slider = plt.axes([0.25, 0.02, 0.6, 0.03])
    time_slider = Slider(ax_slider, 'Time', 0, max_frames - 1, valinit=0, valstep=1)
    time_slider.on_changed(update)

    

    update(0)
    plt.show()


def visualize_error_graph(filename):
    """
    Parses a mismatch JSON file and plots the Position Error over Time.
    
    UPDATED: Plots 'Signed' error based on X-axis position.
    - Positive: Current X < Target X (Lagging).
    - Negative: Current X > Target X (Overshooting).
    """
    # --- 1. Load Data ---
    try:
        with open(filename, 'r') as f:
            raw_data = json.load(f)
    except Exception as e:
        print(f"Error loading file: {e}")
        return

    # --- 2. Structure Data ---
    drones_data = {}
    if isinstance(raw_data, list):
        drones_data["Single Drone"] = raw_data
    elif isinstance(raw_data, dict):
        drones_data = raw_data
    
    if not drones_data:
        print("No data found.")
        return

    # --- 3. Process Data for Plotting ---
    plt.figure(figsize=(12, 6))
    
    # Find global start time to normalize X-axis
    global_start_time = float('inf')
    for history in drones_data.values():
        if history and "time" in history[0]:
            global_start_time = min(global_start_time, history[0]["time"])
    
    if global_start_time == float('inf'):
        global_start_time = 0

    # Iterate through drones
    for drone_id, history in drones_data.items():
        times = []
        errors = []
        
        for frame in history:
            # Check if keys exist
            if "current_state" not in frame or "target_state" not in frame:
                continue

            # Extract Positions (Indices 0, 1, 2) [Meters]
            c_pos = np.array(frame["current_state"][0:3])
            t_pos = np.array(frame["target_state"][0:3])
            
            # 1. Calculate Magnitude of Error (CM)
            abs_error = np.linalg.norm(c_pos - t_pos) * 100.0
            
            # 2. Determine Sign based on X-axis position
            # If Current X is greater than Target X -> Negative (Overshoot/Ahead)
            # If Current X is less than Target X -> Positive (Lagging)
            signed_error = abs_error
            if c_pos[0] > t_pos[0]:
                signed_error = -abs_error
            
            errors.append(signed_error)
            
            # Handle Time
            t = frame.get("time", 0)
            times.append(t - global_start_time)

        # Plot curve for this drone
        if times and errors:
            plt.plot(times, errors, label=drone_id, linewidth=2)

    # --- 4. Formatting ---
    plt.title(f"Signed Position Mismatch (X-based) vs Time\n{os.path.basename(filename)}")
    plt.xlabel("Time (seconds)")
    plt.ylabel("Position Error (cm)\n(+ Lagging X / - Overshooting X)")
    
    # Add a zero line for reference
    plt.axhline(0, color='black', linewidth=1, linestyle='-')
    
    plt.grid(True, which='both', linestyle='--', alpha=0.7)
    plt.legend()
    plt.tight_layout()
    
    plt.show()

def visualize_full_trajectory_from_file(filename):
    """
    Merges all planning sessions to reconstruct the flown trajectory 
    and displays it on a single static map with all encountered obstacles.
    Uses simplified wireframe graphics for better performance.
    FILTERS OUT DYNAMIC HAZARDS (OTHER DRONES).
    """
    # --- 1. Load Data ---
    try:
        with open(filename, 'r') as f:
            raw_data = json.load(f)
    except Exception as e:
        print(f"Error loading file: {e}")
        return

    # --- 2. Flatten & Group Data ---
    drones_data = {}
    if isinstance(raw_data, list):
        drones_data["Single Drone"] = raw_data
    elif isinstance(raw_data, dict):
        drones_data = raw_data

    if not drones_data:
        print("No data found.")
        return

    # --- 3. Process Trajectories & Obstacles ---
    drone_paths = {}
    all_obstacles = set() # Store as tuples for deduplication

    for drone_id, sessions in drones_data.items():
        if not sessions: continue
        
        # Reconstruct flown path from the start position of each planning session
        path_points = []
        for s in sessions:
            if s.get("original_path") and len(s["original_path"]) > 0:
                # The start of the path is the drone's position at that time
                path_points.append(s["original_path"][0])
            
            # Collect obstacles
            if s.get("obstacles"):
                for obs in s["obstacles"]:
                    c = tuple(np.round(obs[0], 2))
                    r = round(obs[1], 2)
                    h = round(obs[2], 2)
                    
                    # --- FILTER: Skip small obstacles (dynamic hazards / other drones) ---
                    # Static environmental obstacles are large (e.g. radius ~180cm, height ~600cm)
                    # Drones are small (radius=50cm, height=100cm)
                    if h < 150: 
                        continue
                    
                    all_obstacles.add((c, r, h))
        
        # Add the final goal of the last session to complete the line
        last_session = sessions[-1]
        if last_session.get("final_path") and len(last_session["final_path"]) > 0:
            path_points.append(last_session["final_path"][-1])
            
        drone_paths[drone_id] = np.array(path_points)

    # --- 4. Setup Plot ---
    fig = plt.figure(figsize=(15, 12))
    ax = fig.add_subplot(111, projection='3d')
    plt.subplots_adjust(bottom=0.1)

    ax.set_xlabel('X [cm]')
    ax.set_ylabel('Y [cm]')
    ax.set_zlabel('Z [cm]')
    ax.view_init(elev=90, azim=180)

    # --- 5. Draw Obstacles (Simplified Wireframe) ---
    # Construct large arrays separated by NaNs to draw all obstacles in 2 draw calls.
    circle_x, circle_y, circle_z = [], [], []
    strut_x, strut_y, strut_z = [], [], []
    
    theta = np.linspace(0, 2*np.pi, 12) 
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)
    
    for (center_tuple, radius, height) in all_obstacles:
        cx, cy, cz = center_tuple
        z_bottom = cz - height/2
        z_top = cz + height/2
        
        # Pre-calc circle coords (relative)
        rel_x = radius * cos_t
        rel_y = radius * sin_t
        
        x_circ = cx + rel_x
        y_circ = cy + rel_y
        
        # Bottom Circle Loop
        circle_x.extend(x_circ); circle_x.append(np.nan)
        circle_y.extend(y_circ); circle_y.append(np.nan)
        circle_z.extend([z_bottom]*len(x_circ)); circle_z.append(np.nan)

        # Top Circle Loop
        circle_x.extend(x_circ); circle_x.append(np.nan)
        circle_y.extend(y_circ); circle_y.append(np.nan)
        circle_z.extend([z_top]*len(x_circ)); circle_z.append(np.nan)
        
        # Struts (Every 3rd point for speed)
        for i in range(0, len(theta), 3): 
            strut_x.extend([x_circ[i], x_circ[i], np.nan])
            strut_y.extend([y_circ[i], y_circ[i], np.nan])
            strut_z.extend([z_bottom, z_top, np.nan])

    # Single call to plot all circles
    if circle_x:
        ax.plot(circle_x, circle_y, circle_z, color='gray', alpha=0.4, linewidth=0.8)
        
    # Single call to plot all struts
    if strut_x:
        ax.plot(strut_x, strut_y, strut_z, color='gray', alpha=0.2, linewidth=0.5)

    # --- 6. Draw Paths ---
    colors = cm.get_cmap('tab10', len(drone_paths))
    all_points_for_bounds = []
    
    for i, (drone_id, path) in enumerate(drone_paths.items()):
        if len(path) == 0: continue
        
        c = colors(i)
        
        # Plot Line (Simple: No markers)
        ax.plot(path[:,0], path[:,1], path[:,2], color=c, linewidth=1.5, label=drone_id)
        
        # Start Marker
        ax.scatter(path[0][0], path[0][1], path[0][2], color=c, marker='o', s=80)
        
        # End Marker
        ax.scatter(path[-1][0], path[-1][1], path[-1][2], color=c, marker='*', s=150, edgecolors='black')
        
        all_points_for_bounds.extend(path)

    # --- 7. Auto-Scale Aspect Ratio ---
    # Include obstacles in bounds calculation
    for (c, r, h) in all_obstacles:
        c = np.array(c)
        all_points_for_bounds.append(c + [r, r, h/2])
        all_points_for_bounds.append(c - [r, r, h/2])

    if all_points_for_bounds:
        pts = np.array(all_points_for_bounds)
        min_vals = pts.min(axis=0)
        max_vals = pts.max(axis=0)
        
        centers = (max_vals + min_vals) / 2
        max_span = (max_vals - min_vals).max() / 2
        if max_span == 0: max_span = 100

        ax.set_xlim(centers[0] - max_span, centers[0] + max_span)
        ax.set_ylim(centers[1] - max_span, centers[1] + max_span)
        ax.set_zlim(0, 1000) # Fixed Z
        
        # Aspect Ratio
        z_range = 1000
        xy_range = max_span * 2
        ax.set_box_aspect((1, 1, z_range / xy_range))

    seed_str = filename.split('/')[-1].split('.')[0]
    ax.set_title(f"Full Trajectory Overview | Seed {seed_str}")
    ax.legend(loc='upper right')
    
    plt.show()

def visualize_full_trajectory_with_mines(filename):
    """
    Merges all planning sessions to reconstruct the flown trajectory 
    and displays it on a single static map with all encountered obstacles AND MINES.
    Mines are drawn in RED.
    """
    # --- 1. Load Trajectory Data ---
    try:
        with open(filename, 'r') as f:
            raw_data = json.load(f)
    except Exception as e:
        print(f"Error loading trajectory file: {e}")
        return

    # --- 2. Load Mines Data (Auto-Discovery) ---
    mines_list = []
    
    # Attempt to construct mines file path by swapping 'runs' with 'mines_positions'
    # Assuming structure: .../runs/timestamp_folder/seed.json
    # Mines path: .../mines_positions/timestamp_folder/seed.json
    mines_filename = filename.replace("runs", "mines_positions")
    
    if os.path.exists(mines_filename):
        try:
            with open(mines_filename, 'r') as f:
                mines_raw = json.load(f)
                # Parse format: [[ [x,y,z], r, h ], ...]
                for m in mines_raw:
                    pos = m[0]
                    r = m[1]
                    h = m[2]
                    mines_list.append((tuple(pos), r, h))
            print(f"Loaded {len(mines_list)} mines from {mines_filename}")
        except Exception as e:
            print(f"Error loading mines file: {e}")
    else:
        print(f"No mines file found at: {mines_filename}")

    # --- 3. Flatten & Group Trajectory Data ---
    drones_data = {}
    if isinstance(raw_data, list):
        drones_data["Single Drone"] = raw_data
    elif isinstance(raw_data, dict):
        drones_data = raw_data

    if not drones_data:
        print("No data found.")
        return

    # --- 4. Process Trajectories & Environmental Obstacles ---
    drone_paths = {}
    env_obstacles = set() # Store as tuples for deduplication

    for drone_id, sessions in drones_data.items():
        if not sessions: continue
        
        path_points = []
        for s in sessions:
            if s.get("original_path") and len(s["original_path"]) > 0:
                path_points.append(s["original_path"][0])
            
            if s.get("obstacles"):
                for obs in s["obstacles"]:
                    c = tuple(np.round(obs[0], 2))
                    r = round(obs[1], 2)
                    h = round(obs[2], 2)
                    
                    # Filter out dynamic hazards (small drones)
                    if h < 150: 
                        continue
                    
                    env_obstacles.add((c, r, h))
        
        last_session = sessions[-1]
        if last_session.get("final_path") and len(last_session["final_path"]) > 0:
            path_points.append(last_session["final_path"][-1])
            
        drone_paths[drone_id] = np.array(path_points)

    # --- 5. Setup Plot ---
    fig = plt.figure(figsize=(15, 12))
    ax = fig.add_subplot(111, projection='3d')
    plt.subplots_adjust(bottom=0.1)

    ax.set_xlabel('X [cm]')
    ax.set_ylabel('Y [cm]')
    ax.set_zlabel('Z [cm]')
    ax.view_init(elev=30, azim=135)
    # ax.view_init(elev=90, azim=180)

    # --- 6. Draw Helper Function (Wireframe) ---
    def draw_cylinders(obj_list, color, alpha, linewidth):
        if not obj_list: return
        
        c_x, c_y, c_z = [], [], []
        s_x, s_y, s_z = [], [], []
        
        theta = np.linspace(0, 2*np.pi, 12) 
        cos_t = np.cos(theta)
        sin_t = np.sin(theta)
        
        for (center_tuple, radius, height) in obj_list:
            cx, cy, cz = center_tuple
            z_bottom = cz - height/2
            z_top = cz + height/2
            
            rel_x = radius * cos_t
            rel_y = radius * sin_t
            x_circ = cx + rel_x
            y_circ = cy + rel_y
            
            # Circles (Bottom & Top)
            c_x.extend(x_circ); c_x.append(np.nan)
            c_y.extend(y_circ); c_y.append(np.nan)
            c_z.extend([z_bottom]*len(x_circ)); c_z.append(np.nan)

            c_x.extend(x_circ); c_x.append(np.nan)
            c_y.extend(y_circ); c_y.append(np.nan)
            c_z.extend([z_top]*len(x_circ)); c_z.append(np.nan)
            
            # Struts
            for i in range(0, len(theta), 3): 
                s_x.extend([x_circ[i], x_circ[i], np.nan])
                s_y.extend([y_circ[i], y_circ[i], np.nan])
                s_z.extend([z_bottom, z_top, np.nan])

        if c_x: ax.plot(c_x, c_y, c_z, color=color, alpha=alpha, linewidth=linewidth)
        if s_x: ax.plot(s_x, s_y, s_z, color=color, alpha=alpha*0.5, linewidth=linewidth*0.6)

    # Draw Trees (Gray)
    draw_cylinders(env_obstacles, 'gray', 0.4, 0.8)
    
    # Draw Mines (Red)
    draw_cylinders(mines_list, 'red', 0.8, 1.0)

    # --- 7. Draw Paths ---
    colors = cm.get_cmap('tab10', len(drone_paths))
    all_points_for_bounds = []
    
    for i, (drone_id, path) in enumerate(drone_paths.items()):
        if len(path) == 0: continue
        c = colors(i)
        ax.plot(path[:,0], path[:,1], path[:,2], color=c, linewidth=1.5, label=drone_id)
        ax.scatter(path[0][0], path[0][1], path[0][2], color=c, marker='o', s=80)
        ax.scatter(path[-1][0], path[-1][1], path[-1][2], color=c, marker='*', s=150, edgecolors='black')
        all_points_for_bounds.extend(path)

    # --- 8. Auto-Scale ---
    # Include obstacles and mines in bounds
    for (c, r, h) in env_obstacles:
        c = np.array(c)
        all_points_for_bounds.append(c + [r, r, h/2])
        all_points_for_bounds.append(c - [r, r, h/2])
    
    for (c, r, h) in mines_list:
        c = np.array(c)
        all_points_for_bounds.append(c + [r, r, h/2])
        all_points_for_bounds.append(c - [r, r, h/2])

    if all_points_for_bounds:
        pts = np.array(all_points_for_bounds)
        min_vals = pts.min(axis=0)
        max_vals = pts.max(axis=0)
        
        centers = (max_vals + min_vals) / 2
        max_span = (max_vals - min_vals).max() / 2
        if max_span == 0: max_span = 100

        ax.set_xlim(centers[0] - max_span, centers[0] + max_span)
        ax.set_ylim(centers[1] - max_span, centers[1] + max_span)
        ax.set_zlim(0, 1000) 
        
        ax.set_box_aspect((1, 1, 1000 / (max_span * 2)))

    seed_str = filename.split('/')[-1].split('.')[0]
    mine_count_str = f" | Mines: {len(mines_list)}" if mines_list else ""
    ax.set_title(f"Full Trajectory | Seed {seed_str}{mine_count_str}")
    ax.legend(loc='upper right')
    
    plt.show()


def visualize_velocity_graph(filename, imu_vel_enabled=False):
    """
    Parses a velocity mismatch JSON file and plots Real vs Image velocity.
    """
    # --- 1. Load Data ---
    try:
        with open(filename, 'r') as f:
            raw_data = json.load(f)
    except Exception as e:
        print(f"Error loading file: {e}")
        return

    # --- 2. Structure Data ---
    drones_data = {}
    if isinstance(raw_data, list):
        drones_data["Single Drone"] = raw_data
    elif isinstance(raw_data, dict):
        drones_data = raw_data
    
    if not drones_data:
        print("No data found.")
        return

    # --- 3. Process Data for Plotting ---
    # Find global start time if available
    global_start_time = float('inf')
    has_time = False
    for history in drones_data.values():
        if history and "time" in history[0]:
            global_start_time = min(global_start_time, history[0]["time"])
            has_time = True
    
    if global_start_time == float('inf'):
        global_start_time = 0

    # Iterate through drones
    for drone_id, history in drones_data.items():
        times = []
        
        # Real Velocity Components
        vx_real, vy_real, vz_real = [], [], []
        # Image/Measured Velocity Components
        vx_img, vy_img, vz_img = [], [], []
        # IMU Velocity Components
        vx_imu, vy_imu, vz_imu = [], [], []
        
        for i, frame in enumerate(history):
            # Check keys
            if "real_velocity" not in frame or "image_velocity" not in frame:
                continue

            # Extract Data (cm/s assumed based on previous context, or m/s)
            # We plot raw values saved in file.
            r_vel = frame["real_velocity"]
            i_vel = frame["image_velocity"]
            if imu_vel_enabled:
                imu_vel = frame["imu_velocity"]
                
            vx_real.append(r_vel[0])
            vy_real.append(r_vel[1])
            vz_real.append(r_vel[2])
            
            vx_img.append(i_vel[0])
            vy_img.append(i_vel[1])
            vz_img.append(i_vel[2])
            
            if imu_vel_enabled:
                vx_imu.append(imu_vel[0])
                vy_imu.append(imu_vel[1])
                vz_imu.append(imu_vel[2])
            
            # Handle Time
            if has_time:
                t = frame.get("time", 0)
                times.append(t - global_start_time)
            else:
                times.append(i) # Fallback to frame index

        if not times: continue

        # --- 4. Plotting ---
        fig, axs = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
        fig.suptitle(f"Velocity Mismatch Analysis: {drone_id}\n{filename.split('/')[-2]}\n{os.path.basename(filename)}", fontsize=14)

        # VX Plot
        axs[0].plot(times, vx_real, label="Real Vx", color='blue', linewidth=2)
        axs[0].plot(times, vx_img, label="Optical Flow Vx", color='orange', linestyle='--', linewidth=2)
        
        if imu_vel_enabled:
            axs[0].plot(times, vx_imu, label="Imu Vx", color='purple', linestyle='--', linewidth=2)
        
        axs[0].set_ylabel("Vx (m/s)")
        axs[0].legend(loc="upper right")
        axs[0].grid(True, linestyle='--', alpha=0.6)

        # VY Plot
        axs[1].plot(times, vy_real, label="Real Vy", color='green', linewidth=2)
        axs[1].plot(times, vy_img, label="Optical Flow Vy", color='red', linestyle='--', linewidth=2)

        if imu_vel_enabled:
            axs[1].plot(times, vy_imu, label="Imu Vy", color='purple', linestyle='--', linewidth=2)
        
        axs[1].set_ylabel("Vy (m/s)")
        axs[1].legend(loc="upper right")
        axs[1].grid(True, linestyle='--', alpha=0.6)

        # VZ Plot
        axs[2].plot(times, vz_real, label="Real Vz", color='purple', linewidth=2)
        axs[2].plot(times, vz_img, label="Estimator Vz", color='cyan', linestyle='--', linewidth=2)
        axs[2].set_ylabel("Vz (m/s)")
        axs[2].set_xlabel("Time (s)" if has_time else "Frame Index")
        axs[2].legend(loc="upper right")
        axs[2].grid(True, linestyle='--', alpha=0.6)

        plt.tight_layout()
        plt.show()

# INFO: PLOT FOR EACH AXIS
def visualize_position_graph(filename):
    """
    Parses a position mismatch JSON file and plots Real vs Image position.
    """
    # --- 1. Load Data ---
    try:
        with open(filename, 'r') as f:
            raw_data = json.load(f)
    except Exception as e:
        print(f"Error loading file: {e}")
        return

    # --- 2. Structure Data ---
    drones_data = {}
    if isinstance(raw_data, list):
        drones_data["Single Drone"] = raw_data
    elif isinstance(raw_data, dict):
        drones_data = raw_data
    
    if not drones_data:
        print("No data found.")
        return

    # --- 3. Process Data for Plotting ---
    global_start_time = float('inf')
    has_time = False
    for history in drones_data.values():
        if history and "time" in history[0]:
            global_start_time = min(global_start_time, history[0]["time"])
            has_time = True
    
    if global_start_time == float('inf'):
        global_start_time = 0

    # Iterate through drones
    for drone_id, history in drones_data.items():
        times = []
        
        # Real Position Components
        px_real, py_real, pz_real = [], [], []
        # Image/Measured Position Components
        px_img, py_img, pz_img = [], [], []
        
        for i, frame in enumerate(history):
            if "real_position" not in frame or "image_position" not in frame:
                continue

            # Extract Data (cm assumed)
            r_pos = frame["real_position"]
            i_pos = frame["image_position"]
            
            px_real.append(r_pos[0])
            py_real.append(r_pos[1])
            pz_real.append(r_pos[2])
            
            px_img.append(i_pos[0])
            py_img.append(i_pos[1])
            pz_img.append(i_pos[2])
            
            # Handle Time
            if has_time:
                t = frame.get("time", 0)
                times.append(t - global_start_time)
            else:
                times.append(i)

        if not times: continue

        # --- 4. Plotting ---
        fig, axs = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
        fig.suptitle(f"Position Mismatch Analysis: {drone_id}\n{os.path.basename(filename)}", fontsize=14)

        # Pos X Plot
        axs[0].plot(times, px_real, label="Real X", color='blue', linewidth=2)
        axs[0].plot(times, px_img, label="Estimated X", color='orange', linestyle='--', linewidth=2)
        axs[0].set_ylabel("X (cm)")
        axs[0].legend(loc="upper right")
        axs[0].grid(True, linestyle='--', alpha=0.6)

        # Pos Y Plot
        axs[1].plot(times, py_real, label="Real Y", color='green', linewidth=2)
        axs[1].plot(times, py_img, label="Estimated Y", color='red', linestyle='--', linewidth=2)
        axs[1].set_ylabel("Y (cm)")
        axs[1].legend(loc="upper right")
        axs[1].grid(True, linestyle='--', alpha=0.6)

        # Pos Z Plot
        axs[2].plot(times, pz_real, label="Real Z", color='purple', linewidth=2)
        axs[2].plot(times, pz_img, label="Estimated Z", color='cyan', linestyle='--', linewidth=2)
        axs[2].set_ylabel("Z (cm)")
        axs[2].set_xlabel("Time (s)" if has_time else "Frame Index")
        axs[2].legend(loc="upper right")
        axs[2].grid(True, linestyle='--', alpha=0.6)

        plt.tight_layout()
        plt.show()

# INFO: 3D VISUALIZATION
def visualize_position_graph_3d(filename):
    """
    Visualizes the position mismatch between Real and Estimated Drone Position in 3D.
    Uses a 'Panning Camera' with FIXED scale (1500cm).
    """
    # --- 1. Load Data ---
    try:
        with open(filename, 'r') as f:
            raw_data = json.load(f)
    except Exception as e:
        print(f"Error loading file: {e}")
        return

    # --- 2. Structure Data ---
    drones_data = {}
    if isinstance(raw_data, list):
        drones_data["Single Drone"] = raw_data
    elif isinstance(raw_data, dict):
        drones_data = raw_data
    
    if not drones_data:
        print("No data found.")
        return

    max_frames = max(len(history) for history in drones_data.values())
    drone_ids = list(drones_data.keys())
    
    # Global Start Time
    start_times = []
    for history in drones_data.values():
        if len(history) > 0 and "time" in history[0]:
            start_times.append(history[0]["time"])
    global_start_time = min(start_times) if start_times else 0.0

    colormap = cm.get_cmap('tab10', len(drone_ids))
    drone_colors = {did: colormap(i) for i, did in enumerate(drone_ids)}

    # --- 3. Constants ---
    WINDOW_SIZE = 1500.0 
    GLOBAL_Z_MIN = 0
    GLOBAL_Z_MAX = 1000

    # --- 4. Setup Plot ---
    fig = plt.figure(figsize=(16, 10))
    ax = fig.add_subplot(111, projection='3d')
    plt.subplots_adjust(bottom=0.15, left=0.25)
    
    ax.set_xlabel('X [cm]')
    ax.set_ylabel('Y [cm]')
    ax.set_zlabel('Z [cm]')
    ax.view_init(elev=30, azim=135)

    info_text = fig.text(0.02, 0.90, "", fontsize=9, family='monospace', verticalalignment='top')
    dynamic_plots = []

    def update(val):
        for p in dynamic_plots:
            try: p.remove()
            except: pass
        dynamic_plots.clear()

        frame_idx = int(time_slider.val)
        active_centers = []
        
        current_sim_time = 0.0
        for h in drones_data.values():
            if frame_idx < len(h) and "time" in h[frame_idx]:
                current_sim_time = h[frame_idx]["time"]
                break
        elapsed = current_sim_time - global_start_time if current_sim_time > 0 else 0.0
        
        text_lines = [
            f"Frame: {frame_idx + 1}/{max_frames}",
            f"Time:  {elapsed:.2f} s"
        ]

        for drone_id, history in drones_data.items():
            if frame_idx >= len(history): continue
            
            frame_data = history[frame_idx]
            color = drone_colors[drone_id]

            if "real_position" not in frame_data or "image_position" not in frame_data: continue

            # Extract Positions (Assume meters if small, convert to cm)
            r_pos = np.array(frame_data["real_position"])
            i_pos = np.array(frame_data["image_position"])
            
            if np.max(np.abs(r_pos)) < 100: r_pos *= 100.0
            if np.max(np.abs(i_pos)) < 100: i_pos *= 100.0

            active_centers.append(r_pos)

            pos_err = np.linalg.norm(r_pos - i_pos)
            
            text_lines.append(f"\n--- {drone_id} ---")
            text_lines.append(f"Pos Err: {pos_err:.2f} cm")
            text_lines.append(f"Real: [{r_pos[0]:.0f}, {r_pos[1]:.0f}, {r_pos[2]:.0f}]")
            text_lines.append(f"Est:  [{i_pos[0]:.0f}, {i_pos[1]:.0f}, {i_pos[2]:.0f}]")

            # Draw Real Position
            p_r = ax.scatter(r_pos[0], r_pos[1], r_pos[2], color=color, marker='o', s=80, label=f"{drone_id} Real")
            dynamic_plots.append(p_r)

            # Draw Estimated Position (Ghost)
            p_e = ax.scatter(i_pos[0], i_pos[1], i_pos[2], color=color, marker='x', s=60, alpha=0.7, label=f"{drone_id} Est")
            dynamic_plots.append(p_e)

            # Draw Error Line
            line, = ax.plot([r_pos[0], i_pos[0]], [r_pos[1], i_pos[1]], [r_pos[2], i_pos[2]], 'r--', alpha=0.5)
            dynamic_plots.append(line)
            
            # Label
            t_txt = ax.text(r_pos[0], r_pos[1], r_pos[2] + 20, drone_id, color=color, fontsize=9, fontweight='bold')
            dynamic_plots.append(t_txt)

        info_text.set_text("\n".join(text_lines))

        # Camera Logic
        if active_centers:
            pts = np.array(active_centers)
            center = np.mean(pts, axis=0)
            half_span = WINDOW_SIZE / 2.0
            ax.set_xlim(center[0] - half_span, center[0] + half_span)
            ax.set_ylim(center[1] - half_span, center[1] + half_span)
            ax.set_zlim(GLOBAL_Z_MIN, GLOBAL_Z_MAX)
            z_range = GLOBAL_Z_MAX - GLOBAL_Z_MIN
            ax.set_box_aspect((1, 1, z_range / WINDOW_SIZE))
        else:
             ax.set_xlim(-500, 500)
             ax.set_ylim(-500, 500)
             ax.set_zlim(GLOBAL_Z_MIN, GLOBAL_Z_MAX)

        seed_str = os.path.splitext(os.path.basename(filename))[0]
        ax.set_title(f"Position Mismatch 3D | Seed {seed_str} | Frame {frame_idx + 1}/{max_frames}")
        # ax.legend(loc='upper right') # Can get cluttered with many drones
        fig.canvas.draw_idle()

    ax_slider = plt.axes([0.25, 0.02, 0.6, 0.03])
    time_slider = Slider(ax_slider, 'Time', 0, max_frames - 1, valinit=0, valstep=1)
    time_slider.on_changed(update)

    update(0)
    plt.show()


def plot_formation_3d(waypoints_dict):
    """
    Plots the 3D trajectories of the leader and wingmen.
    
    Args:
        waypoints_dict (dict): The dictionary returned by generate_circle_formation_waypoints
                               containing 'leader', 'left', and 'right' lists of numpy arrays.
    """
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # Colors for different drones
    colors = {'leader': 'blue', 'left': 'green', 'right': 'red'}
    labels = {'leader': 'Leader', 'left': 'Left Wingman', 'right': 'Right Wingman'}
    
    all_x = []
    all_y = []
    all_z = []

    for role, points in waypoints_dict.items():
        if not points: continue
        
        # Convert list of arrays to a single (N, 3) numpy array for easy plotting
        path = np.array(points)
        
        xs = path[:, 0]
        ys = path[:, 1]
        zs = path[:, 2]
        
        # Collect for axis scaling
        all_x.extend(xs)
        all_y.extend(ys)
        all_z.extend(zs)
        
        # Plot the trajectory line
        ax.plot(xs, ys, zs, label=labels.get(role, role), color=colors.get(role, 'black'))
        
        # Plot start and end points
        ax.scatter(xs[0], ys[0], zs[0], c=colors.get(role, 'black'), marker='o') # Start
        ax.scatter(xs[-1], ys[-1], zs[-1], c=colors.get(role, 'black'), marker='^') # End

    # Set labels and title
    ax.set_xlabel('X [m]')
    ax.set_ylabel('Y [m]')
    ax.set_zlabel('Z [m]')
    ax.set_title('Drone Formation Flight Path')
    ax.legend()
    
    # Equal aspect ratio hack for 3D plots in Matplotlib
    # (Matplotlib doesn't support 'equal' aspect for 3D natively well)
    max_range = np.array([max(all_x)-min(all_x), max(all_y)-min(all_y), max(all_z)-min(all_z)]).max() / 2.0
    mid_x = (max(all_x)+min(all_x)) * 0.5
    mid_y = (max(all_y)+min(all_y)) * 0.5
    mid_z = (max(all_z)+min(all_z)) * 0.5
    
    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_y - max_range, mid_y + max_range)
    ax.set_zlim(mid_z - max_range, mid_z + max_range)
    
    plt.show()

# --- Example Usage ---
# Assuming you ran the generation code:
# waypoints = generate_circle_formation_waypoints(...)
# plot_formation_3d(waypoints)

def visualize_mismatch_from_file_pid(filename):
    """
    Visualizes the mismatch between Current Drone State and Target LQR State.
    - Main View: 3D Panning Camera with Fixed Scale (1500cm).
    - Left Sidebar: Telemetry Text + Pos Error + PID Plots (Roll, Pitch, Yaw).
    """
    # --- 1. Load Data ---
    try:
        with open(filename, 'r') as f:
            raw_data = json.load(f)
    except Exception as e:
        print(f"Error loading file: {e}")
        return

    # --- 2. Structure Data ---
    drones_data = {}
    if isinstance(raw_data, list):
        drones_data["Single Drone"] = raw_data
    elif isinstance(raw_data, dict):
        drones_data = raw_data
    
    if not drones_data:
        print("No data found.")
        return

    max_frames = max(len(history) for history in drones_data.values())
    drone_ids = list(drones_data.keys())
    
    # Global Start Time
    start_times = []
    for history in drones_data.values():
        if len(history) > 0 and "time" in history[0]:
            start_times.append(history[0]["time"])
    global_start_time = min(start_times) if start_times else 0.0

    # Colors
    colormap = cm.get_cmap('tab10', len(drone_ids))
    drone_colors = {did: colormap(i) for i, did in enumerate(drone_ids)}

    # --- 3. Pre-calculate Graph Data (Pos Error & PID) ---
    graph_data = {} # {drone_id: { 'times':[], 'pos_err':[], 'roll':{'sp':[], 'val':[]}, ... } }
    
    for drone_id, history in drones_data.items():
        times = []
        pos_errors = []
        
        # PID Lists
        roll_sp, roll_val = [], []
        pitch_sp, pitch_val = [], []
        yaw_sp, yaw_val = [], []

        for frame in history:
            t = frame.get("time", 0) - global_start_time
            times.append(t)

            # 3.1 Position Error Calc
            if "current_state" in frame and "target_state" in frame:
                c_pos = np.array(frame["current_state"][0:3])
                t_pos = np.array(frame["target_state"][0:3])
                abs_error = np.linalg.norm(c_pos - t_pos) * 100.0
                signed_error = -abs_error if c_pos[0] > t_pos[0] else abs_error
                pos_errors.append(signed_error)
            else:
                pos_errors.append(0)

            # 3.2 PID Data Extraction
            # Expecting lists: [roll, pitch, yaw]
            if "current_setpoints" in frame and "current_values" in frame:
                sp = frame["current_setpoints"]
                val = frame["current_values"]
                
                roll_sp.append(sp[0])
                roll_val.append(-val[0])
                
                pitch_sp.append(sp[1])
                pitch_val.append(val[1])
                
                yaw_sp.append(sp[2])
                yaw_val.append(val[2])
            else:
                # Fill with nan or 0 to keep array lengths consistent
                for l in [roll_sp, roll_val, pitch_sp, pitch_val, yaw_sp, yaw_val]:
                    l.append(0)
            
        graph_data[drone_id] = {
            'times': times,
            'pos_err': pos_errors,
            'roll': {'sp': roll_sp, 'val': roll_val},
            'pitch': {'sp': pitch_sp, 'val': pitch_val},
            'yaw': {'sp': yaw_sp, 'val': yaw_val}
        }

    # --- 4. Helper: State Extraction ---
    def extract_state(state_vector):
        pos = np.array(state_vector[0:3]) * 100.0
        quat_w, quat_x, quat_y, quat_z = state_vector[3:7]
        rot = Rotation.from_quat([quat_x, quat_y, quat_z, quat_w])
        heading_vec = rot.apply([1, 0, 0]) * 30.0 
        vel = np.array(state_vector[7:10]) * 100.0
        return pos, heading_vec, vel

    # --- 5. Setup Plot ---
    fig = plt.figure(figsize=(18, 10)) # Slightly wider for graphs
    
    # 3D Axes (Right Side)
    ax = fig.add_subplot(111, projection='3d')
    plt.subplots_adjust(bottom=0.1, left=0.28) # Reserve more left side space for 4 plots
    
    ax.set_xlabel('X [cm]')
    ax.set_ylabel('Y [cm]')
    ax.set_zlabel('Z [cm]')
    ax.view_init(elev=30, azim=135)

    # --- 6. Setup Sidebar Graphs ---
    # Layout logic: Left margin 0.02, Width 0.22
    # Vertical stack: Text -> PosErr -> Roll -> Pitch -> Yaw
    
    def create_sidebar_axis(rect, title, ylabel):
        ax_new = fig.add_axes(rect)
        ax_new.set_title(title, fontsize=8, pad=2)
        ax_new.set_ylabel(ylabel, fontsize=7)
        ax_new.grid(True, linestyle='--', alpha=0.5)
        ax_new.tick_params(labelsize=7)
        return ax_new

    # Coordinates: [left, bottom, width, height]
    ax_pos = create_sidebar_axis([0.02, 0.73, 0.22, 0.12], "Pos X-Signed Error", "Err (cm)")
    ax_roll = create_sidebar_axis([0.02, 0.56, 0.22, 0.12], "PID: Roll", "Rad")
    ax_pitch = create_sidebar_axis([0.02, 0.39, 0.22, 0.12], "PID: Pitch", "Rad")
    ax_yaw = create_sidebar_axis([0.02, 0.22, 0.22, 0.12], "PID: Yaw", "Rad")
    
    # Add horizontal zero line to Pos Error
    ax_pos.axhline(0, color='black', linewidth=1, alpha=0.3)

    # List for iterating updates
    axes_list = [
        (ax_pos, 'pos_err', None),
        (ax_roll, 'roll', 'Roll'),
        (ax_pitch, 'pitch', 'Pitch'),
        (ax_yaw, 'yaw', 'Yaw')
    ]
    
    indicator_lines = []

    # Plot Static Data
    for ax_curr, key, label in axes_list:
        for d_id, data in graph_data.items():
            ts = data['times']
            clr = drone_colors[d_id]
            
            if key == 'pos_err':
                # Simple Error Plot
                ax_curr.plot(ts, data[key], color=clr, linewidth=1.5, alpha=0.8, label=d_id)
            else:
                # PID Plot (Setpoint vs Value)
                # Setpoint = Dashed, thinner
                ax_curr.plot(ts, data[key]['sp'], color=clr, linestyle='--', linewidth=1.0, alpha=0.6)
                # Value = Solid, thicker
                ax_curr.plot(ts, data[key]['val'], color=clr, linestyle='-', linewidth=1.5, alpha=0.9)

        # Create vertical indicator line for this axis
        line = ax_curr.axvline(0, color='red', linestyle='--', linewidth=1)
        indicator_lines.append(line)

    # Add legend to top plot only to save space
    ax_pos.legend(fontsize=6, loc='upper right')

    # --- Text Info Overlay (Top Left) ---
    info_text = fig.text(0.02, 0.98, "", fontsize=9, family='monospace', verticalalignment='top')

    # --- Constants ---
    WINDOW_SIZE = 1500.0 
    GLOBAL_Z_MIN = 0
    GLOBAL_Z_MAX = 1000

    # --- Dynamic Plotting ---
    dynamic_plots = []

    def update(val):
        for p in dynamic_plots:
            try: p.remove()
            except: pass
        dynamic_plots.clear()

        frame_idx = int(time_slider.val)
        active_centers = []
        
        # Calculate Time
        current_sim_time = 0.0
        for h in drones_data.values():
            if frame_idx < len(h) and "time" in h[frame_idx]:
                current_sim_time = h[frame_idx]["time"]
                break
        elapsed = current_sim_time - global_start_time if current_sim_time > 0 else 0.0
        
        # UPDATE GRAPH INDICATORS
        for line in indicator_lines:
            line.set_xdata([elapsed])

        text_lines = [
            f"File: {filename.split('/')[-2]}",
            f"Frame: {frame_idx + 1}/{max_frames}",
            f"Time:  {elapsed:.2f} s"
        ]

        # Iterate all drones
        for drone_id, history in drones_data.items():
            if frame_idx >= len(history): continue 
            
            frame_data = history[frame_idx]
            color = drone_colors[drone_id]
            
            # --- Extract Main Telemetry ---
            curr_vec = frame_data["current_state"]
            targ_vec = frame_data["target_state"]
            obstacles = frame_data.get("obstacles", [])

            c_pos, c_head, c_vel = extract_state(curr_vec)
            t_pos, t_head, t_vel = extract_state(targ_vec)
            active_centers.append(c_pos)
            
            # --- Extract PID Info ---
            curr_vals = frame_data.get("current_values", [0,0,0]) # r,p,y
            curr_sps = frame_data.get("current_setpoints", [0,0,0])

            # Text Output
            pos_err = np.linalg.norm(t_pos - c_pos)
            text_lines.append(f"\n--- {drone_id} ---")
            text_lines.append(f"Pos Err: {pos_err:.2f} cm")
            # Show PID raw numbers
            text_lines.append(f"R: {curr_vals[0]:.2f} / {curr_sps[0]:.2f} (sp)")
            text_lines.append(f"P: {curr_vals[1]:.2f} / {curr_sps[1]:.2f} (sp)")
            text_lines.append(f"Y: {curr_vals[2]:.2f} / {curr_sps[2]:.2f} (sp)")

            # --- 3D DRAWING ---
            # Obstacles
            if obstacles:
                for (center, radius, height) in obstacles:
                    c_obs = np.array(center)
                    # Simple wireframe or surface
                    z = np.linspace(c_obs[2] - height/2, c_obs[2] + height/2, 2)
                    theta = np.linspace(0, 2*np.pi, 10) 
                    theta_grid, z_grid = np.meshgrid(theta, z)
                    x_grid = c_obs[0] + radius * np.cos(theta_grid)
                    y_grid = c_obs[1] + radius * np.sin(theta_grid)
                    surf = ax.plot_surface(x_grid, y_grid, z_grid, color='gray', alpha=0.1)
                    dynamic_plots.append(surf)

            # Target
            p_t = ax.scatter(t_pos[0], t_pos[1], t_pos[2], c='gold', marker='x', s=50, alpha=0.6)
            dynamic_plots.append(p_t)

            # Current
            p_c = ax.scatter(c_pos[0], c_pos[1], c_pos[2], color=color, marker='o', s=80)
            dynamic_plots.append(p_c)
            
            # Heading
            q_c = ax.quiver(c_pos[0], c_pos[1], c_pos[2], c_head[0], c_head[1], c_head[2], color=color, length=1.0)
            dynamic_plots.append(q_c)

            # Error Line
            line, = ax.plot([c_pos[0], t_pos[0]], [c_pos[1], t_pos[1]], [c_pos[2], t_pos[2]], 'r--', alpha=0.5)
            dynamic_plots.append(line)

            # Label
            t_txt = ax.text(c_pos[0], c_pos[1], c_pos[2] + 20, drone_id, color=color, fontsize=9, fontweight='bold')
            dynamic_plots.append(t_txt)

        info_text.set_text("\n".join(text_lines))

        # --- CAMERA LOGIC ---
        if active_centers:
            pts = np.array(active_centers)
            center = np.mean(pts, axis=0)
            half_span = WINDOW_SIZE / 2.0
            ax.set_xlim(center[0] - half_span, center[0] + half_span)
            ax.set_ylim(center[1] - half_span, center[1] + half_span)
            ax.set_zlim(GLOBAL_Z_MIN, GLOBAL_Z_MAX)
            ax.set_box_aspect((1, 1, (GLOBAL_Z_MAX - GLOBAL_Z_MIN) / WINDOW_SIZE))

        fig.canvas.draw_idle()

    # --- Slider ---
    ax_slider = plt.axes([0.28, 0.02, 0.6, 0.03])
    time_slider = Slider(ax_slider, 'Time', 0, max_frames - 1, valinit=0, valstep=1)
    time_slider.on_changed(update)

    update(0)
    plt.show()

def visualize_pid_only(filename):
    """
    Generates a standalone plot for PID signals (Roll, Pitch, Yaw, Altitude).
    Translated to UKRAINIAN and saves as SVG.
    """
    # --- 1. Load Data ---
    if not os.path.exists(filename):
        print(f"File not found: {filename}")
        return

    try:
        with open(filename, 'r') as f:
            raw_data = json.load(f)
    except Exception as e:
        print(f"Error loading JSON: {e}")
        return

    # Handle file structure
    drones_data = {}
    if isinstance(raw_data, list):
        drones_data["Drone 1"] = raw_data
    elif isinstance(raw_data, dict):
        drones_data = raw_data

    if not drones_data:
        print("No drone data found.")
        return

    # --- 2. Parse PID Data ---
    start_times = []
    for history in drones_data.values():
        if len(history) > 0 and "time" in history[0]:
            start_times.append(history[0]["time"])
    global_start = min(start_times) if start_times else 0.0

    parsed_data = {} 

    for drone_id, history in drones_data.items():
        raw_times = []
        # Arrays for Roll(0), Pitch(1), Yaw(2), Altitude(3)
        raw_r_sp, raw_r_val = [], []
        raw_p_sp, raw_p_val = [], []
        raw_y_sp, raw_y_val = [], []
        raw_a_sp, raw_a_val = [], [] 

        for frame in history:
            t = frame.get("time", 0)
            if t == 0: continue 
            
            raw_times.append(t - global_start)

            sps = frame.get("current_setpoints", [0, 0, 0, 0])
            vals = frame.get("current_values", [0, 0, 0, 0])
            
            # Ensure length
            if len(sps) < 4: sps.append(0)
            if len(vals) < 4: vals.append(0)

            raw_r_sp.append(sps[0])
            raw_r_val.append(vals[0])

            raw_p_sp.append(sps[1])
            raw_p_val.append(vals[1])

            raw_y_sp.append(sps[2])
            raw_y_val.append(vals[2])
            
            # Altitude (Index 3) - Assuming raw data is in CM
            raw_a_sp.append(sps[3])
            raw_a_val.append(vals[3])

        # --- APPLY SHIFT (Align Setpoint t-1 with Value t) ---
        if len(raw_times) > 1:
            times_shifted = raw_times[1:]
            
            # Values (Response)
            r_val_shifted = raw_r_val[1:]
            p_val_shifted = raw_p_val[1:]
            y_val_shifted = raw_y_val[1:]
            a_val_shifted = raw_a_val[1:]
            
            # Setpoints (Cause)
            r_sp_shifted = raw_r_sp[:-1]
            p_sp_shifted = raw_p_sp[:-1]
            y_sp_shifted = raw_y_sp[:-1]
            a_sp_shifted = raw_a_sp[:-1]
        else:
            times_shifted = raw_times
            r_val_shifted = raw_r_val
            p_val_shifted = raw_p_val
            y_val_shifted = raw_y_val
            a_val_shifted = raw_a_val
            r_sp_shifted = raw_r_sp
            p_sp_shifted = raw_p_sp
            y_sp_shifted = raw_y_sp
            a_sp_shifted = raw_a_sp

        parsed_data[drone_id] = {
            "time": times_shifted,
            "roll":  {"sp": r_sp_shifted, "val": r_val_shifted},
            "pitch": {"sp": p_sp_shifted, "val": p_val_shifted},
            "yaw":   {"sp": y_sp_shifted, "val": y_val_shifted},
            "alt":   {"sp": a_sp_shifted, "val": a_val_shifted},
        }

    # --- 3. Plotting ---
    fig, axes = plt.subplots(4, 1, figsize=(12, 14), sharex=True)
    
    # Title: "PID Analysis (Shifted): filename"
    file_label = os.path.basename(filename)
    fig.suptitle(f"Аналіз PID: {file_label}", fontsize=16)

    colormap = cm.get_cmap('tab10', len(parsed_data))

    def plot_signal(ax, axis_name, label_ukr, unit="рад"):
        # Title: "Control of <Parameter>"
        ax.set_title(f"Керування: {label_ukr}", fontsize=12, fontweight='bold', pad=5)
        ax.set_ylabel(f"Значення ({unit})", fontsize=10)
        ax.grid(True, linestyle='--', alpha=0.5)
        
        for i, (d_id, data) in enumerate(parsed_data.items()):
            t = data["time"]
            sp = data[axis_name]["sp"]
            val = data[axis_name]["val"]
            color = colormap(i)

            # "Setpoint (t-1)" -> "Ціль (t-1)"
            # "Actual (t)" -> "Актуальне (t)"
            label_sp = f"{d_id}: Ціль (t-1)"
            label_val = f"{d_id}: Актуальне (t)"

            ax.plot(t, sp, color=color, linestyle='--', linewidth=1.5, alpha=0.6, label=label_sp)
            ax.plot(t, val, color=color, linestyle='-', linewidth=2.0, alpha=0.9, label=label_val)

    # Plot Roll, Pitch, Yaw, Altitude with Ukrainian labels
    plot_signal(axes[0], "roll", "Roll", "рад")
    plot_signal(axes[1], "pitch", "Pitch", "рад")
    plot_signal(axes[2], "yaw", "Yaw", "рад")
    plot_signal(axes[3], "alt", "Altitude", "см") # Assuming Z is in CM

    axes[3].set_xlabel("Час (секунди)", fontsize=11)
    
    # Legend on top plot
    axes[0].legend(loc='upper right', fontsize=9, framealpha=0.9)

    plt.tight_layout()
    
    # --- Save as SVG ---
    # Save in the same folder as the input file
    output_path = "plots/pid_default/" + filename.split("/")[-1].split(".")[0] + "_pid_analysis.svg"
    plt.savefig(output_path, format='svg')
    print(f"Saved PID plot to: {output_path}")
    
    # plt.show() # Optional: Comment out if running in batch
    plt.close()



def visualize_mismatch_with_mines(filename):
    """
    Visualizes mismatch + Dynamic Mine Detection state.
    - Mines start RED.
    - Mines turn GREEN/CYAN once 'elapsed_time' > 'confirmation_time'.
    """
    
    # --- 1. Load Trajectory Data ---
    try:
        with open(filename, 'r') as f:
            raw_data = json.load(f)
    except Exception as e:
        print(f"Error loading trajectory file: {e}")
        return

    # --- 2. Load Mines & Detection Data (Auto-Discovery) ---
    # Assuming standard folder structure:
    # Trajectory: .../position_mismatches/TIME_TYPE/SEED.json
    # Mines:      .../mines_positions/TIME_TYPE/SEED.json
    # Detections: .../mines_detections/TIME_TYPE/SEED.json (Hypothetical folder for the 2nd file)
    
    # Heuristic to find parallel files
    base_dir = os.path.dirname(filename)      # .../position_mismatches/TIME_TYPE
    seed_name = os.path.basename(filename)    # SEED.json
    
    # 1. Mines Layout File
    mines_dir = base_dir.replace("mismatches", "mines_positions_with_names")
    mines_path = os.path.join(mines_dir, seed_name)
    
    # 2. Detections File (Assuming you save the detection JSON somewhere similar)
    # If not, adjust this replacement logic
    det_dir = base_dir.replace("mismatches", "mines_detections")
    det_path = os.path.join(det_dir, seed_name)

    # Load Mines Layout
    all_mines = {} # {path: {'pos': [x,y,z], 'r': r, 'h': h, 'det_time': None}}
    if os.path.exists(mines_path):
        with open(mines_path, 'r') as f:
            mines_raw = json.load(f)
            # Structure: { "/World/obstacle_mine_0": [[x,y,z], r, h], ... }
            # Note: Your example showed a list inside the dict value: [[x,y,z], r, h]
            for path, data in mines_raw.items():
                pos = np.array(data[0])
                r = data[1]
                h = data[2]
                all_mines[path] = {'pos': pos, 'r': r, 'h': h, 'det_time': None}
    else:
        print(f"Warning: Mines file not found at {mines_path}")

    # Load Detections & Map Times
    if os.path.exists(det_path):
        with open(det_path, 'r') as f:
            det_data = json.load(f)
            # Structure: {"verified_matches": {"1": "/path"...}, "confirmation_times": {"1": 15.85...}}
            matches = det_data.get("verified_matches", {})
            times = det_data.get("confirmation_times", {})
            
            for pid, path in matches.items():
                path = "/".join(path.split("/")[:2])
                if path in all_mines:
                    t_str = times.get(pid)
                    if t_str is not None:
                        all_mines[path]['det_time'] = float(t_str)

    # --- 3. Structure Drone Data ---
    drones_data = {}
    if isinstance(raw_data, list):
        drones_data["Single Drone"] = raw_data
    elif isinstance(raw_data, dict):
        drones_data = raw_data
    
    if not drones_data: return

    max_frames = max(len(history) for history in drones_data.values())
    drone_ids = list(drones_data.keys())
    
    start_times = []
    for history in drones_data.values():
        if len(history) > 0 and "time" in history[0]:
            start_times.append(history[0]["time"])
    global_start_time = min(start_times) if start_times else 0.0

    # Colors
    colormap = cm.get_cmap('tab10', len(drone_ids))
    drone_colors = {did: colormap(i) for i, did in enumerate(drone_ids)}

    # --- 4. Pre-calculate Graph Data ---
    graph_data = {} 
    for drone_id, history in drones_data.items():
        times = []
        errors = []
        for frame in history:
            if "current_state" not in frame or "target_state" not in frame: continue
            
            c_pos = np.array(frame["current_state"][0:3])
            t_pos = np.array(frame["target_state"][0:3])
            
            # Unit conversion check (assuming input is meters if small, cm if large? 
            # Or usually raw LQR data is meters. Let's multiply by 100 for CM visualization)
            # Adjust this factor if your input JSON is already in CM.
            # Your LQR data usually comes in meters [x, y, z].
            c_pos *= 100.0
            t_pos *= 100.0
            
            abs_error = np.linalg.norm(c_pos - t_pos) 
            signed_error = abs_error
            if c_pos[0] > t_pos[0]: signed_error = -abs_error
            errors.append(signed_error)
            
            t = frame.get("time", 0)
            times.append(t - global_start_time)
        graph_data[drone_id] = (times, errors)

    # --- 5. Helper: State Extraction ---
    def extract_state(state_vector):
        # Assuming state vector positions are in Meters -> Convert to CM
        pos = np.array(state_vector[0:3]) * 100.0
        quat_w, quat_x, quat_y, quat_z = state_vector[3:7]
        rot = Rotation.from_quat([quat_x, quat_y, quat_z, quat_w])
        heading_vec = rot.apply([1, 0, 0]) * 30.0 
        vel = np.array(state_vector[7:10]) * 100.0
        return pos, heading_vec, vel

    # --- 6. Constants ---
    WINDOW_SIZE = 1500.0 
    GLOBAL_Z_MIN = 0
    GLOBAL_Z_MAX = 500 # Adjusted for typical flight height

    # --- 7. Setup Plot ---
    fig = plt.figure(figsize=(16, 10))
    ax = fig.add_subplot(111, projection='3d')
    plt.subplots_adjust(bottom=0.15, left=0.25) 
    
    ax.set_xlabel('X [cm]')
    ax.set_ylabel('Y [cm]')
    ax.set_zlabel('Z [cm]')
    ax.view_init(elev=45, azim=135) # Slightly higher view to see mines better

    # --- 8. Setup 2D Error Graph ---
    ax_graph = fig.add_axes([0.02, 0.15, 0.20, 0.25])
    ax_graph.set_title("X-Signed Pos Error (cm)", fontsize=9)
    ax_graph.set_xlabel("Time (s)", fontsize=8)
    ax_graph.grid(True, linestyle='--', alpha=0.5)
    ax_graph.axhline(0, color='black', linewidth=1, alpha=0.3)
    
    for d_id, (ts, errs) in graph_data.items():
        ax_graph.plot(ts, errs, color=drone_colors[d_id], linewidth=1.5, alpha=0.8)
    time_line = ax_graph.axvline(0, color='red', linestyle='--', linewidth=1)

    info_text = fig.text(0.02, 0.95, "", fontsize=9, family='monospace', verticalalignment='top')
    dynamic_plots = []

    # --- 9. Pre-calculate Mine Geometry (Optimization) ---
    # We create one generic cylinder geometry and transform it later
    # or just create point lists. For matplotlib 3D, plot_surface is heavy.
    # wireframe is faster.
    theta = np.linspace(0, 2*np.pi, 10)
    z_unit = np.linspace(0, 1, 2)
    theta_grid, z_grid_unit = np.meshgrid(theta, z_unit)
    x_unit = np.cos(theta_grid)
    y_unit = np.sin(theta_grid)

    def update(val):
        # Clear dynamic elements
        for p in dynamic_plots:
            try: p.remove()
            except: pass
        dynamic_plots.clear()

        frame_idx = int(time_slider.val)
        active_centers = []
        
        # Calculate Time
        current_sim_time = 0.0
        # Find time from first available drone
        for h in drones_data.values():
            if frame_idx < len(h) and "time" in h[frame_idx]:
                current_sim_time = h[frame_idx]["time"]
                break
        
        elapsed = current_sim_time - global_start_time if current_sim_time > 0 else 0.0
        time_line.set_xdata([elapsed])

        text_lines = [
            f"File: {seed_name}",
            f"Frame: {frame_idx + 1}/{max_frames}",
            f"Time:  {elapsed:.2f} s"
        ]

        # --- DRAW MINES ---
        # Logic: Red = Undetected / Not yet detected
        #        Green = Detected (elapsed >= det_time)
        detected_count = 0
        total_mines = len(all_mines)

        for path, m in all_mines.items():
            # Color Logic 
            det_time = m['det_time']
            
            if det_time is not None and elapsed >= det_time:
                # Mine is detected at this time step
                color = 'lime' 
                alpha = 0.8
                detected_count += 1
            else:
                # Undetected OR Future detection
                color = 'red'
                alpha = 0.3 # Make undetected slightly ghosted
            
            # Geometry
            pos = m['pos'] # [x,y,z]
            r = m['r']
            h = m['h']
            
            # Scale cylinder
            x_cyl = pos[0] + r * x_unit
            y_cyl = pos[1] + r * y_unit
            z_cyl = (pos[2] - h/2) + h * z_grid_unit
            
            # Using plot_surface (or plot_wireframe for speed)
            surf = ax.plot_surface(x_cyl, y_cyl, z_cyl, color=color, alpha=alpha, shade=False)
            dynamic_plots.append(surf)

        text_lines.append(f"Mines Found: {detected_count}/{total_mines}")

        # --- DRAW DRONES ---
        for drone_id, history in drones_data.items():
            if frame_idx >= len(history): continue 
            
            frame_data = history[frame_idx]
            color = drone_colors[drone_id]
            
            # Extract
            c_pos, c_head, c_vel = extract_state(frame_data["current_state"])
            t_pos, t_head, t_vel = extract_state(frame_data["target_state"])
            active_centers.append(c_pos)

            # Error calc
            pos_err = np.linalg.norm(t_pos - c_pos)
            
            text_lines.append(f"\n[{drone_id}] Err: {pos_err:.1f}cm")
            
            # Target (Gold X)
            p_t = ax.scatter(t_pos[0], t_pos[1], t_pos[2], c='gold', marker='x', s=50)
            dynamic_plots.append(p_t)

            # Drone (Dot)
            p_c = ax.scatter(c_pos[0], c_pos[1], c_pos[2], color=color, marker='o', s=80)
            dynamic_plots.append(p_c)
            
            # Heading (Quiver)
            q_c = ax.quiver(c_pos[0], c_pos[1], c_pos[2], c_head[0], c_head[1], c_head[2], color=color, length=1.0)
            dynamic_plots.append(q_c)

            # Link Line
            line, = ax.plot([c_pos[0], t_pos[0]], [c_pos[1], t_pos[1]], [c_pos[2], t_pos[2]], 'r--', alpha=0.5)
            dynamic_plots.append(line)

        info_text.set_text("\n".join(text_lines))

        # --- Camera ---
        if active_centers:
            pts = np.array(active_centers)
            center = np.mean(pts, axis=0)
            half = WINDOW_SIZE / 2.0
            ax.set_xlim(center[0] - half, center[0] + half)
            ax.set_ylim(center[1] - half, center[1] + half)
            ax.set_zlim(GLOBAL_Z_MIN, GLOBAL_Z_MAX)
            
        fig.canvas.draw_idle()

    ax_slider = plt.axes([0.25, 0.02, 0.6, 0.03])
    time_slider = Slider(ax_slider, 'Time', 0, max_frames - 1, valinit=0, valstep=1)
    time_slider.on_changed(update)

    update(0)
    plt.show()

def visualize_full_trajectory_with_mines_and_scroll(filename):
    """
    Visualizes trajectory with comprehensive Mine Statistics AND Breakdown by Mine Type.
    - Layout: 3 Columns [Stats | 3D Plot | Log].
    - Stats: Includes per-type breakdown (e.g., TM62: 5/10).
    - Global Title on top.
    """
    
    # --- 1. Load Trajectory Data ---
    try:
        with open(filename, 'r') as f:
            raw_data = json.load(f)
    except Exception as e:
        print(f"Error loading trajectory file: {e}")
        return

    # --- 2. Load Mines & Detection Data ---
    base_dir = os.path.dirname(filename)      
    seed_name = os.path.basename(filename)    
    
    mines_path = os.path.join(base_dir.replace("mismatches", "mines_positions_with_names"), seed_name)
    det_path = os.path.join(base_dir.replace("mismatches", "mines_detections"), seed_name)

    all_mines = {} 

    # A. Load Layout
    if os.path.exists(mines_path):
        try:
            with open(mines_path, 'r') as f:
                mines_raw = json.load(f)
                if isinstance(mines_raw, dict):
                    for path, data in mines_raw.items():
                        # Extract type from path (e.g., "obstacle_mine_tm62_0")
                        # Heuristic: split by '_' and grab relevant parts
                        name_parts = path.split('/')[-1].split('_')
                        # e.g. ['obstacle', 'mine', 'tm62', '0'] -> "TM62"
                        # e.g. ['obstacle', 'mine', '0'] -> "Mine" (Generic)
                        if len(name_parts) >= 3 and name_parts[1] == 'mine':
                            # Check if part 2 is a known type suffix like 'tm62' or 'tm46'
                            # If it is a number, it's likely generic "Mine"
                            if not name_parts[2].isdigit():
                                m_type = name_parts[2].upper()
                            else:
                                m_type = "Generic"
                        else:
                            m_type = "Unknown"

                        all_mines[path] = {
                            'pos': np.array(data[0]), 'r': data[1], 'h': data[2], 
                            'type': m_type,
                            'events': [] 
                        }
                elif isinstance(mines_raw, list):
                    for i, m in enumerate(mines_raw):
                        fake_path = f"mine_{i}"
                        all_mines[fake_path] = {
                            'pos': np.array(m[0]), 'r': m[1], 'h': m[2], 
                            'type': "Generic",
                            'events': []
                        }
            print(f"Loaded {len(all_mines)} mines.")
        except Exception as e:
            print(f"Error parsing mines: {e}")
    else:
        print(f"Mines file not found: {mines_path}")

    # B. Load Detections
    if os.path.exists(det_path):
        try:
            with open(det_path, 'r') as f:
                det_data = json.load(f)
                matches = det_data.get("verified_matches", {})
                times = det_data.get("confirmation_times", {})
                
                for pid, path in matches.items():
                    path = "/".join(path.split("/")[:3])
                    if path in all_mines:
                        t_str = times.get(pid)
                        t_val = 0.0
                        if t_str:
                            if isinstance(t_str, str) and '+' in t_str:
                                try:
                                    parts = t_str.replace('+', '').split(':')
                                    t_val = int(parts[0])*60 + float(parts[1])
                                except: t_val = 0.0
                            else:
                                t_val = float(t_str)
                        all_mines[path]['events'].append((t_val, pid))
                
                for m in all_mines.values():
                    m['events'].sort(key=lambda x: x[0])

        except Exception as e:
            print(f"Error parsing detections: {e}")

    # --- 3. Process Trajectory ---
    drones_data = {}
    if isinstance(raw_data, list):
        drones_data["Single Drone"] = raw_data
    elif isinstance(raw_data, dict):
        drones_data = raw_data

    if not drones_data: return

    full_history = []
    env_obstacles_list = []
    env_obstacles_set = set()
    
    for drone_id, sessions in drones_data.items():
        if not sessions: continue
        for s in sessions:
            if "time" in s:
                pos = s.get("current_state", [0]*13)[:3]
                if not pos and s.get("original_path"): pos = s["original_path"][0]
                if np.mean(np.abs(pos[:3])) < 500: pos = [p * 100 for p in pos[:3]]
                full_history.append({"time": s["time"], "pos": np.array(pos)})

            if s.get("obstacles"):
                for obs in s["obstacles"]:
                    c = tuple(np.round(obs[0], 2))
                    r, h = round(obs[1], 2), round(obs[2], 2)
                    if h > 150: 
                        tup = (c, r, h)
                        if tup not in env_obstacles_set:
                            env_obstacles_set.add(tup)
                            env_obstacles_list.append(tup)

    full_history.sort(key=lambda x: x["time"])
    if not full_history: return

    start_time = full_history[0]["time"]
    times = [x["time"] - start_time for x in full_history]
    max_time = times[-1]
    num_frames = len(full_history)

    # --- 4. Setup Plot Layout ---
    fig = plt.figure(figsize=(20, 11))
    fig.suptitle(f"Trajectory Analysis | Seed {seed_name}", fontsize=16, fontweight='bold', y=0.98)
    
    # Column 1: Statistics (Left)
    ax_stats = fig.add_axes([0.02, 0.15, 0.18, 0.75])
    ax_stats.axis('off')
    ax_stats.set_title("Statistics", fontweight='bold')
    txt_stats = ax_stats.text(0.5, 0.98, "", va='top', ha='center', fontsize=10, family='monospace')

    # Column 2: 3D Plot (Center)
    ax = fig.add_axes([0.22, 0.15, 0.54, 0.75], projection='3d')
    ax.set_xlabel('X [cm]')
    ax.set_ylabel('Y [cm]')
    ax.set_zlabel('Z [cm]')
    ax.view_init(elev=45, azim=135)

    # Column 3: Detection Log (Right)
    ax_legend = fig.add_axes([0.78, 0.15, 0.20, 0.75])
    ax_legend.axis('off')
    ax_legend.set_title("Detection Log", fontweight='bold')
    txt_log = ax_legend.text(0.5, 0.98, "", va='top', ha='center', fontsize=9, family='monospace')

    # --- 5. Helper Drawing Function ---
    def draw_obj_list(obj_list, color, alpha, lw):
        if not obj_list: return []
        c_x, c_y, c_z, s_x, s_y, s_z = [], [], [], [], [], []
        theta = np.linspace(0, 2*np.pi, 8)
        cos_t, sin_t = np.cos(theta), np.sin(theta)
        
        for (c_tup, r, h) in obj_list:
            c = c_tup
            z_bot, z_top = c[2]-h/2, c[2]+h/2
            rel_x, rel_y = r*cos_t, r*sin_t
            x_c, y_c = c[0]+rel_x, c[1]+rel_y
            
            c_x.extend(x_c); c_x.append(np.nan)
            c_y.extend(y_c); c_y.append(np.nan)
            c_z.extend([z_bot]*len(x_c)); c_z.append(np.nan)
            c_x.extend(x_c); c_x.append(np.nan)
            c_y.extend(y_c); c_y.append(np.nan)
            c_z.extend([z_top]*len(x_c)); c_z.append(np.nan)
            
            for i in range(0, len(theta), 2):
                s_x.extend([x_c[i], x_c[i], np.nan])
                s_y.extend([y_c[i], y_c[i], np.nan])
                s_z.extend([z_bot, z_top, np.nan])
        
        lines = []
        if c_x: lines.append(ax.plot(c_x, c_y, c_z, color=color, alpha=alpha, linewidth=lw)[0])
        if s_x: lines.append(ax.plot(s_x, s_y, s_z, color=color, alpha=alpha*0.5, linewidth=lw*0.5)[0])
        return lines

    draw_obj_list(env_obstacles_list, 'gray', 0.4, 0.8)

    # --- 6. Dynamic Update ---
    dynamic_artists = [] 
    MINE_VISUAL_SCALE = 3.0

    def update(val):
        for art in dynamic_artists:
            try: art.remove()
            except: pass
        dynamic_artists.clear()
        
        curr_t = val
        
        mines_red, mines_green, mines_orange = [], [], []
        total_mines = len(all_mines)
        count_detected_unique = 0
        count_doubles = 0
        count_undetected = 0
        raw_log_entries = []

        # Stats Per Type
        # { "TM62": {"total": 0, "found": 0}, "TM46": ... }
        type_stats = defaultdict(lambda: {"total": 0, "found": 0})

        for path, m in all_mines.items():
            happened_events = [e for e in m['events'] if e[0] <= curr_t]
            det_count = len(happened_events)
            vis_r, vis_h = m['r'] * MINE_VISUAL_SCALE, m['h'] * MINE_VISUAL_SCALE
            geom = (m['pos'], vis_r, vis_h)
            mine_name = path.split('/')[-1]
            m_type = m['type']
            
            # Aggregate Type Stats
            type_stats[m_type]["total"] += 1
            if det_count > 0:
                type_stats[m_type]["found"] += 1

            if det_count == 0:
                mines_red.append(geom)
                count_undetected += 1
            elif det_count == 1:
                mines_green.append(geom)
                count_detected_unique += 1
                t_event, pid = happened_events[0]
                entry_str = f"[#{pid:<2}] {mine_name:<16} | {t_event:>5.1f}s"
                raw_log_entries.append((t_event, entry_str))
            else:
                mines_orange.append(geom) 
                count_detected_unique += 1 
                count_doubles += (det_count - 1)
                t_first, pid_first = happened_events[0]
                times_str = ", ".join([f"{e[0]:.0f}s" for e in happened_events])
                entry_str = f"[#{pid_first:<2}] {mine_name:<16} | {times_str}"
                raw_log_entries.append((t_first, entry_str))

        raw_log_entries.sort(key=lambda x: x[0])
        detection_log = [x[1] for x in raw_log_entries]

        dynamic_artists.extend(draw_obj_list(mines_red, 'red', 0.2, 0.8))
        dynamic_artists.extend(draw_obj_list(mines_green, 'lime', 0.8, 1.5))
        dynamic_artists.extend(draw_obj_list(mines_orange, 'orange', 0.9, 2.0))

        idx = np.searchsorted(times, curr_t)
        if idx >= num_frames: idx = num_frames - 1
        current_pos = full_history[idx]["pos"]
        
        trace_x = [h["pos"][0] for i, h in enumerate(full_history) if i <= idx]
        trace_y = [h["pos"][1] for i, h in enumerate(full_history) if i <= idx]
        trace_z = [h["pos"][2] for i, h in enumerate(full_history) if i <= idx]
        
        line, = ax.plot(trace_x, trace_y, trace_z, color='blue', linewidth=1.5)
        dynamic_artists.append(line)
        
        scat = ax.scatter([current_pos[0]], [current_pos[1]], [current_pos[2]], 
                          color='blue', s=100, marker='o', edgecolors='white')
        dynamic_artists.append(scat)

        # --- UPDATE TEXTS ---
        separator = "-"*25 + "\n"
        
        # Build Stats String
        stats_str = (
            f"{'Time':<14} : {curr_t:>6.2f} s\n"
            f"{separator}"
            f"{'Total Mines':<14} : {total_mines:>6}\n"
            f"{'Unique Found':<14} : {count_detected_unique:>6}\n"
            f"{'Undetected':<14} : {count_undetected:>6}\n"
            f"{'Double Counts':<14} : {count_doubles:>6}\n"
            f"{separator}"
            f"By Type:\n"
        )
        
        # Add Type Breakdown
        for m_t, data in type_stats.items():
            found = data['found']
            total = data['total']
            perc = (found/total)*100 if total > 0 else 0
            stats_str += f" {m_t:<13} : {found:>2}/{total:<2} ({perc:.0f}%)\n"
        
        txt_stats.set_text(stats_str)
        
        # Log
        max_lines = 40
        log_header = f"{'ID':<4} {'Mine Name':<16} | {'Time':>6}\n" + "-"*35 + "\n"
        
        if not detection_log:
            full_log_str = log_header + "No detections yet."
        else:
            visible_log = detection_log[-max_lines:] 
            full_log_str = log_header + "\n".join(visible_log)
            if len(detection_log) > max_lines:
                full_log_str = log_header + f"... ({len(detection_log)-max_lines} hidden) ...\n" + "\n".join(visible_log)
        
        txt_log.set_text(full_log_str)

    # --- 7. Slider ---
    ax_slider = plt.axes([0.25, 0.02, 0.50, 0.03])
    slider = Slider(ax_slider, 'Time (s)', 0, max_time, valinit=0)
    slider.on_changed(update)

    # --- 8. Auto-Scaling ---
    all_points = [h["pos"] for h in full_history]
    for m in all_mines.values():
        all_points.append(m['pos'])
    
    if all_points:
        pts = np.array(all_points)
        min_v, max_v = pts.min(axis=0), pts.max(axis=0)
        centers = (max_v + min_v) / 2
        max_span = (max_v - min_v).max() / 2
        if max_span == 0: max_span = 100
        ax.set_xlim(centers[0]-max_span, centers[0]+max_span)
        ax.set_ylim(centers[1]-max_span, centers[1]+max_span)
        ax.set_zlim(0, 1000)
        ax.set_box_aspect((1, 1, 1000/(max_span*2)))

    update(0)
    plt.show()

def load_rotation_debug_data(filename):
    """Loads the rotation debug log file."""
    try:
        with open(filename, 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"File {filename} not found.")
        return []
    except json.JSONDecodeError:
        print(f"Error decoding JSON from {filename}.")
        return []

def load_trajectory_data(filename):
    """Loads the main trajectory data."""
    try:
        with open(filename, 'r') as f:
            return json.load(f)
    except Exception as e:
        print(f"Error loading trajectory file: {e}")
        return None

def load_mines_and_detections(filename):
    """Loads mine positions and detection data."""
    base_dir = os.path.dirname(filename)
    seed_name = os.path.basename(filename)
    mines_path = os.path.join(base_dir.replace("mismatches", "mines_positions_with_names"), seed_name)
    det_path = os.path.join(base_dir.replace("mismatches", "mines_detections"), seed_name)

    all_mines = {}

    if os.path.exists(mines_path):
        try:
            with open(mines_path, 'r') as f:
                mines_raw = json.load(f)
                if isinstance(mines_raw, dict):
                    for path, data in mines_raw.items():
                        name_parts = path.split('/')[-1].split('_')
                        if len(name_parts) >= 3 and name_parts[1] == 'mine':
                            if not name_parts[2].isdigit():
                                m_type = name_parts[2].upper()
                            else:
                                m_type = "Generic"
                        else:
                            m_type = "Unknown"
                        all_mines[path] = {
                            'pos': np.array(data[0]), 'r': data[1], 'h': data[2], 
                            'type': m_type,
                            'events': [] 
                        }
                elif isinstance(mines_raw, list):
                    for i, m in enumerate(mines_raw):
                        fake_path = f"mine_{i}"
                        all_mines[fake_path] = {
                            'pos': np.array(m[0]), 'r': m[1], 'h': m[2], 
                            'type': "Generic",
                            'events': []
                        }
        except Exception as e:
            print(f"Error parsing mines: {e}")

    if os.path.exists(det_path):
        try:
            with open(det_path, 'r') as f:
                det_data = json.load(f)
                matches = det_data.get("verified_matches", {})
                times = det_data.get("confirmation_times", {})
                
                for pid, path in matches.items():
                    path = "/".join(path.split("/")[:3])
                    if path in all_mines:
                        t_str = times.get(pid)
                        t_val = 0.0
                        if t_str:
                            if isinstance(t_str, str) and '+' in t_str:
                                try:
                                    parts = t_str.replace('+', '').split(':')
                                    t_val = int(parts[0])*60 + float(parts[1])
                                except: t_val = 0.0
                            else:
                                t_val = float(t_str)
                        all_mines[path]['events'].append((t_val, pid))
                
                for m in all_mines.values():
                    m['events'].sort(key=lambda x: x[0])
        except Exception as e:
            print(f"Error parsing detections: {e}")
            
    return all_mines

def process_trajectory(raw_data):
    """Extracts drone history and obstacles from raw trajectory data."""
    drones_data = {}
    if isinstance(raw_data, list):
        drones_data["Single Drone"] = raw_data
    elif isinstance(raw_data, dict):
        drones_data = raw_data

    if not drones_data: return [], []

    full_history = []
    env_obstacles_set = set()
    
    for drone_id, sessions in drones_data.items():
        if not sessions: continue
        for s in sessions:
            if "time" in s:
                pos = s.get("current_state", [0]*13)[:3]
                if not pos and s.get("original_path"): pos = s["original_path"][0]
                if np.mean(np.abs(pos[:3])) < 500: pos = [p * 100 for p in pos[:3]]
                full_history.append({"time": s["time"], "pos": np.array(pos)})

            if s.get("obstacles"):
                for obs in s["obstacles"]:
                    c = tuple(np.round(obs[0], 2))
                    r, h = round(obs[1], 2), round(obs[2], 2)
                    if h > 150: 
                        tup = (c, r, h)
                        if tup not in env_obstacles_set:
                            env_obstacles_set.add(tup)
    
    full_history.sort(key=lambda x: x["time"])
    return full_history, list(env_obstacles_set)

def visualize_plot_rotation_debug(filename):
    """
    Visualizes trajectory with comprehensive Mine Statistics, Mine Type Breakdown,
    AND Planner Rotation Logic (Body vs Global paths + Goal).
    """
    
    # Load all data
    raw_data = load_trajectory_data(filename)
    if not raw_data: return

    base_dir = os.path.dirname(filename)
    seed_name = os.path.basename(filename)
    
    rotation_data = load_rotation_debug_data(os.path.join(base_dir.replace("mismatches", "rl_paths"), seed_name))
    all_mines = load_mines_and_detections(filename)
    full_history, env_obstacles_list = process_trajectory(raw_data)

    if not full_history: return

    start_time = full_history[0]["time"]
    times = [x["time"] - start_time for x in full_history]
    max_time = times[-1]
    num_frames = len(full_history)

    # Align Rotation Data Times
    norm_rot_times = []
    if rotation_data:
        for r in rotation_data:
            if "time" in r:
                norm_rot_times.append(r["time"] - start_time)
            else:
                norm_rot_times.append(-1)
    norm_rot_times = np.array(norm_rot_times)

    # Setup Plot Layout
    fig = plt.figure(figsize=(20, 11))
    fig.suptitle(f"Trajectory & Planner Debug | Seed {seed_name}", fontsize=16, fontweight='bold', y=0.98)
    
    ax_stats = fig.add_axes([0.02, 0.15, 0.18, 0.75])
    ax_stats.axis('off')
    ax_stats.set_title("Statistics", fontweight='bold')
    txt_stats = ax_stats.text(0.5, 0.98, "", va='top', ha='center', fontsize=10, family='monospace')

    ax = fig.add_axes([0.22, 0.15, 0.54, 0.75], projection='3d')
    ax.set_xlabel('X [cm]')
    ax.set_ylabel('Y [cm]')
    ax.set_zlabel('Z [cm]')
    ax.view_init(elev=45, azim=135)

    ax_legend = fig.add_axes([0.78, 0.15, 0.20, 0.75])
    ax_legend.axis('off')
    ax_legend.set_title("Detection Log", fontweight='bold')
    txt_log = ax_legend.text(0.5, 0.98, "", va='top', ha='center', fontsize=9, family='monospace')

    # Helper Drawing Function
    def draw_obj_list(obj_list, color, alpha, lw):
        if not obj_list: return []
        c_x, c_y, c_z, s_x, s_y, s_z = [], [], [], [], [], []
        theta = np.linspace(0, 2*np.pi, 8)
        cos_t, sin_t = np.cos(theta), np.sin(theta)
        
        for (c_tup, r, h) in obj_list:
            c = c_tup
            z_bot, z_top = c[2]-h/2, c[2]+h/2
            rel_x, rel_y = r*cos_t, r*sin_t
            x_c, y_c = c[0]+rel_x, c[1]+rel_y
            
            c_x.extend(x_c); c_x.append(np.nan)
            c_y.extend(y_c); c_y.append(np.nan)
            c_z.extend([z_bot]*len(x_c)); c_z.append(np.nan)
            c_x.extend(x_c); c_x.append(np.nan)
            c_y.extend(y_c); c_y.append(np.nan)
            c_z.extend([z_top]*len(x_c)); c_z.append(np.nan)
            
            for i in range(0, len(theta), 2):
                s_x.extend([x_c[i], x_c[i], np.nan])
                s_y.extend([y_c[i], y_c[i], np.nan])
                s_z.extend([z_bot, z_top, np.nan])
        
        lines = []
        if c_x: lines.append(ax.plot(c_x, c_y, c_z, color=color, alpha=alpha, linewidth=lw)[0])
        if s_x: lines.append(ax.plot(s_x, s_y, s_z, color=color, alpha=alpha*0.5, linewidth=lw*0.5)[0])
        return lines

    draw_obj_list(env_obstacles_list, 'gray', 0.4, 0.8)

    dynamic_artists = [] 
    MINE_VISUAL_SCALE = 3.0

    def update(val):
        for art in dynamic_artists:
            try: art.remove()
            except: pass
        dynamic_artists.clear()
        
        curr_t = val
        
        # Draw Mines
        mines_red, mines_green, mines_orange = [], [], []
        total_mines = len(all_mines)
        count_detected_unique = 0
        count_doubles = 0
        count_undetected = 0
        raw_log_entries = []
        type_stats = defaultdict(lambda: {"total": 0, "found": 0})

        for path, m in all_mines.items():
            happened_events = [e for e in m['events'] if e[0] <= curr_t]
            det_count = len(happened_events)
            vis_r, vis_h = m['r'] * MINE_VISUAL_SCALE, m['h'] * MINE_VISUAL_SCALE
            geom = (m['pos'], vis_r, vis_h)
            mine_name = path.split('/')[-1]
            m_type = m['type']
            
            type_stats[m_type]["total"] += 1
            if det_count > 0: type_stats[m_type]["found"] += 1

            if det_count == 0:
                mines_red.append(geom)
                count_undetected += 1
            elif det_count == 1:
                mines_green.append(geom)
                count_detected_unique += 1
                t_event, pid = happened_events[0]
                entry_str = f"[#{pid:<2}] {mine_name:<16} | {t_event:>5.1f}s"
                raw_log_entries.append((t_event, entry_str))
            else:
                mines_orange.append(geom) 
                count_detected_unique += 1 
                count_doubles += (det_count - 1)
                t_first, pid_first = happened_events[0]
                times_str = ", ".join([f"{e[0]:.0f}s" for e in happened_events])
                entry_str = f"[#{pid_first:<2}] {mine_name:<16} | {times_str}"
                raw_log_entries.append((t_first, entry_str))

        raw_log_entries.sort(key=lambda x: x[0])
        detection_log = [x[1] for x in raw_log_entries]

        dynamic_artists.extend(draw_obj_list(mines_red, 'red', 0.2, 0.8))
        dynamic_artists.extend(draw_obj_list(mines_green, 'lime', 0.8, 1.5))
        dynamic_artists.extend(draw_obj_list(mines_orange, 'orange', 0.9, 2.0))

        # Draw Drone History
        idx = np.searchsorted(times, curr_t)
        if idx >= num_frames: idx = num_frames - 1
        current_pos = full_history[idx]["pos"]
        
        trace_x = [h["pos"][0] for i, h in enumerate(full_history) if i <= idx]
        trace_y = [h["pos"][1] for i, h in enumerate(full_history) if i <= idx]
        trace_z = [h["pos"][2] for i, h in enumerate(full_history) if i <= idx]
        
        line, = ax.plot(trace_x, trace_y, trace_z, color='blue', linewidth=1.5, alpha=0.5)
        dynamic_artists.append(line)
        
        scat = ax.scatter([current_pos[0]], [current_pos[1]], [current_pos[2]], 
                          color='blue', s=100, marker='o', edgecolors='white', zorder=10)
        dynamic_artists.append(scat)

        v_body = None
        v_glob = None

        # Draw Planner Debug Visualization
        if rotation_data:
            diffs = np.abs(norm_rot_times - curr_t)
            rot_idx = np.argmin(diffs)
            
            if diffs[rot_idx] < 0.5:
                frame = rotation_data[rot_idx]
                d_pos = np.array(frame["start_pos"])                
                
                # --- NEW: GOAL MARKER ---
                if "goal_w" in frame:
                    goal_pos = np.array(frame["goal_w"])
                    g_scat = ax.scatter([goal_pos[0]], [goal_pos[1]], [goal_pos[2]],
                                        color='purple', s=200, marker='*', edgecolors='white', label='Goal')
                    dynamic_artists.append(g_scat)
                    
                    # Optional: Draw dashed line from Drone to Goal
                    l_goal, = ax.plot([d_pos[0], goal_pos[0]], [d_pos[1], goal_pos[1]], [d_pos[2], goal_pos[2]],
                                      color='purple', linestyle=':', linewidth=1, alpha=0.5)
                    dynamic_artists.append(l_goal)

                # Velocity Vectors
                v_body = np.array(frame["velocity_body"])
                v_glob = np.array(frame["velocity_global"])
                
                scale = 20.0 
                
                vb_end = d_pos + (v_body / (np.linalg.norm(v_body)+1e-6) * scale)
                l1, = ax.plot([d_pos[0], vb_end[0]], [d_pos[1], vb_end[1]], [d_pos[2], vb_end[2]], 
                              color='red', linewidth=2, linestyle='--', label='Vel Body')
                dynamic_artists.append(l1)

                vg_end = d_pos + (v_glob / (np.linalg.norm(v_glob)+1e-6) * scale)
                l2, = ax.plot([d_pos[0], vg_end[0]], [d_pos[1], vg_end[1]], [d_pos[2], vg_end[2]], 
                              color='lime', linewidth=3, label='Vel Global')
                dynamic_artists.append(l2)

                path_pre = np.array(frame["path_before_rotation"])
                path_post = np.array(frame["path_after_rotation"])

                if len(path_pre) > 1:
                    l3, = ax.plot(path_pre[:,0], path_pre[:,1], path_pre[:,2], 
                            color='red', linestyle=':', linewidth=1, alpha=0.6)
                    dynamic_artists.append(l3)

                if len(path_post) > 1:
                    l4, = ax.plot(path_post[:,0], path_post[:,1], path_post[:,2], 
                            color='lime', linestyle='-', linewidth=2, alpha=0.8)
                    dynamic_artists.append(l4)

        # Update Texts
        separator = "-"*25 + "\n"
        velocity_text = f"[{v_body[0]:.4f},{v_body[1]:.4f},{v_body[2]:.4f}]" if v_body is not None else "None"
        global_velocity_text = f"[{v_glob[0]:.4f},{v_glob[1]:.4f},{v_glob[2]:.4f}]" if v_glob is not None else "None"
        stats_str = (
            f"{'Time':<14} : {curr_t:>6.2f} s\n"
            f"{separator}"
            f"{'RL Velocity':<14} : {velocity_text}\n"
            f"{'Rotated Velocity':<14} : {global_velocity_text}\n"
            f"{'Total Mines':<14} : {total_mines:>6}\n"
            f"{'Unique Found':<14} : {count_detected_unique:>6}\n"
            f"{'Undetected':<14} : {count_undetected:>6}\n"
            f"{'Double Counts':<14} : {count_doubles:>6}\n"
            f"{separator}"
            f"By Type:\n"
        )
        for m_t, data in type_stats.items():
            found, total = data['found'], data['total']
            perc = (found/total)*100 if total > 0 else 0
            stats_str += f" {m_t:<13} : {found:>2}/{total:<2} ({perc:.0f}%)\n"
        txt_stats.set_text(stats_str)
        
        max_lines = 40
        log_header = f"{'ID':<4} {'Mine Name':<16} | {'Time':>6}\n" + "-"*35 + "\n"
        if not detection_log:
            full_log_str = log_header + "No detections yet."
        else:
            visible_log = detection_log[-max_lines:] 
            full_log_str = log_header + "\n".join(visible_log)
            if len(detection_log) > max_lines:
                full_log_str = log_header + f"... ({len(detection_log)-max_lines} hidden) ...\n" + "\n".join(visible_log)
        txt_log.set_text(full_log_str)

    # Slider
    ax_slider = plt.axes([0.25, 0.02, 0.50, 0.03])
    slider = Slider(ax_slider, 'Time (s)', 0, max_time, valinit=0)
    slider.on_changed(update)

    # Auto-Scaling
    all_points = [h["pos"] for h in full_history]
    for m in all_mines.values():
        all_points.append(m['pos'])
    
    if all_points:
        pts = np.array(all_points)
        min_v, max_v = pts.min(axis=0), pts.max(axis=0)
        centers = (max_v + min_v) / 2
        max_span = (max_v - min_v).max() / 2
        if max_span == 0: max_span = 100
        ax.set_xlim(centers[0]-max_span, centers[0]+max_span)
        ax.set_ylim(centers[1]-max_span, centers[1]+max_span)
        ax.set_zlim(0, 1000)
        ax.set_box_aspect((1, 1, 1000/(max_span*2)))

    update(0)
    plt.show()