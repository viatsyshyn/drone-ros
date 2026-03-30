import numpy as np
import json
from .paths import get_plots_dir


PLOTS_DIR = get_plots_dir()

def convert_numpy_to_list(data):
    """
    Recursively traverses a data structure and converts any NumPy arrays
    or scalars it finds into standard Python types, making it JSON serializable.
    """
    # 1. Handle NumPy Arrays (convert to list)
    if isinstance(data, np.ndarray):
        return data.tolist()
    
    # 2. Handle Dictionaries (recurse values)
    if isinstance(data, dict):
        return {key: convert_numpy_to_list(value) for key, value in data.items()}
    
    # 3. Handle Lists and Tuples (recurse items)
    # JSON doesn't have tuples, so we convert them to lists
    if isinstance(data, (list, tuple)):
        return [convert_numpy_to_list(item) for item in data]
        
    # 4. Handle NumPy Scalars (The critical fix for JSON errors)
    # Convert numpy ints to python int
    if isinstance(data, np.integer):
        return int(data)
        
    # Convert numpy floats to python float
    if isinstance(data, np.floating):
        return float(data)
        
    # Convert numpy bools to python bool
    if isinstance(data, (np.bool_, bool)):
        return bool(data)
        
    # 5. Return standard types (int, float, str, None) as is
    return data


def save_path_to_file(seed, start_time, mission_type, obstacles_count, obstacles_distance, all_drones_data):
    try:
        # 1. Clean the entire dictionary structure using the helper
        # This handles the Multi-Drone dictionary structure automatically
        data_to_save = convert_numpy_to_list(all_drones_data)
        
        # --- Folder Setup ---
        maps_root = PLOTS_DIR / 'maps'
        maps_root.mkdir(parents=True, exist_ok=True)
        
        mission_type_joined = "_".join(mission_type.split(" ")).lower()
        maps_folder = f"maps/{seed}_{mission_type_joined}"
        runs_folder = f"runs/{start_time}_{mission_type_joined}"

        if obstacles_count > 0:
            obstacles_info = f"_{obstacles_count}_{obstacles_distance}"
            maps_folder += obstacles_info
            runs_folder += obstacles_info

        # 2. Save to Maps Folder
        output_filename_maps = PLOTS_DIR / maps_folder / f"{seed}_{start_time}.json"
        output_filename_maps.parent.mkdir(parents=True, exist_ok=True)
        with open(output_filename_maps, 'w') as f:
            json.dump(data_to_save, f, indent=4)

        # 3. Save to Runs Folder
        runs_root = PLOTS_DIR / 'runs'
        runs_root.mkdir(parents=True, exist_ok=True)
        
        output_filename_runs = PLOTS_DIR / runs_folder / f"{seed}.json"
        output_filename_runs.parent.mkdir(parents=True, exist_ok=True)
        with open(output_filename_runs, 'w') as f:
            json.dump(data_to_save, f, indent=4)

        print(f"Saved to {maps_folder} and {runs_folder}.")
        
    except Exception as e:
        print(f"Failed to save shortcut history for seed {seed}: {e}")
        # import traceback
        # traceback.print_exc()

def save_mismatch_to_file(seed, start_time, mission_type, obstacles_count, obstacles_distance, all_drones_mismatch):
    """
    Saves the position mismatch history (LQR target vs Current state) for all drones.
    """
    try:
        # 1. Clean the data
        data_to_save = convert_numpy_to_list(all_drones_mismatch)
        
        # --- Folder Setup ---
        # We create a specific 'mismatches' folder parallel to 'maps' and 'runs'
        mismatches_root = PLOTS_DIR / 'mismatches'
        mismatches_root.mkdir(parents=True, exist_ok=True)
        
        mission_type_joined = "_".join(mission_type.split(" ")).lower()
        mismatches_folder = f"mismatches/{start_time}_{mission_type_joined}"

        if obstacles_count > 0:
            obstacles_info = f"_{obstacles_count}_{obstacles_distance}"
            mismatches_folder += obstacles_info

        # 2. Save to Mismatches Folder
        output_filename = PLOTS_DIR / mismatches_folder / f"{seed}.json"
        output_filename.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_filename, 'w') as f:
            json.dump(data_to_save, f, indent=4)

        print(f"Saved position mismatch data to {output_filename}")
        
    except Exception as e:
        print(f"Failed to save mismatch history for seed {seed}: {e}")

def save_velocity_mismatch_to_file(seed, start_time, mission_type, obstacles_count, obstacles_distance, all_drones_velocity):
    """
    Saves the velocity comparison history (Real vs Optical Flow) for all drones.
    """
    try:
        # 1. Clean the data
        data_to_save = convert_numpy_to_list(all_drones_velocity)
        
        # --- Folder Setup ---
        # Create 'velocity_mismatches' folder
        base_folder = PLOTS_DIR / 'velocity_mismatches'
        base_folder.mkdir(parents=True, exist_ok=True)
        
        mission_type_joined = "_".join(mission_type.split(" ")).lower()
        sub_folder = f"{start_time}_{mission_type_joined}"

        if obstacles_count > 0:
            obstacles_info = f"_{obstacles_count}_{obstacles_distance}"
            sub_folder += obstacles_info

        # 2. Save to Velocity Folder
        full_path = base_folder / sub_folder / f"{seed}.json"
        full_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(full_path, 'w') as f:
            json.dump(data_to_save, f, indent=4)

        print(f"Saved velocity mismatch data to {full_path}")
        
    except Exception as e:
        print(f"Failed to save velocity history for seed {seed}: {e}")


def save_position_mismatch_to_file(seed, start_time, mission_type, obstacles_count, obstacles_distance, all_drones_position):
    """
    Saves the position comparison history (Real vs Estimated) for all drones.
    """
    try:
        # 1. Clean the data
        data_to_save = convert_numpy_to_list(all_drones_position)
        
        # --- Folder Setup ---
        base_folder = PLOTS_DIR / 'position_mismatches'
        base_folder.mkdir(parents=True, exist_ok=True)
        
        mission_type_joined = "_".join(mission_type.split(" ")).lower()
        sub_folder = f"{start_time}_{mission_type_joined}"

        if obstacles_count > 0:
            obstacles_info = f"_{obstacles_count}_{obstacles_distance}"
            sub_folder += obstacles_info

        # 2. Save
        full_path = base_folder / sub_folder / f"{seed}.json"
        full_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(full_path, 'w') as f:
            json.dump(data_to_save, f, indent=4)

        print(f"Saved position mismatch data to {full_path}")
        
    except Exception as e:
        print(f"Failed to save position history for seed {seed}: {e}")


def save_mines_positions_to_file(seed, start_time, mission_type, obstacles_count, obstacles_distance, mines_data):
    """
    Saves the spawned mine positions to a file.
    """
    try:
        # 1. Clean the data (ensure it's JSON serializable)
        data_to_save = convert_numpy_to_list(mines_data)
        
        # --- Folder Setup ---
        # Change base folder to 'mines_positions'
        base_folder = PLOTS_DIR / 'mines_positions'
        base_folder.mkdir(parents=True, exist_ok=True)
        
        # Create subfolder name: Time_MissionType_ObsCount_ObsDist
        mission_type_joined = "_".join(mission_type.split(" ")).lower()
        sub_folder = f"{start_time}_{mission_type_joined}"

        if obstacles_count > 0:
            obstacles_info = f"_{obstacles_count}_{obstacles_distance}"
            sub_folder += obstacles_info

        # 2. Save
        full_path = base_folder / sub_folder / f"{seed}.json"
        full_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(full_path, 'w') as f:
            json.dump(data_to_save, f, indent=4)

        print(f"Saved mines positions to {full_path}")
        
    except Exception as e:
        print(f"Failed to save mines positions for seed {seed}: {e}")

def save_mines_with_names_to_file(seed, start_time, mission_type, obstacles_count, obstacles_distance, mines_data):
    """
    Saves the spawned mine positions to a file.
    """
    try:
        # 1. Clean the data (ensure it's JSON serializable)
        data_to_save = convert_numpy_to_list(mines_data)
        
        # --- Folder Setup ---
        # Change base folder to 'mines_positions'
        base_folder = PLOTS_DIR / 'mines_positions_with_names'
        base_folder.mkdir(parents=True, exist_ok=True)
        
        # Create subfolder name: Time_MissionType_ObsCount_ObsDist
        mission_type_joined = "_".join(mission_type.split(" ")).lower()
        sub_folder = f"{start_time}_{mission_type_joined}"

        if obstacles_count > 0:
            obstacles_info = f"_{obstacles_count}_{obstacles_distance}"
            sub_folder += obstacles_info

        # 2. Save
        full_path = base_folder / sub_folder / f"{seed}.json"
        full_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(full_path, 'w') as f:
            json.dump(data_to_save, f, indent=4)

        print(f"Saved mines positions to {full_path}")
        
    except Exception as e:
        print(f"Failed to save mines positions for seed {seed}: {e}")

def save_mines_detections_to_file(seed, start_time, mission_type, obstacles_count, obstacles_distance, mines_data):
    """
    Saves the spawned mine positions to a file.
    """
    try:
        # 1. Clean the data (ensure it's JSON serializable)
        data_to_save = convert_numpy_to_list(mines_data)
        
        # --- Folder Setup ---
        # Change base folder to 'mines_positions'
        base_folder = PLOTS_DIR / 'mines_detections'
        base_folder.mkdir(parents=True, exist_ok=True)
        
        # Create subfolder name: Time_MissionType_ObsCount_ObsDist
        mission_type_joined = "_".join(mission_type.split(" ")).lower()
        sub_folder = f"{start_time}_{mission_type_joined}"

        if obstacles_count > 0:
            obstacles_info = f"_{obstacles_count}_{obstacles_distance}"
            sub_folder += obstacles_info

        # 2. Save
        full_path = base_folder / sub_folder / f"{seed}.json"
        full_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(full_path, 'w') as f:
            json.dump(data_to_save, f, indent=4)

        print(f"Saved mines detections to {full_path}")
        
    except Exception as e:
        print(f"Failed to save mines detections for seed {seed}: {e}")

def save_rl_paths_to_file(seed, start_time, mission_type, obstacles_count, obstacles_distance, rl_data):
    """
    Saves the spawned mine positions to a file.
    """
    try:
        # 1. Clean the data (ensure it's JSON serializable)
        data_to_save = convert_numpy_to_list(rl_data)
        
        # --- Folder Setup ---
        # Change base folder to 'mines_positions'
        base_folder = PLOTS_DIR / 'rl_paths'
        base_folder.mkdir(parents=True, exist_ok=True)
        
        # Create subfolder name: Time_MissionType_ObsCount_ObsDist
        mission_type_joined = "_".join(mission_type.split(" ")).lower()
        sub_folder = f"{start_time}_{mission_type_joined}"

        if obstacles_count > 0:
            obstacles_info = f"_{obstacles_count}_{obstacles_distance}"
            sub_folder += obstacles_info

        # 2. Save
        full_path = base_folder / sub_folder / f"{seed}.json"
        full_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(full_path, 'w') as f:
            json.dump(data_to_save, f, indent=4)

        print(f"Saved rl paths to {full_path}")
        
    except Exception as e:
        print(f"Failed to save rl paths for seed {seed}: {e}")

def save_rl_paths_multiple_to_file(seed, start_time, mission_type, obstacles_count, obstacles_distance, rl_data):
    """
    Saves the spawned mine positions to a file.
    """
    try:
        # 1. Clean the data (ensure it's JSON serializable)
        data_to_save = convert_numpy_to_list(rl_data)
        
        # --- Folder Setup ---
        # Change base folder to 'mines_positions'
        base_folder = PLOTS_DIR / 'rl_paths_multiple'
        base_folder.mkdir(parents=True, exist_ok=True)
        
        # Create subfolder name: Time_MissionType_ObsCount_ObsDist
        mission_type_joined = "_".join(mission_type.split(" ")).lower()
        sub_folder = f"{start_time}_{mission_type_joined}"

        if obstacles_count > 0:
            obstacles_info = f"_{obstacles_count}_{obstacles_distance}"
            sub_folder += obstacles_info

        # 2. Save
        full_path = base_folder / sub_folder / f"{seed}.json"
        full_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(full_path, 'w') as f:
            json.dump(data_to_save, f, indent=4)

        print(f"Saved rl paths to {full_path}")
        
    except Exception as e:
        print(f"Failed to save rl paths for seed {seed}: {e}")
