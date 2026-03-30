import os
import glob
import multiprocessing
from datetime import datetime
import re

# We assume your existing visualizer is in a file named plot_helper.py
# If it's in a different file, change the import statement accordingly.
try:
    from plot_helper import visualize_sessions_from_file, \
                            visualize_mismatch_from_file, \
                            visualize_error_graph, \
                            visualize_full_trajectory_from_file,\
                            visualize_velocity_graph, \
                            visualize_position_graph, \
                            visualize_position_graph_3d, \
                            visualize_mismatch_from_file_pid, \
                            visualize_pid_only, \
                            visualize_full_trajectory_with_mines, \
                            visualize_mismatch_with_mines, \
                            visualize_full_trajectory_with_mines_and_scroll, \
                            visualize_plot_rotation_debug
except ImportError:
    print("Error: Could not import 'visualize_sessions_from_file' from 'plot_helper.py'.")
    print("Please ensure 'plot_helper.py' is in the same directory.")
    exit()

PATH = "my_drone_pkg/plots/"

def run_visualization_in_process(file_path, viz_mode):
    """
    Wrapper to run the selected visualization mode.
    """
    filename = os.path.basename(file_path)
    print(f"Opening {viz_mode} for: {filename}")
    
    try:
        if viz_mode == 'pos3d':
            visualize_position_graph_3d(file_path)
        elif viz_mode == 'pos':
            # --- POSITION GRAPH MODE ---
            visualize_position_graph(file_path)
        elif viz_mode == 'mispid':
            # --- POSITION GRAPH MODE ---
            visualize_mismatch_from_file_pid(file_path)
        elif viz_mode == 'pid':
            # --- POSITION GRAPH MODE ---
            visualize_pid_only(file_path)
        elif viz_mode == 'err':
            # Only works for mismatch files
            if "mismatches" in file_path or "mismatch" in filename:
                visualize_error_graph(file_path)
            else:
                print(f"Skipping {filename}: Graphs only supported for mismatch logs.")
        elif viz_mode == 'vel':
            # --- VELOCITY GRAPH MODE ---
            visualize_velocity_graph(file_path)
        elif viz_mode == "path":
            visualize_full_trajectory_from_file(file_path)
        elif viz_mode == "mines":
            # visualize_full_trajectory_with_mines(file_path)
            visualize_full_trajectory_with_mines_and_scroll(file_path)
        elif viz_mode == "mismines":
            visualize_mismatch_with_mines(file_path)
        elif viz_mode == "rl":
            visualize_plot_rotation_debug(file_path)
        else: # viz_mode == '3d'
            # Detect 3D viewer type based on path
            if "mismatches" in file_path or "mismatch" in filename:
                visualize_mismatch_from_file(file_path)
            else:
                visualize_sessions_from_file(file_path)
            
    except Exception as e:
        print(f"Error while visualizing {file_path}: {e}")

def get_user_choice(prompt, options):
    """A helper to get validated user input."""
    while True:
        choice = input(prompt).lower().strip()
        if choice in options:
            return choice
        print(f"Invalid choice. Please select one of: {', '.join(options)}")

def natural_sort_key(s):
    return [int(text) if text.isdigit() else text.lower() for text in re.split('([0-9]+)', s)]

def main():
    print("--- Flight Simulation Visualization ---")
    
    # 1. Get User Configuration
    folder_choice = get_user_choice("Enter mode/directory (maps/runs/mis/err/path/vel/pos/pos3d/mispid/pid/mines/mismines/rl): ", 
                                    ['maps', 'runs', 'mis', 'err', 'path', 'vel', 'pos', 'pos3d', 'mispid', 'pid', 'mines', "mismines", "rl"])
    
    viz_mode = '3d' # Default mode

    if folder_choice == 'err':
        folder_choice = "mismatches"
        viz_mode = 'err' # Graph mode
    elif folder_choice == 'mis':
        folder_choice = "mismatches"
        viz_mode = '3d'  # 3D mode
    elif folder_choice == 'pid':
        folder_choice = "mismatches"
        viz_mode = 'pid'  # 3D mode
    elif folder_choice == 'mispid':
        folder_choice = "mismatches"
        viz_mode = 'mispid'  # 3D mode
    elif folder_choice == 'path':
        folder_choice = 'runs'
        viz_mode = 'path'
    elif folder_choice == 'vel':
        folder_choice = "velocity_mismatches"
        viz_mode = 'vel'
    elif folder_choice == 'pos':
        folder_choice = "position_mismatches"
        viz_mode = 'pos'
    elif folder_choice == 'pos3d':
        folder_choice = "position_mismatches"
        viz_mode = 'pos3d'
    elif folder_choice == 'mines':
        # folder_choice = 'runs'
        folder_choice = 'mismatches'
        viz_mode = "mines"
    elif folder_choice == 'mismines':
        folder_choice = 'mismatches'
        viz_mode = "mismines"
    elif folder_choice == "rl":
        folder_choice = "mismatches"
        viz_mode = "rl"
    root_dir = PATH + folder_choice

    # 2. Scan Mode
    scan_mode = get_user_choice("Scan all subfolders or a specific one? (all/one): ", ['all', 'one'])
    
    # --- FAST PATH ---
    if scan_mode == 'one':
        partial_name = input("Enter the specific folder name to scan: ").strip()
        try:
            if not os.path.exists(root_dir):
                print(f"Error: Root directory '{root_dir}' not found.")
                return
            all_subdirs = [d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))]
        except FileNotFoundError:
            return

        matches = [d for d in all_subdirs if d.startswith(partial_name)]

        if len(matches) == 1:
            specific_folder = matches[0]
            target_path = os.path.join(root_dir, specific_folder)
            print(f"--> Found unique match: '{specific_folder}'")
            
            json_files = glob.glob(os.path.join(target_path, '*.json'))
            if not json_files:
                print("No JSON files found.")
                return

            json_files.sort(key=lambda f: natural_sort_key(os.path.basename(f)))

            for file_path in json_files:
                run_visualization_in_process(file_path, viz_mode) # Pass mode
            
            print("\nDone.")
            return 

        elif len(matches) > 1:
            print(f"Ambiguous input. Matches: {matches}")
            return
        else:
            print(f"No folder found starting with '{partial_name}'.")
            return

    # --- BULK MODE ---
    display_mode = get_user_choice("Display plots simultaneously or one by one? (sim/one): ", ['sim', 'one'])
    
    while True:
        try:
            num_files_str = get_user_choice("Visualize all files or the last N? (all/N): ", ['all', 'n'])
            num_to_keep = -1 
            if num_files_str == 'n':
                num_to_keep = int(input("Enter number (N): "))
            break
        except ValueError: pass

    print(f"\nScanning for JSON files in {root_dir}...")
    search_pattern = os.path.join(root_dir, '**', '*.json')
    all_files = glob.glob(search_pattern, recursive=True)

    if not all_files:
        print("No JSON log files found.")
        return

    files_by_folder = {}
    for f in all_files:
        parent_dir = os.path.dirname(f)
        if parent_dir not in files_by_folder:
            files_by_folder[parent_dir] = []
        files_by_folder[parent_dir].append(f)

    files_to_visualize = []
    for folder, files in files_by_folder.items():
        files.sort(key=os.path.getmtime, reverse=True)
        if num_to_keep == -1:
            files_to_visualize.extend(files)
        else:
            files_to_visualize.extend(files[:num_to_keep])
    
    if not files_to_visualize:
        print("No files matched.")
        return
        
    print(f"\nFound {len(files_to_visualize)} file(s).")

    if display_mode == 'one':
        for file_path in files_to_visualize:
            run_visualization_in_process(file_path, viz_mode)
    
    elif display_mode == 'sim':
        processes = []
        for file_path in files_to_visualize:
            p = multiprocessing.Process(target=run_visualization_in_process, args=(file_path, viz_mode))
            processes.append(p)
            p.start()
        for p in processes:
            p.join()

    print("\nVisualization complete.")

if __name__ == "__main__":
    multiprocessing.freeze_support() 
    main()