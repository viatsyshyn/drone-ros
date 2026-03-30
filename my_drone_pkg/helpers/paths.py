import os
from pathlib import Path


def _package_root() -> Path:
    return Path(__file__).resolve().parents[1]


def get_output_root() -> Path:
    output_dir = os.getenv("MY_DRONE_OUTPUT_DIR")
    if output_dir:
        return Path(output_dir).expanduser().resolve()
    return _package_root()


def get_logs_dir() -> Path:
    logs_dir = get_output_root() / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    return logs_dir


def get_plots_dir() -> Path:
    plots_dir = get_output_root() / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    return plots_dir


def get_sim_config_dir() -> Path:
    config_dir = os.getenv("MY_DRONE_SIM_CONFIG_DIR") or os.getenv("PEGASUS_SIM_CONFIG_DIR")
    if config_dir:
        return Path(config_dir).expanduser().resolve()
    return _package_root() / "config"


def get_obstacles_config_path() -> Path:
    return get_sim_config_dir() / "obstacles_positions.json"


def get_mines_config_path() -> Path:
    return get_sim_config_dir() / "mines_positions.json"


def get_mission_settings_path() -> Path:
    return get_sim_config_dir() / "mission_settings.json"
