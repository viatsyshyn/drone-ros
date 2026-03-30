export LD_LIBRARY_PATH=""
export MY_DRONE_SIM_CONFIG_DIR=""
source /opt/ros/humble/setup.bash
cd ~/ros2_ws
source install/setup.bash
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6
colcon build --symlink-install

cleanup() {
    echo ""
    echo "[SYSTEM] Ctrl+C detected. Terminating all ROS 2 Python processes..."
    killall -9 /home/geekscode/miniconda3/bin/python
    echo "[SYSTEM] Clean shutdown complete."
    exit 0
}

trap cleanup SIGINT

ros2 launch my_drone_pkg drone_mission.launch.py use_multi:=false drone_id:=quadrotor use_rl:=false &
# ros2 launch my_drone_pkg drone_mission.launch.py use_multi:=true &

wait

