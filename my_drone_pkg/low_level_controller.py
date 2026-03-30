"""
Low-Level Controller Node for UAV (ROS 2)

Subscribes to desired odometry from the Mid-Level Planner, computes LQR control 
outputs via a background process, and sends MSP RC commands to Betaflight via TCP.
"""
import time
import threading
import numpy as np
from collections import deque
from multiprocessing import Process, Queue

import rclpy
from rclpy.node import Node
from std_msgs.msg import String, Bool, Float32
from nav_msgs.msg import Odometry
import os
import signal

# INFO: Custom Imports (Ensure these are in your package/PYTHONPATH)
from .helpers.betaflight.pymsp import MultiWii
from .helpers.lqr.lqr_config import lqr_config, msp_channel_ranges
from .helpers.lqr.lqr_control_mixer import ControlMixer
from .helpers.lqr.lqr_worker import lqr_worker
from .helpers.betaflight.betaflight_rate_converter import BetaflightRateConverter


class LQRController:
    """Handles background LQR gain calculations to prevent blocking the control loop."""
    def __init__(self, config, cores_index):
        self.Q = np.diag(config["Q"])
        self.R = np.diag(config["R"])
        self.actuator_limits = config["actuator_limits"]
        self.g = 9.81

        self.request_queue = Queue()
        self.result_queue = Queue()

        worker_cores = [cores_index - 1] if cores_index > 0 else []

        self.worker_process = Process(
            target=lqr_worker,
            args=(self.request_queue, self.result_queue, worker_cores),
            daemon=True
        )
        self.worker_process.start()

        self.K = None
        self.K_prev = None
        self.is_calculating = False

    def _linearize_dynamics(self, state_ref, input_ref):
        qw,qx,qy,qz=state_ref[3:7];roll_rate,pitch_rate,yaw_rate=input_ref[0:3];thrust=input_ref[3]
        A=np.zeros((10,10));B=np.zeros((10,4));A[0:3,7:10]=np.eye(3)
        A[3,4]=-0.5*roll_rate;A[3,5]=-0.5*pitch_rate;A[3,6]=-0.5*yaw_rate;A[4,3]=0.5*roll_rate
        A[4,5]=0.5*yaw_rate;A[4,6]=-0.5*pitch_rate;A[5,3]=0.5*pitch_rate;A[5,4]=-0.5*yaw_rate
        A[5,6]=0.5*roll_rate;A[6,3]=0.5*yaw_rate;A[6,4]=0.5*pitch_rate;A[6,5]=-0.5*roll_rate
        A[7,3]=2*thrust*qy;A[7,4]=2*thrust*qz;A[7,5]=2*thrust*qw;A[7,6]=2*thrust*qx;A[8,3]=-2*thrust*qx
        A[8,4]=-2*thrust*qw;A[8,5]=2*thrust*qz;A[8,6]=2*thrust*qy;A[9,4]=-4*thrust*qx;A[9,5]=-4*thrust*qy
        B[3,0]=-0.5*qx;B[3,1]=-0.5*qy;B[3,2]=-0.5*qz;B[4,0]=0.5*qw;B[4,1]=-0.5*qz;B[4,2]=0.5*qy
        B[5,0]=0.5*qz;B[5,1]=0.5*qw;B[5,2]=-0.5*qx;B[6,0]=-0.5*qy;B[6,1]=0.5*qx;B[6,2]=0.5*qw
        B[7,3]=2*(qw*qy+qx*qz);B[8,3]=2*(qy*qz-qw*qx);B[9,3]=1-2*(qx**2+qy**2)
        return A, B

    def update(self, current_state, setpoint_state):
        current_state = np.array(current_state, dtype=float)
        setpoint_state = np.array(setpoint_state, dtype=float)
        u_ref = np.array([0, 0, 0, self.g])

        if not self.result_queue.empty():
            result = self.result_queue.get()
            if 'K' in result:
                self.K = result['K']
                self.K_prev = self.K.copy()
            self.is_calculating = False

        if not self.is_calculating:
            self.is_calculating = True
            A, B = self._linearize_dynamics(current_state, u_ref)
            self.request_queue.put({'A': A, 'B': B, 'Q': self.Q, 'R': self.R})
        
        if self.K_prev is None:
            return u_ref

        self.K = self.K_prev.copy()
        error = current_state - setpoint_state

        if np.dot(current_state[3:7], setpoint_state[3:7]) < 0:
            error[3:7] *= -1

        control_input = u_ref - (self.K @ error)

        control_input[0] = np.clip(control_input[0], self.actuator_limits['roll_rate'][0], self.actuator_limits['roll_rate'][1])
        control_input[1] = np.clip(control_input[1], self.actuator_limits['pitch_rate'][0], self.actuator_limits['pitch_rate'][1])
        control_input[2] = np.clip(control_input[2], self.actuator_limits['yaw_rate'][0], self.actuator_limits['yaw_rate'][1])
        control_input[3] = np.clip(control_input[3], self.actuator_limits['thrust'][0], self.actuator_limits['thrust'][1])
        
        return control_input
    
    def reset(self):
        """
        Resets the LQR controller for a new episode.
        Clears memory of past gains and empties communication queues 
        to prevent stale matrices from bleeding into the next mission.
        """
        self.K = None
        self.K_prev = None
        self.is_calculating = False

        # Flush the request queue
        while not self.request_queue.empty():
            try:
                self.request_queue.get(block=False)
            except Exception:
                pass

        # Flush the result queue
        while not self.result_queue.empty():
            try:
                self.result_queue.get(block=False)
            except Exception:
                pass

    def shutdown(self):
        self.request_queue.put(None)
        self.worker_process.join(timeout=2)
        if self.worker_process.is_alive():
            self.worker_process.terminate()


class LowLevelControllerNode(Node):
    def __init__(self):
        super().__init__('low_level_controller')

        # --- Parameters ---
        self.declare_parameter('drone_id', 'quadrotor')
        self.declare_parameter('tcp_ip', '127.0.0.1')
        self.declare_parameter('tcp_port', 5762)
        self.declare_parameter('core_index', 0)
        
        self.drone_id = self.get_parameter('drone_id').get_parameter_value().string_value
        self.tcp_ip = self.get_parameter('tcp_ip').get_parameter_value().string_value
        self.tcp_port = self.get_parameter('tcp_port').get_parameter_value().integer_value
        core_index = self.get_parameter('core_index').get_parameter_value().integer_value

        # --- Publishers ---
        # NEW: Tell High-Level when we are physically armed and ready
        self.arm_status_pub = self.create_publisher(Bool, f'/{self.drone_id}/arm_status', 10)
        self.yaw_pub = self.create_publisher(Float32, f'/{self.drone_id}/yaw', 10)

        # --- Subscriptions ---
        self.create_subscription(Odometry, f'/{self.drone_id}/odom', self.odom_callback, 10)
        self.create_subscription(Odometry, f'/{self.drone_id}/desired_odom', self.desired_odom_callback, 10)
        self.create_subscription(String, f'/{self.drone_id}/mission_state', self.mission_state_callback, 10)
        self.create_subscription(Bool, f'/{self.drone_id}/arm_cmd', self.arm_cmd_callback, 10)

        # --- State Variables ---
        self.mission = "GROUNDED"
        
        # Arming sequence states
        self.arm_cmd_received = False
        self.is_armed_physically = False
        self.arming_start_time = 0.0
        
        self.current_state = np.zeros(10)
        self.current_state[3] = 1.0 
        self.desired_state = np.zeros(10)
        self.desired_state[3] = 1.0

        # --- MSP Setup ---
        self.msp = MultiWii()
        try:
            self.get_logger().info(f"Connecting to Betaflight at {self.tcp_ip}:{self.tcp_port}...")
            self.msp.connect(self.tcp_ip, self.tcp_port)
            self.get_logger().info("Connected successfully.")
        except Exception as e:
            self.get_logger().error(f"Failed to connect to MSP: {e}")

        self.rc_channels = {
            'roll': 1500, 'pitch': 1500, 'throttle': 1000, 'yaw': 1500,
            'aux1': 1000, 'aux2': 1000, 'aux3': 1000, 'aux4': 1000,
        }

        self.attitude = {'roll': 0.0, 'pitch': 0.0, 'yaw': 0.0}
        self.altitude = {'altitude_cm': 0.0, 'vari': 0.0}

        # --- Controllers Setup ---
        lqr_config_instance = {"horizon": 10, "dt": 0.05, "Q": 1.0, "R": 0.01, "u_limits": (-1.0, 1.0)}
        self.lqr_controller = LQRController(config=lqr_config, cores_index=core_index)
        self.control_mixer = ControlMixer(lqr_config, msp_channel_ranges, hover_throttle=1580)
        self.rate_converter = BetaflightRateConverter()
        self.rotation_enabled = False

        # --- Main Control Loop (50 Hz) ---
        self.timer = self.create_timer(1.0 / 50.0, self.control_loop)
        self.get_logger().info(f"Low-Level Controller started for {self.drone_id}")
        # Listen for global episode restarts
        self.create_subscription(String, '/global_mission_command', self.global_cmd_callback, 10)


    # (Keep your odom_callback, desired_odom_callback, and mission_state_callback exactly the same)
    def odom_callback(self, msg: Odometry):
        self.current_state[0] = msg.pose.pose.position.x
        self.current_state[1] = msg.pose.pose.position.y
        self.current_state[2] = msg.pose.pose.position.z
        qw, qx, qy, qz = msg.pose.pose.orientation.w, msg.pose.pose.orientation.x, msg.pose.pose.orientation.y, msg.pose.pose.orientation.z
        if qw > 0: qw, qx, qy, qz = -qw, -qx, -qy, -qz
        self.current_state[3], self.current_state[4], self.current_state[5], self.current_state[6] = qw, qx, qy, qz
        self.current_state[7], self.current_state[8], self.current_state[9] = msg.twist.twist.linear.x, msg.twist.twist.linear.y, msg.twist.twist.linear.z

    def desired_odom_callback(self, msg: Odometry):
        self.desired_state[0] = msg.pose.pose.position.x
        self.desired_state[1] = msg.pose.pose.position.y
        self.desired_state[2] = msg.pose.pose.position.z
        qw, qx, qy, qz = msg.pose.pose.orientation.w, msg.pose.pose.orientation.x, msg.pose.pose.orientation.y, msg.pose.pose.orientation.z
        if qw > 0: qw, qx, qy, qz = -qw, -qx, -qy, -qz
        self.desired_state[3], self.desired_state[4], self.desired_state[5], self.desired_state[6] = qw, qx, qy, qz
        self.desired_state[7], self.desired_state[8], self.desired_state[9] = msg.twist.twist.linear.x, msg.twist.twist.linear.y, msg.twist.twist.linear.z

    def mission_state_callback(self, msg: String):
        if self.mission != msg.data:
            self.get_logger().info(f"[RX mission_state] {msg.data}")
            self.mission = msg.data

    def arm_cmd_callback(self, msg: Bool):
        if self.arm_cmd_received != msg.data:
            self.get_logger().info(f"[RX arm_cmd] {msg.data}")
            self.arm_cmd_received = msg.data

    def update_attitude(self):
        """Requests and updates the drone's attitude from the FC."""
        response = self.msp.getAttitude()
        if response:
            roll, pitch, yaw = response["angx"], response["angy"], response["heading"]
            self.attitude['roll'] = roll
            self.attitude['pitch'] = pitch
            self.attitude['yaw'] = yaw
            return True
        return False

    def update_altitude(self):
        """Requests and updates the drone's altitude from the FC."""
        response = self.msp.getAltitude()
        if response:
            self.altitude['altitude_cm'] = response["altitude"]
            self.altitude['vari'] = response['vari']
            return True
        return False

    def set_rc_channels(self):
        """Sends the current RC channel values to the FC."""
        self.msp.setRC(self.rc_channels)

    # --- Control Loop ---
    def control_loop(self):
        attitude_ok = self.update_attitude()
        altitude_ok = self.update_altitude()
        optimal_control_input = None

        if not (attitude_ok and altitude_ok):
            self.get_logger().info("Failed to get state data. Skipping cycle.")
            return
        # 1. Handle Non-Blocking Arming Sequence
        if self.arm_cmd_received and not self.is_armed_physically:
            if self.arming_start_time == 0.0:
                self.arming_start_time = time.time()
                self.get_logger().info("Executing 1.5s arming sequence...")

            self.rc_channels['aux1'] = 2000
            self.rc_channels['aux2'] = 2000
            self.rc_channels['throttle'] = 1000
            self.msp.setRC(self.rc_channels)

            if time.time() - self.arming_start_time > 1.5:
                self.is_armed_physically = True
                self.get_logger().info("Arming sequence complete. Motors spinning.")
            return
        elif not self.arm_cmd_received:
            self.is_armed_physically = False
            self.arming_start_time = 0.0
            self.rc_channels['aux1'] = 1000
            self.rc_channels['throttle'] = 1000
            self.msp.setRC(self.rc_channels)
            
            status_msg = Bool(); status_msg.data = False
            self.arm_status_pub.publish(status_msg)
            return

        # Publish that we are armed and ready
        status_msg = Bool(); status_msg.data = True
        self.arm_status_pub.publish(status_msg)

        yaw_msg = Float32()
        yaw_msg.data = float(self.attitude['yaw'])

        # 2. Compute LQR Control Output
        if self.mission == "TAKEOFF":
            self.rc_channels['aux2'] = 2000
            self.rc_channels['throttle'] = 1700
            
        elif self.mission not in ["LANDING", "GROUNDED"]:
            self.rc_channels['aux2'] = 1000
            if self.rotation_enabled:
                self.rc_channels["aux2"] = 2000

            optimal_control_input = self.lqr_controller.update(self.current_state, self.desired_state)
            rc_values = self.control_mixer.convert(optimal_control_input)                
            
            if not self.rotation_enabled:
                self.rc_channels['roll'] = self.rate_converter.get_rc_from_rate(optimal_control_input[0], msp_channel_ranges["roll"])
                self.rc_channels['pitch'] = self.rate_converter.get_rc_from_rate(optimal_control_input[1], msp_channel_ranges["pitch"])
            else:
                self.rc_channels['roll'] = 1500
                self.rc_channels['pitch'] = 1500

            self.rc_channels['yaw'] = self.rate_converter.get_rc_from_rate(-optimal_control_input[2], msp_channel_ranges["yaw"])
            self.rc_channels['throttle'] = rc_values['throttle']

        # 3. Send commands to Betaflight
        self.msp.setRC(self.rc_channels)

    def global_cmd_callback(self, msg: String):
        if msg.data == "RESET":
            self.get_logger().info("[RX global_mission_command] RESET triggered. Resetting Low-Level Controller.")
            self.mission = "GROUNDED"
            self.armed = False
            self.arm_cmd_received = False
            self.is_armed_physically = False
            self.arming_start_time = 0.0
            
            self.msp.setRC(self.rc_channels)
            
            status_msg = Bool()
            status_msg.data = False
            self.arm_status_pub.publish(status_msg)

            self.rc_channels = {
                'roll': 1500, 'pitch': 1500, 'throttle': 1000, 'yaw': 1500,
                'aux1': 1000, 'aux2': 1000, 'aux3': 1000, 'aux4': 1000,
            }
                
            self.lqr_controller.reset()
        elif msg.data == "SHUTDOWN":
            self.get_logger().info("[RX global_mission_command] SHUTDOWN triggered. Terminating node...")
            os.kill(os.getpid(), signal.SIGINT)

def main(args=None):
    rclpy.init(args=args)
    node = LowLevelControllerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Shutting down Low-Level Controller...")
    finally:
        node.rc_channels['aux1'] = 1000
        node.rc_channels['throttle'] = 1000
        node.msp.setRC(node.rc_channels)
        node.msp.disconnect()
        node.lqr_controller.shutdown()
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()