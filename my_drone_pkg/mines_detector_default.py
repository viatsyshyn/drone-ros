import cv2
import numpy as np
import socket
import threading
import time
import json
from collections import defaultdict, deque
from datetime import datetime
from ultralytics import YOLO
import os
import rclpy
from rclpy.node import Node
from std_msgs.msg import String, Bool, Float64
from geometry_msgs.msg import PoseStamped, Point
from nav_msgs.msg import Odometry, Path
from .helpers.plot_file_helper import save_mines_detections_to_file
from .helpers.paths import get_mission_settings_path
import signal

class MinesDetector(Node):
    def __init__(self):
        super().__init__('mines_detector_default')

        self.declare_parameter('img_recv_port', 5005)
        self.declare_parameter('flow_send_ip', "127.0.0.1")
        self.declare_parameter('flow_send_port', 5009)
        self.declare_parameter('model_path', "yolo26n.pt")
        self.declare_parameter('mines_recv_port', 5013)
        self.declare_parameter('mission_settings_path', str(get_mission_settings_path()))

        self.img_recv_port = self.get_parameter("img_recv_port").get_parameter_value().integer_value
        self.flow_send_ip = self.get_parameter('flow_send_ip').get_parameter_value().string_value
        self.flow_send_port = self.get_parameter("flow_send_port").get_parameter_value().integer_value
        self.mission_settings_path = self.get_parameter('mission_settings_path').get_parameter_value().string_value

        # --- Sockets ---
        # 1. Image Receiver
        self.sock_img = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock_img.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock_img.bind(("0.0.0.0", self.img_recv_port))
        self.sock_img.settimeout(1.0)

        self.mines_recv_port = self.get_parameter("mines_recv_port").get_parameter_value().integer_value

        self.sock_mines = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock_mines.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock_mines.bind(("0.0.0.0", self.mines_recv_port))
        self.sock_mines.settimeout(1.0) # Non-blockingish

        # --- State ---
        self.running = False
        self.buffers = defaultdict(dict)
        self.expected_chunks = {}
        self.raw_img = None
        self.img_show = None
        self.prev_raw_img = None
        self.prev_gray = None
        self.mission_start_time = None
        
        # --- Optical Flow Params (Farneback) ---
        self.farneback_params = dict(
            pyr_scale=0.5,
            levels=3,
            winsize=15,
            iterations=3,
            poly_n=5,
            poly_sigma=1.2,
            flags=0
        )
        
        self.lock = threading.Lock()
        self.latest_flow_data = None
        self.flow_bl = None
        self.flow_br = None
        self.flow_c = None

        self.flow_lock = threading.Lock()

        self.prev_img_time = None
        self.current_img_time = None
        self.recording_enabled = False
        self.global_recording_enabled = False
        self.start_time_str = None

        self.flow_debug_data = {}

        self.lk_params = dict(
            winSize  = (21, 21),
            maxLevel = 3,
            criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)
        )

        self.flow_metrics = defaultdict(lambda: {'vx': 0.0, 'vy': 0.0})
        
        self.flow_results = {}

        self.horizon_y = 300
        self.script_dir = os.path.dirname(os.path.abspath(__file__))

        model_path = self.script_dir + f"/trained_models/mine_detector_merged.pt"

        self.model = YOLO(model_path)
        self.detections = []  # Store latest detections [(x1, y1, x2, y2, conf, cls), ...]
        self.detect_lock = threading.Lock()
        self.sleep_time_enabled = True

        self.gt_lock = threading.Lock()
        self.ground_truth_mines = [] # List of dicts from sim

        self.gt_label_enabled = False
        self.clear_video_enabled = False

        self.create_subscription(String, f'/global_mission_command', self.global_cmd_callback, 10)
        self.create_subscription(String, f'/start_time', self.start_time_callback, 10)
        self.create_subscription(Float64, f'/mission_start_time', self.mission_start_time_callback, 10)
        
        with open(self.mission_settings_path, "r") as f:
            self.mission_settings = json.load(f)

        self.current_seed = self.mission_settings["seed"]
        self.mission_type = self.mission_settings["mission_type"]
        self.obstacles_count = self.mission_settings['obstacles_count']
        self.obstacles_distance = self.mission_settings['obstacles_distance']

        self.start()

    def start(self):
        """Starts the image receiving and flow calculation loops."""
        self.running = True
        
        # Thread 1: Receive Images
        t_img = threading.Thread(target=self._receive_images_loop, daemon=True)
        t_img.start()

        t_detect = threading.Thread(target=self._detect_mines_loop, daemon=True)
        t_detect.start()

        t_show = threading.Thread(target=self._show_image, daemon=True)
        t_show.start()

        t_gt = threading.Thread(target=self._receive_mines_gt_loop, daemon=True)
        t_gt.start()

        print(f"[MineDetector] Listening for images on port {self.img_recv_port}")
        print(f"[MineDetector] Sending flow data to {self.flow_send_ip}:{self.flow_send_port}")

    def stop(self):
        self.sock_img.close()
        self.running = False

    def get_latest_flow(self):
        """Returns the most recently received flow packet."""
        with self.lock:
            return self.latest_flow_data

    # --- Loop 1: Receive Images ---
    def _receive_images_loop(self):
        while self.running:
            try:
                data, addr = self.sock_img.recvfrom(65535)
                if len(data) < 4: continue
                
                chunk_idx = int.from_bytes(data[0:2], 'big')
                total_chunks = int.from_bytes(data[2:4], 'big')
                chunk_data = data[4:]

                self.buffers[addr][chunk_idx] = chunk_data
                self.expected_chunks[addr] = total_chunks

                if len(self.buffers[addr]) == total_chunks:
                    full_bytes = b''.join(self.buffers[addr][i] for i in range(total_chunks))
                    nparr = np.frombuffer(full_bytes, np.uint8)
                    decoded = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                    bgr_img = cv2.cvtColor(decoded, cv2.COLOR_RGB2BGR)
                    if bgr_img is not None:
                        self.raw_img = bgr_img # atomic update
                        self.img_show = bgr_img.copy()
                    
                    self.buffers[addr].clear()
            except socket.timeout:
                continue
            except Exception as e:
                print(f"[MineDetector] Image Recv Error: {e}")
    
    def _receive_mines_gt_loop(self):
        """Receives JSON data about visible mines from Isaac Sim."""
        while self.running:
            try:
                data, _ = self.sock_mines.recvfrom(65535)
                decoded_str = data.decode('utf-8')
                gt_data = json.loads(decoded_str)
                
                # Payload format: {"count": N, "mines": [...]}
                mines_list = gt_data.get("mines", [])
                
                with self.gt_lock:
                    self.ground_truth_mines = mines_list
                    
            except socket.timeout:
                continue
            except Exception as e:
                print(f"[GT Error] {e}")
    
    # --- Loop 2: Detection with Kalman Filter (Tracking) ---
    def _detect_mines_loop(self):
        """
        Runs YOLO tracking (ByteTrack with Kalman Filter).
        """
        while self.running:
            if self.sleep_time_enabled:
                time.sleep(12)
                self.sleep_time_enabled = False
            start_time = time.time()
            if self.raw_img is None:
                time.sleep(0.01)
                continue

            img_for_inference = self.raw_img.copy()
            
            results = self.model.track(img_for_inference, verbose=False, conf=0.7, persist=True, tracker=f"{self.script_dir}/track_config/custom_botsort.yaml")

            current_detections = []
            
            for r in results:
                # Перевіряємо, чи є взагалі детекції
                if r.boxes is None: continue

                for box in r.boxes:
                    # Отримуємо координати
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    conf = float(box.conf[0])
                    cls_id = int(box.cls[0])
                    class_name = self.model.names[cls_id]

                    # Отримуємо ID треку (якщо трекер успішно прив'язав об'єкт)
                    # Якщо об'єкт новий і нестійкий, id може бути None
                    track_id = int(box.id[0]) if box.id is not None else -1
                    
                    # Зберігаємо: (coords, conf, class, id)
                    current_detections.append((int(x1), int(y1), int(x2), int(y2), conf, class_name, track_id))

            with self.detect_lock:
                self.detections = current_detections
            
            time.sleep(0.005)

    def _calculate_iou(self, boxA, boxB):
        # box: [x1, y1, x2, y2]
        xA = max(boxA[0], boxB[0])
        yA = max(boxA[1], boxB[1])
        xB = min(boxA[2], boxB[2])
        yB = min(boxA[3], boxB[3])

        interArea = max(0, xB - xA + 1) * max(0, yB - yA + 1)
        
        boxAArea = (boxA[2] - boxA[0] + 1) * (boxA[3] - boxA[1] + 1)
        boxBArea = (boxB[2] - boxB[0] + 1) * (boxB[3] - boxB[1] + 1)

        iou = interArea / float(boxAArea + boxBArea - interArea)
        return iou

    def _show_image(self):
        # Configuration
        TARGET_FPS = 30.0
        FRAME_INTERVAL = 1.0 / TARGET_FPS
        CONFIRMATION_THRESHOLD = 1.0 
        IOU_THRESHOLD = 0.3  # Lower threshold because GT might lag slightly
        
        # --- State Logic ---
        self.track_history = defaultdict(lambda: deque(maxlen=30))
        self.track_start_times = {}       
        self.confirmed_mines_map = {}     # {real_id: pseudo_id}
        
        # New: Track which pseudo_IDs have been verified by Sim
        self.sim_verified_ids = set() 
        self.verified_matches = {}
        
        self.next_pseudo_id = 1

        self.confirmation_times = {}

        self.finish_video = False

        out = None 

        if self.global_recording_enabled:
            now = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            fourcc = cv2.VideoWriter.fourcc(*'mp4v')
            out = cv2.VideoWriter(f"videos_mines/output_{now}.mp4", fourcc, 30.0, (1280, 960))
            if self.clear_video_enabled:
                clear_out = cv2.VideoWriter(f"videos_mines_clear/clear_output_{now}.mp4", fourcc, 30.0, (1280, 960))
        prev_loop_start = time.time()

        while self.mission_start_time is None:
            time.sleep(0.5)
        
        while self.running:
            loop_start = time.time()
            current_time = time.time()

            with self.flow_lock:
                if self.img_show is None:
                    time.sleep(0.005)
                    continue
                img = self.img_show.copy()
                clear_img = self.img_show.copy()

            with self.detect_lock:
                dets_to_draw = self.detections[:] 
            
            with self.gt_lock:
                gt_mines_to_draw = self.ground_truth_mines[:] 

            # --- A. DRAW GROUND TRUTH (Blue) ---
            # We iterate through the full dicts to keep access to 'path' and 'bbox'
            gt_boxes_with_path = []
            for m in gt_mines_to_draw:
                if 'bbox' in m and len(m['bbox']) == 4:
                    gt_boxes_with_path.append(m)
                    dist = m.get('distance', 0)
                    # Draw GT Box
                    bbox = m['bbox']
                    cv2.rectangle(img, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (255, 0, 0), 2)
                    gx1, gy1, gx2, gy2 = bbox
                    
                    # Blue Box for Ground Truth
                    cv2.rectangle(img, (gx1, gy1), (gx2, gy2), (255, 0, 0), 2)
                    
                    # Label
                    if self.gt_label_enabled:
                        label = f"GT: {dist:.1f}m"
                        cv2.putText(img, label, (gx1, gy1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
            # --- B. PROCESS YOLO DETECTIONS ---
            for (x1, y1, x2, y2, conf, class_name, real_id) in dets_to_draw:
                if real_id == -1: continue

                center_x = int((x1 + x2) / 2)
                center_y = int((y1 + y2) / 2)
                self.track_history[real_id].append((center_x, center_y))

                # 1. Confirmation Logic
                if real_id not in self.track_start_times:
                    self.track_start_times[real_id] = current_time
                
                time_visible = current_time - self.track_start_times[real_id]
                is_confirmed = real_id in self.confirmed_mines_map
                
                if not is_confirmed and time_visible >= CONFIRMATION_THRESHOLD:
                    pid = self.next_pseudo_id
                    self.confirmed_mines_map[real_id] = pid
                    
                    elapsed = current_time - self.mission_start_time
                    self.confirmation_times[pid] = round(elapsed, 2)
                    
                    self.next_pseudo_id += 1
                    is_confirmed = True

                # 2. VERIFICATION & DUPLICATE CHECK
                is_sim_verified = False
                is_duplicate = False
                
                if is_confirmed:
                    pseudo_id = self.confirmed_mines_map[real_id]
                    
                    # If already verified, check if we marked it as duplicate before?
                    # Actually, we should re-check matches constantly or keep the 'verified_matches' persistent
                    if pseudo_id in self.sim_verified_ids:
                        is_sim_verified = True
                    else:
                        # Attempt to verify by matching with GT
                        yolo_box = [x1, y1, x2, y2]
                        for gt_mine in gt_boxes_with_path:
                            gt_box = gt_mine['bbox']
                            iou = self._calculate_iou(yolo_box, gt_box)
                            
                            if iou > IOU_THRESHOLD:
                                self.sim_verified_ids.add(pseudo_id)
                                # Store exactly WHICH mine we matched with
                                self.verified_matches[pseudo_id] = gt_mine.get('path', 'unknown')
                                is_sim_verified = True
                                break

                # 3. Visualization
                if is_confirmed:
                    pseudo_id = self.confirmed_mines_map[real_id]
                    
                    if is_sim_verified:
                        # Check if this mine path is claimed by MULTIPLE pseudo_ids
                        matched_path = self.verified_matches.get(pseudo_id)
                        
                        # Count how many pseudo_ids point to this same path
                        claimants = [pid for pid, path in self.verified_matches.items() if path == matched_path]
                        
                        if len(claimants) > 1:
                            color = (0, 0, 255)
                            status_text = f"Mine #{pseudo_id} DOUBLE!"
                        else:
                            color = (0, 255, 0)
                            status_text = f"Mine #{pseudo_id} [TRUE]"
                            
                        cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)
                    else:
                        color = (0, 255, 255) 
                        status_text = f"Mine #{pseudo_id} [?]"
                        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                else:
                    color = (0, 0, 255) # Red/Yellow for unconfirmed

                    remaining = CONFIRMATION_THRESHOLD - time_visible
                    status_text = f"Wait... {remaining:.1f}s"
                    cv2.rectangle(img, (x1, y1), (x2, y2), color, 1)

                (w_text, h_text), _ = cv2.getTextSize(status_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                cv2.rectangle(img, (x1, y1 - 25), (x1 + w_text, y1), color, -1)
                cv2.putText(img, status_text, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

                if len(self.track_history[real_id]) > 1:
                    points = np.array(self.track_history[real_id], dtype=np.int32).reshape((-1, 1, 2))
                    cv2.polylines(img, [points], False, color, 2)

            # --- C. CALCULATE DUPLICATE STATS ---
            # Invert the map: gt_path -> list of pseudo_ids
            path_counts = defaultdict(int)
            for pid, path in self.verified_matches.items():
                path_counts[path] += 1
            
            # Sum up the extras. If a mine has 3 counts, that's 2 duplicates.
            duplicates_count = sum(count - 1 for count in path_counts.values() if count > 1)
            
            total_yolo = self.next_pseudo_id - 1
            total_verified = len(self.sim_verified_ids)
            # True Positives excluding duplicates
            unique_finds = len(path_counts) 

            # --- D. STATS OVERLAY ---
            actual_fps = 1.0 / (current_time - prev_loop_start) if (current_time - prev_loop_start) > 0 else 0
            prev_loop_start = current_time
            elapsed_now = current_time - self.mission_start_time
            timer_text = f"Time: {int(elapsed_now//60):02d}:{int(elapsed_now%60):02d}"
            
            stats_text = (f"{timer_text}\n"
                          f"FPS: {actual_fps:.1f}\n"
                          f"Sim Visible: {len(gt_boxes_with_path)}\n"
                          f"YOLO Confirmed: {total_yolo}\n"
                          f"Verified: {total_verified}\n"
                          f"Doubles: {duplicates_count}")
            
            
            self.overlay_text(img, stats_text)
            # Write & Show
            if self.recording_enabled and out is not None:
                out.write(img)
                if self.clear_video_enabled:
                    clear_out.write(clear_img)
            
            if self.recording_enabled and self.finish_video:
                out.release()
                self.recording_enabled = False
                now = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
                fourcc = cv2.VideoWriter.fourcc(*'mp4v')
                out = cv2.VideoWriter(f"videos_mines/output_{now}.mp4", fourcc, 30.0, (1280, 960))
                self.finish_video = False
                if self.clear_video_enabled:
                    clear_out.release()
                    clear_out = cv2.VideoWriter(f"videos_mines_clear/clear_output_{now}.mp4", fourcc, 30.0, (1280, 960))

            cv2.imshow("Mines Detection", img)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                self.running = False
                break

            # Sleep
            processing_time = time.time() - loop_start
            delay = FRAME_INTERVAL - processing_time
            if delay > 0:
                time.sleep(delay)
        
        if out is not None:
            out.release()
            if self.clear_video_enabled:
                clear_out.release()
        cv2.destroyAllWindows()

    def reset_mission(self):
        self.save_data()
        self.sleep_time_enabled = True
        self.detections = []
        self.track_history = defaultdict(lambda: deque(maxlen=30))
        self.track_start_times = {}       # {real_id: timestamp_first_seen}
        
        self.confirmed_mines_map = {}     # {real_id: pseudo_id (1, 2, 3...)}
        self.next_pseudo_id = 1
        self.sim_verified_ids = set()
        self.verified_matches = {}
        self.mission_start_time = time.time()
        self.confirmation_times = {}

    def save_data(self):
        while self.start_time_str is None:
            self.get_logger().info("Waiting for start time...", throttle_duration_sec=2.0)
            time.sleep(0.5)

        mines_detections_data = {
            "verified_matches": self.verified_matches,
            "confirmation_times": self.confirmation_times
        }

        threading.Thread(target=save_mines_detections_to_file,
                                args=(self.current_seed, self.start_time_str, self.mission_type, self.obstacles_count, self.obstacles_distance, mines_detections_data), 
                                daemon=True).start()
        self.current_seed += 1

    def start_time_callback(self, msg: String):
        self.start_time_str = msg.data
        self.get_logger().info(f"Received start time: {self.start_time_str}", throttle_duration_sec=2.0)

    def global_cmd_callback(self, msg: String):
        if msg.data == "RESET":
            time.sleep(5)
            self.reset_mission()
        elif msg.data == "SHUTDOWN":
            self.get_logger().info("[RX global_mission_command] SHUTDOWN triggered. Terminating node...")
            # Send a Ctrl+C signal to this node's own process to trigger a clean exit
            os.kill(os.getpid(), signal.SIGINT)
    
    def mission_start_time_callback(self, msg: Float64):
        self.get_logger().info(f"Received Episode Start Time: {msg.data}")
        self.mission_start_time = msg.data

    def draw_velocity_lines(self, img, vx, vy, offset_x, offset_y, w, h):
        """Draws horizontal (vx) and vertical (vy) lines representing calculated velocity."""
        center_x = offset_x + w // 2
        center_y = offset_y + h // 2
        
        # Scale: 2 pixels vel -> 30 pixels line (15x scale)
        scale = 15.0
        
        # Horizontal Line (VX) - Blue
        # Represents Tangential flow for corners, Horizontal for center
        end_x = int(center_x + vx * scale)
        cv2.line(img, (center_x, center_y), (end_x, center_y), (255, 0, 0), 2)
        
        # Vertical Line (VY) - Green
        # Represents Radial flow for corners, Vertical for center
        end_y = int(center_y + vy * scale)
        cv2.line(img, (center_x, center_y), (center_x, end_y), (0, 255, 0), 2)
        
        # Draw Center Dot
        # cv2.circle(img, (center_x, center_y), 3, (0, 255, 255), -1)

    @staticmethod
    def overlay_text(img, text, y=20, color=(255, 255, 255), position='topleft'):
        overlay = img.copy()
        lines = text.split("\n")
        h, w, _ = img.shape

        # Text settings
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        thickness = 2
        line_height = 25

        # Calculate total height and max width of the text block
        max_width = 0
        for line in lines:
            (line_width, _), _ = cv2.getTextSize(line, font, font_scale, thickness)
            max_width = max(max_width, line_width)
        block_height = line_height * len(lines)

        # Calculate rectangle coordinates
        if position == 'topright':
            x = w - max_width - 20
        else:
            x = 10
        rect_x1 = x - 5
        rect_y1 = y - 20
        rect_x2 = x + max_width + 5
        rect_y2 = y + block_height - 15

        # Draw semi-transparent rectangle
        cv2.rectangle(overlay, (rect_x1, rect_y1), (rect_x2, rect_y2), (0, 0, 0), -1)
        alpha = 0.5
        cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)

        # Draw the text
        for i, line in enumerate(lines):
            cv2.putText(img, line, (x, y + i * line_height), font, font_scale, color, thickness)

    #endregion


def main(args=None):
    rclpy.init(args=args)
    node = MinesDetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Shutting down Mines Detector...")
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
