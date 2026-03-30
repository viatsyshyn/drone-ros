import logging
from datetime import datetime
from .paths import get_logs_dir

logs_dir = get_logs_dir()

log_filename = logs_dir / f"mission_log_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}.txt"

logging.basicConfig(
    level=logging.INFO,
    format='%(message)s',

    handlers=[
        logging.FileHandler(str(log_filename)),
        logging.StreamHandler()
    ]
)

class CustomLogger:
    def __init__(self, mission_settings, controller_type):
        self.start_seed = mission_settings["seed"]
        self.missions_count = mission_settings["missions_count"]
        self.mission_type = mission_settings["mission_type"]
        self.obstacles_count = mission_settings['obstacles_count']
        self.obstacles_distance = mission_settings['obstacles_distance']
        self.controller_type = controller_type
        self.start_time = datetime.now().isoformat()
    
    def log_mission_initialization(self):
        logging.info("====================================")
        logging.info("       MISSION INITIALIZATION       ")
        logging.info("====================================")
        logging.info(f"Start Time: {self.start_time}")
        logging.info(f"Start Seed: {self.start_seed}")
        logging.info(f"Controller Type: {self.controller_type}")
        logging.info(f"Mission Type: {self.mission_type}")
        logging.info(f"Missions Count: {self.missions_count}")
        if self.obstacles_count > 0:
            logging.info(f"Obstacles Count: {self.obstacles_count}")
            logging.info(f"Obstacles Distance: {self.obstacles_distance}")
        logging.info("------------------------------------")

    def log_current_mission(self, index, seed, success, duration, successes, drone_results=None, mines_enabled=False, mines_found=0, mines_overall=0):
        logging.info(f"========== Mission {index + 1} ==========")
        logging.info(f"Seed: {seed}")
        
        if drone_results and len(drone_results) > 1:
            logging.info("Individual Drone Results:")
            for d_idx, d_res in enumerate(drone_results):
                status_str = "SUCCESS" if d_res else "FAILURE"
                logging.info(f"  > Drone {d_idx}: {status_str}")

        if mines_enabled:
            logging.info(f"Found Mines: {mines_found} out of {mines_overall}")

        logging.info(f"Result: {'SUCCESS' if success else 'FAILURE'}, Time: {duration:.2f}s")
        logging.info(f"Overall Success Rate: {sum(successes)} out of {len(successes)}")
        
    def log_results(self, successes, times):
        logging.info("========== FINAL RESULTS ==========")
        logging.info(f"Successes array: {successes}")
        logging.info(f"Times array: {[f'{t:.2f}s' for t in times]}")
        logging.info(f"Final Success Rate: {sum(successes)}/{len(successes)} ({ (sum(successes)/len(successes))*100 if successes else 0 :.1f}%)")

    def log_lqr_tuning(self, best_cost, best_parameters):
        logging.info("========== LQR TUNING RESULTS ==========")
        logging.info(f"Final Best Cost (F): {best_cost:.4f}")
        logging.info(f"Final Best Parameters: {best_parameters}")

    def log_current_status(self, mission_status):
        logging.info("========== STATUS UPDATE ==========")
        logging.info(f"Timestamp: {datetime.now().strftime('%H:%M:%S.%f')[:-3]}")
        
        for key, value in mission_status.items():
            readable_key = key.replace('_', ' ').title()
            logging.info(f"{readable_key}: {value}")
            
        logging.info("-----------------------------------")
