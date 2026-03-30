import json
import math

class ObstacleManager:
    # --- 1. Base Parameters (Scale 1, 1, 1) ---
    BASE_BOTTOM_RADIUS = (0.0915 + 0.02) * 2 * 100
    BASE_BOTTOM_HEIGHT = 3.11 * 100
    
    BASE_TOP_RADIUS = (1.785 + 0.215) * 100
    BASE_TOP_HEIGHT = 3.33 * 100
    # --- 2. Scale Definitions ---
    SCALE_TYPES = {
        "bush":    (0.7, 0.6),
        "small":   (0.8, 0.65),
        "medium":  (0.9, 0.8),
        "default": (1.0, 1.0),
        "large":   (1.3, 1.2),
        "giant":   (1.5, 1.4)
    }

    @classmethod
    def load_obstacles(cls, json_path: str):
        """
        Parses the JSON file and returns a list of collision objects.
        Returns: list of tuples ([x, y, z], radius, height)
        """
        obstacles_list = []

        try:
            with open(json_path, "r") as f:
                obstacle_positions = json.load(f)

            for name, position in obstacle_positions.items():
                # 1. Identify Type and Scale
                scale_xy, scale_z = cls._get_scale_from_name(name)
                is_bush = "bush" in name.lower()

                # 2. Calculate Dimensions based on scale
                bottom_r = cls.BASE_BOTTOM_RADIUS * scale_xy
                bottom_h = cls.BASE_BOTTOM_HEIGHT * scale_z
                
                top_r = cls.BASE_TOP_RADIUS * scale_xy
                top_h = cls.BASE_TOP_HEIGHT * scale_z

                # 3. Calculate Base Position
                pos_x = position[0] * 100
                pos_y = position[1] * 100
                pos_z_base = position[2] * 100

                # --- Cylinder 1: The Trunk (Bottom) ---
                # Only add the trunk if it is NOT a bush
                if not is_bush:
                    z_center_bottom = pos_z_base + (bottom_h / 2)
                    obstacles_list.append((
                        [pos_x, pos_y, z_center_bottom], 
                        bottom_r, 
                        bottom_h
                    ))

                # --- Cylinder 2: The Canopy (Top) ---
                z_offset = bottom_h

                z_center_top = pos_z_base + z_offset + (top_h / 2)

                obstacles_list.append((
                    [pos_x, pos_y, z_center_top], 
                    top_r, 
                    top_h
                ))
                

        except FileNotFoundError:
            print(f"Error: Obstacle file not found at {json_path}")
        except Exception as e:
            print(f"Error parsing obstacles: {e}")

        return obstacles_list
    
    @classmethod
    def load_obstacles_without_leaves(cls, json_path: str):
        """
        Parses the JSON file and returns a list of collision objects.
        Returns: list of tuples ([x, y, z], radius, height)
        """
        obstacles_list = []

        try:
            with open(json_path, "r") as f:
                obstacle_positions = json.load(f)

            for name, position in obstacle_positions.items():
                # 1. Identify Type and Scale
                scale_xy, scale_z = cls._get_scale_from_name(name)

                # 2. Calculate Dimensions based on scale
                bottom_r = cls.BASE_BOTTOM_RADIUS * scale_xy
                bottom_h = cls.BASE_BOTTOM_HEIGHT * scale_z
                
                # 3. Calculate Base Position
                pos_x = position[0] * 100
                pos_y = position[1] * 100
                pos_z_base = position[2] * 100

                z_center_bottom = pos_z_base + (bottom_h / 2)
                obstacles_list.append((
                    [pos_x, pos_y, z_center_bottom], 
                    bottom_r, 
                    bottom_h
                ))

        except FileNotFoundError:
            print(f"Error: Obstacle file not found at {json_path}")
        except Exception as e:
            print(f"Error parsing obstacles: {e}")

        return obstacles_list

    @classmethod
    def _get_scale_from_name(cls, name: str):
        """
        Extracts the scale factors based on the obstacle string key.
        """
        name_lower = name.lower()
        for key, scales in cls.SCALE_TYPES.items():
            if key in name_lower:
                return scales
        return cls.SCALE_TYPES["default"]