import json

class MinesManager:
    # --- 1. Base Parameters for TM-62 Mine ---
    # Diameter is ~32cm -> Radius = 16cm
    # Height is ~9cm (without fuse) to ~10-12cm (with fuse)
    # Using cm as the unit since we multiply coordinates by 100
    MINE_RADIUS = 16.0 
    MINE_HEIGHT = 10.0 

    @classmethod
    def load_mines(cls, json_path: str):
        """
        Parses the JSON file for mines and returns a list of collision objects.
        
        Args:
            json_path (str): Path to the .json file containing mine positions.
            
        Returns:
            list: A list of tuples, where each tuple is:
                  ([x, y, z_center], radius, height)
                  Units are in centimeters (if input was meters).
        """
        mines_list = []

        try:
            with open(json_path, "r") as f:
                mines_data = json.load(f)

            for name, position in mines_data.items():
                # 1. Parse Coordinates & Convert Units (Meters -> cm)
                pos_x = position[0] * 100
                pos_y = position[1] * 100
                pos_z_base = position[2] * 100

                # 2. Calculate Center Z
                # The input Z is likely the bottom/ground position.
                # We need the center for the cylinder collision definition.
                z_center = pos_z_base + (cls.MINE_HEIGHT / 2)

                # 3. Create Collision Object Tuple
                mines_list.append((
                    [pos_x, pos_y, z_center], 
                    cls.MINE_RADIUS, 
                    cls.MINE_HEIGHT
                ))

        except FileNotFoundError:
            print(f"Error: Mines file not found at {json_path}")
        except Exception as e:
            print(f"Error parsing mines: {e}")

        return mines_list
    
    @classmethod
    def load_mines_with_names(cls, json_path: str):
        """
        Parses the JSON file for mines and returns a list of collision objects.
        
        Args:
            json_path (str): Path to the .json file containing mine positions.
            
        Returns:
            list: A list of tuples, where each tuple is:
                  ([x, y, z_center], radius, height)
                  Units are in centimeters (if input was meters).
        """
        mines_dict = {}

        try:
            with open(json_path, "r") as f:
                mines_data = json.load(f)

            for name, position in mines_data.items():
                # 1. Parse Coordinates & Convert Units (Meters -> cm)
                pos_x = position[0] * 100
                pos_y = position[1] * 100
                pos_z_base = position[2] * 100

                # 2. Calculate Center Z
                # The input Z is likely the bottom/ground position.
                # We need the center for the cylinder collision definition.
                z_center = pos_z_base + (cls.MINE_HEIGHT / 2)

                # 3. Create Collision Object Tuple
                mines_dict[name] = (
                    [pos_x, pos_y, z_center], 
                    cls.MINE_RADIUS, 
                    cls.MINE_HEIGHT
                )

        except FileNotFoundError:
            print(f"Error: Mines file not found at {json_path}")
        except Exception as e:
            print(f"Error parsing mines: {e}")

        return mines_dict