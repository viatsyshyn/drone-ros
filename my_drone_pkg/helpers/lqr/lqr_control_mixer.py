import numpy as np

class ControlMixer:
    def __init__(self, lqr_config, msp_ranges, hover_throttle=1500):
        """
        Initializes the mixer to convert LQR's physical outputs to MSP RC values.

        Args:
            lqr_config (dict): The configuration dictionary used for the LQRController.
            msp_ranges (dict): A dictionary defining the 1000-2000µs range for each RC channel.
            hover_throttle (int): The specific MSP throttle value required for hovering (e.g., 1580).
        """
        self.lqr_limits = lqr_config["actuator_limits"]
        self.msp_ranges = msp_ranges
        self.hover_throttle = hover_throttle
        self.g = 9.81  # Physical hover thrust (gravity in m/s^2)

    def _map_value(self, value, from_min, from_max, to_min, to_max):
        """Linearly maps a value from one range to another, ensuring it's clipped."""
        value = np.clip(value, from_min, from_max)
        
        from_span = from_max - from_min
        to_span = to_max - to_min

        # Avoid division by zero if the input range is zero
        if from_span < 1e-9:
            return to_min
        
        # Calculate the scaled value
        value_scaled = (value - from_min) / from_span
        
        return to_min + (value_scaled * to_span)

    def convert(self, lqr_output):
        """
        Converts a 4-element LQR control vector into an MSP-compatible dictionary.
        """
        roll_rate, pitch_rate, yaw_rate, thrust = lqr_output

        # --- Map Angular Rates ---
        # A positive roll rate from LQR (roll right) maps to a high RC roll value.
        msp_roll = self._map_value(
            roll_rate,
            self.lqr_limits['roll_rate'][0], self.lqr_limits['roll_rate'][1],
            self.msp_ranges['roll'][0], self.msp_ranges['roll'][1]
        )

        msp_pitch = self._map_value(
            pitch_rate,
            self.lqr_limits['pitch_rate'][0], self.lqr_limits['pitch_rate'][1],
            self.msp_ranges['pitch'][0], self.msp_ranges['pitch'][1] # Inverted mapping
        )

        msp_yaw = self._map_value(
            yaw_rate,
            self.lqr_limits['yaw_rate'][0], self.lqr_limits['yaw_rate'][1],
            self.msp_ranges['yaw'][0], self.msp_ranges['yaw'][1]
        )
        
        # --- CORRECTED: Delta-based Mapping for Thrust ---
        thrust_min = self.lqr_limits['thrust'][0]
        thrust_max = self.lqr_limits['thrust'][1]
        throttle_min = self.msp_ranges['throttle'][0]
        throttle_max = self.msp_ranges['throttle'][1]

        # Calculate the physical thrust deviation from what's needed to hover.
        delta_thrust = thrust - self.g

        if delta_thrust >= 0:
            # If thrust is above hover: map the positive physical delta
            # to the positive RC signal delta (above the hover throttle).
            # Physical Range: [0, max_thrust - g] -> RC Range: [0, max_throttle - hover_throttle]
            delta_throttle = self._map_value(
                delta_thrust,
                0, thrust_max - self.g,
                0, throttle_max - self.hover_throttle
            )
        else: # delta_thrust < 0
            # If thrust is below hover: map the negative physical delta
            # to the negative RC signal delta (below the hover throttle).
            # Physical Range: [min_thrust - g, 0] -> RC Range: [min_throttle - hover_throttle, 0]
            delta_throttle = self._map_value(
                delta_thrust,
                thrust_min - self.g, 0,
                throttle_min - self.hover_throttle, 0
            )

        # The final command is the base hover value plus the calculated delta.
        msp_throttle = self.hover_throttle + delta_throttle
        
        # Final safety clip to ensure output is always within the absolute MSP bounds.
        msp_throttle = np.clip(msp_throttle, throttle_min, throttle_max)

        return {
            "roll": int(msp_roll),
            "pitch": int(msp_pitch),
            "yaw": int(msp_yaw),
            "throttle": int(msp_throttle)
        }
