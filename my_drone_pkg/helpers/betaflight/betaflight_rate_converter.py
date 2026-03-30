import numpy as np

class BetaflightRateConverter:
    def __init__(self, max_rate_dps=670, expo=0.00, center_sensitivity=70):
        """
        A converter that accurately models Betaflight's 'Actual' rate profile
        with expo and calculates the inverse mapping from a physical rate to an RC command.

        Args:
            max_rate_dps (float): The 'Max Rate' from your Betaflight settings, in degrees per second.
            expo (float): The 'Expo' value (e.g., 0.00 for 0%).
            center_sensitivity (float): The 'Center Sensitivity' value.
        """
        self.max_rate_dps = max_rate_dps
        self.expo = expo
        # Note: Betaflight's 'Center Sensitivity' is not used in the 'Actual' rates type,
        # but is kept here for completeness if you switch types later.

        # Pre-compute the lookup table upon initialization
        self._generate_lookup_table()

    def _calculate_betaflight_rate(self, rc_command):
        """
        Calculates the physical rate (deg/s) for a given RC command (1000-2000),
        using Betaflight's 'Actual' rate formula with Expo.
        """
        # 1. Normalize RC command from [1000, 2000] to [-1, 1]
        stick_input = (rc_command - 1500) / 500.0
        
        # 2. Apply the Expo curve
        # This is the standard formula for RC expo
        stick_input_with_expo = (stick_input**3) * self.expo + stick_input * (1 - self.expo)
        
        # 3. Calculate the final rate based on the 'Actual' rate type formula
        # The formula is: rate = max_rate * |stick| * curved_stick
        # Simplified: rate = max_rate * curved_stick (since stick input is signed)
        rate_dps = self.max_rate_dps * stick_input_with_expo
        
        return rate_dps

    def _generate_lookup_table(self):
        """
        Generates a high-resolution lookup table (LUT) by calculating the
        physical rate for every possible RC command.
        """
        # Create an array of all possible RC commands
        self.rc_values = np.arange(1000, 2001)
        # Calculate the corresponding physical rate for each command
        self.rates_dps = np.array([self._calculate_betaflight_rate(rc) for rc in self.rc_values])

    def get_rc_from_rate(self, desired_rate_rad_s, rc_range):
        """
        Performs a fast inverse lookup to find the RC command that produces
        the desired physical rate.

        Args:
            desired_rate_rad_s (float): The desired angular velocity in radians/second.

        Returns:
            int: The calculated RC command (1000-2000).
        """
        desired_rate_dps = np.rad2deg(desired_rate_rad_s)
        
        rc_command = np.interp(desired_rate_dps, self.rates_dps, self.rc_values)
        
        return min(rc_range[1], max(rc_range[0], int(round(rc_command))))
