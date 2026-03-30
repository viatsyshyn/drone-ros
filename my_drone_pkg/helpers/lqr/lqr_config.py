MAX_PHYSICAL_RATE_RAD_S = 11.693706  # Corresponds to 670 deg/s

# This is the desired, gentle physical rate for this flight mode
GENTLE_PHYSICAL_RATE_RAD_S = 2.0

# Calculate the scale factor (how many RC points per rad/s)
# The RC stick range from center to max is 500 (1500 to 2000)
RC_SCALE_FACTOR = 500.0 / MAX_PHYSICAL_RATE_RAD_S

# Calculate the RC "throw" needed for the gentle rate
gentle_rc_throw = GENTLE_PHYSICAL_RATE_RAD_S * RC_SCALE_FACTOR

# Calculate the final min and max RC values
GENTLE_RC_MIN = 1500 - gentle_rc_throw  # Approx. 1414
GENTLE_RC_MAX = 1500 + gentle_rc_throw 

lqr_config = {
    "Q": [
        1, 1, 2.0,  # Position: high cost on Z error
        1.0, 1.0, 1.0, 1.0, # Orientation: lower cost, let the controller figure it out
        5, 5, 1.0    # Velocity: medium cost
    ],
    "R": [
        1, 1, 0.05,     # Rates: medium cost for smooth rotation
        0.1                # Thrust: low cost to allow aggressive altitude changes
    ],
    "actuator_limits": {
        "roll_rate": (-GENTLE_PHYSICAL_RATE_RAD_S, GENTLE_PHYSICAL_RATE_RAD_S),
        "pitch_rate": (-GENTLE_PHYSICAL_RATE_RAD_S, GENTLE_PHYSICAL_RATE_RAD_S),
        "yaw_rate": (-GENTLE_PHYSICAL_RATE_RAD_S, GENTLE_PHYSICAL_RATE_RAD_S),    # rad/s
        "thrust": (2.0, 18.0)       # m/s^2 (corresponds to your thrust-to-weight ratio)
    },
}

msp_channel_ranges = {
    # Tell the mixer to map the LQR's output to this precise, calculated RC range.
    "roll": (int(GENTLE_RC_MIN), int(GENTLE_RC_MAX)),
    "pitch": (int(GENTLE_RC_MIN), int(GENTLE_RC_MAX)),
    "yaw": (int(GENTLE_RC_MIN), int(GENTLE_RC_MAX)),
    "throttle": (1000, 2000)
}