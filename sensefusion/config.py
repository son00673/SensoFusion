"""Central configuration: sensors, features, environment states.

Scenario: an assistive awareness system for a deaf / hard-of-hearing user.
Three modalities (camera, microphone, vibration floor/wearable sensor)
observe the room. The system must tell the user what is happening
(door knock, someone speaking, alarm...) even when a sensor fails.
"""

# ---- Modalities and their features -------------------------------------
SENSORS = {
    "camera": ["motion", "people", "brightness"],
    "microphone": ["sound_db", "pitch_hz"],
    "vibration": ["vib_amp", "vib_freq"],
}

SENSOR_NAMES = list(SENSORS.keys())
ALL_FEATURES = [f for feats in SENSORS.values() for f in feats]

# Physical units for display
UNITS = {
    "motion": "0-1", "people": "count", "brightness": "lux/100",
    "sound_db": "dB", "pitch_hz": "Hz",
    "vib_amp": "g", "vib_freq": "Hz",
}

# ---- Environment states ---------------------------------------------------
# For each state: mean and std of every feature (order = ALL_FEATURES).
#                 motion people bright  sound  pitch   vib_amp vib_freq
STATE_PROFILES = {
    "quiet":             ([0.05, 0.0, 3.0,  30.0,   60.0, 0.03,  2.0],
                          [0.03, 0.1, 0.4,   3.0,   20.0, 0.02,  1.0]),
    "person_talking":    ([0.45, 1.2, 3.2,  62.0,  190.0, 0.08,  6.0],
                          [0.12, 0.4, 0.4,   5.0,   35.0, 0.03,  2.0]),
    "door_knock":        ([0.20, 0.3, 3.0,  72.0,  420.0, 0.75, 12.0],
                          [0.08, 0.4, 0.4,   6.0,   70.0, 0.15,  3.0]),
    "alarm":             ([0.35, 0.4, 3.6,  92.0, 3000.0, 0.30, 48.0],
                          [0.10, 0.5, 0.6,   4.0,  250.0, 0.08,  6.0]),
    "appliance_running": ([0.08, 0.1, 3.0,  55.0,  120.0, 0.60, 60.0],
                          [0.04, 0.3, 0.4,   4.0,   25.0, 0.10,  5.0]),
    "person_walking_in": ([0.80, 1.0, 3.4,  45.0,  150.0, 0.25,  3.0],
                          [0.10, 0.3, 0.4,   5.0,   40.0, 0.06,  1.0]),
}

# Real sensors are messier than clean profiles: widen every std so the
# states genuinely overlap (keeps the problem honest and non-trivial).
NOISE_REALISM = 1.6
STATE_PROFILES = {k: (m, [s * NOISE_REALISM for s in sd])
                  for k, (m, sd) in STATE_PROFILES.items()}

STATES = list(STATE_PROFILES.keys())

# What the deaf/HoH user is shown for each state
STATE_ALERTS = {
    "quiet": ("🌙", "All quiet", "info"),
    "person_talking": ("🗣️", "Someone is talking to you", "warn"),
    "door_knock": ("🚪", "Someone is knocking at the door", "warn"),
    "alarm": ("🚨", "ALARM — possible fire / emergency", "danger"),
    "appliance_running": ("🌀", "An appliance is running", "info"),
    "person_walking_in": ("🚶", "Someone walked into the room", "warn"),
}

# Mean duration (in steps) a state lasts in the simulator
STATE_MEAN_DURATION = {
    "quiet": 40, "person_talking": 30, "door_knock": 12,
    "alarm": 25, "appliance_running": 35, "person_walking_in": 12,
}

# Health-monitor parameters
HEALTH_WINDOW = 12          # steps of history per sensor
FREEZE_STEPS = 6            # identical readings in a row => frozen
NOISE_RATIO_LIMIT = 2.5     # rolling volatility / normal volatility
RECAL_WARMUP_STEPS = 10     # steps to ramp trust back after recovery
MC_SAMPLES = 30             # Monte-Carlo samples for uncertainty propagation
RANDOM_SEED = 42
