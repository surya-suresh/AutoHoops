"""Example GPIO assignments. Fill in the two device-specific calibrations."""

YAW_PIN = 2
PRESS_PIN = 4
PWM_HZ = 50
YAW_US = None    # pulse widths in microseconds at (-30 degrees, center, +30 degrees)
PRESS_US = None  # pulse widths in microseconds at (lever up, lever down)

# Initial estimates from the rev3.3 simulation. Verify on the physical game.
YAW_RATE_DEG_S = 120
DOWN_MS = 400
UP_MS = 200
