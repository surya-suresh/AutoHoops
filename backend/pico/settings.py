"""Two DS3218 180° positional servos. Measure both linkages before enabling PWM."""

YAW_PIN = 0
PRESS_PIN = 1
PWM_HZ = 50
YAW_US = None    # pulse widths in microseconds at (-30 degrees, center, +30 degrees)
PRESS_US = None  # pulse widths in microseconds at (rest, preload, full stroke)
# Set True only after verifying that the loaded mechanism can hold this position
# and return directly to rest from every intermediate position without release.
PRELOAD_VERIFIED = False

# Initial estimates from the rev3.3 simulation. Verify on the physical game.
YAW_RATE_DEG_S = 120
DOWN_MS = 400       # rest to full stroke
UP_MS = 200         # full stroke to rest
PRELOAD_DEPTH = 0.60  # normalized fraction of the full downstroke
MAX_HOLD_MS = 4500   # from reaching preload, also bounded by total arm time
