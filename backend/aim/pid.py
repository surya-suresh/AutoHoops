"""Yaw feedback shared by the station and AH1 controller."""
import math

from ..ah1.pico.controller import MAX_YAW_DEG


def _finite(x):
    return isinstance(x, (float, int)) and not isinstance(x, bool) and math.isfinite(x)


def _clamp(x, limit):
    return max(-limit, min(limit, x))


def rig_observed(state):
    """Use the current tag yaw and rail observations, even if the CAD fit fails."""
    rig = state.get("rig") or {}
    launcher = state.get("launcher") or {}
    if "marker_yaw_deg" in launcher and "hoop_status" in rig:
        return (rig.get("hoop_status") == "tracked" and launcher.get("status") == "tracked"
                and _finite(launcher.get("marker_yaw_deg")))
    # Legacy recordings have only a joint status and no separate measurements.
    return rig.get("status") == "tracked"


class YawPID:
    """Correct an absolute servo setpoint using timestamped camera feedback."""

    def __init__(self, pid, yaw, tracking=None):
        self.tracking = tracking
        self.kp, self.ki, self.kd = pid["kp"], pid["ki"], pid["kd"]
        self.i_limit, self.tau = pid["integral_limit_deg"], pid["derivative_tau_s"]
        self.limit = min(yaw["limit_deg"], MAX_YAW_DEG)
        self.rate = yaw["rate_deg_s"]
        self.settle_rate = yaw["max_settle_rate_deg_s"]
        self.tolerance = yaw["tolerance_deg"]
        self.dwell = yaw["settle_ms"] / 1000
        self.reset()

    def reset(self):
        self.p = self.i = self.d = self._velocity = 0.
        self.command_rate = 0.
        self._last_t = self._measured = None
        self.command = self.error = None
        self.restart_dwell()

    def restart_dwell(self):
        self._aligned_at = None
        self.settled = False

    def hold(self, measured, t):
        """Keep the setpoint and integral, without banking slew time."""
        self._last_t, self._measured = t, measured
        self._velocity = self.d = self.command_rate = 0.
        self.restart_dwell()

    def _track(self, preview, dt, integrate, stationary):
        """Continuously follow a moving setpoint, including inside tolerance."""
        self.restart_dwell()
        if not dt:
            return self.command
        # Do not catch up a skipped camera frame with a larger jump.
        dt = min(dt, .04)
        accel = self.tracking["accel_deg_s2"]
        tau = self.tracking["smoothing_s"]
        # Correct persistent bias only. Large errors during a reversal are
        # mostly servo delay and should not wind up the integrator.
        # A stationary hoop can leave a larger steady servo calibration bias.
        # Wait for the launcher and command to slow before learning it.
        slow = max(abs(self._velocity), abs(self.command_rate)) <= self.settle_rate
        if integrate and (abs(self.error) < 2 * self.tolerance or (stationary and slow)):
            self.i = _clamp(self.i + self.ki * self.error * dt, self.i_limit)
        distance = _clamp(preview + self.p + self.i + self.d, self.limit) - self.command
        speed = -math.expm1(-dt / tau) * distance / dt
        # Reserve enough distance to brake into the next reversal.
        half_step = .5 * accel * dt
        brake = math.sqrt(2 * accel * abs(distance) + half_step**2) - half_step
        wanted = _clamp(speed, min(self.rate, brake))
        self.command_rate += _clamp(wanted - self.command_rate, accel * dt)
        self.command = _clamp(self.command + self.command_rate * dt, self.limit)
        return self.command

    def step(self, target, measured, t, *, integrate=True, preview=None, stationary=False):
        if not all(_finite(x) for x in (target, measured, t)) or abs(target) > self.limit:
            raise ValueError("Invalid yaw sample or unreachable target")
        self.error = target - measured
        self.p = self.kp * self.error
        if self._last_t is None:
            # Start the outer loop at the observed angle, with no derivative kick.
            self.command = _clamp(measured, self.limit)
            dt = 0.
        else:
            dt = t - self._last_t
            if dt <= 0:
                raise ValueError("Yaw samples must have increasing timestamps")
            velocity = (measured - self._measured) / dt
            self._velocity += (velocity - self._velocity) * dt / (self.tau + dt)
            self.d = -self.kd * self._velocity
        self._last_t, self._measured = t, measured
        if preview is not None:
            if self.tracking is None or not _finite(preview) or abs(preview) > self.limit:
                raise ValueError("Invalid tracking preview")
            return self._track(preview, dt, integrate, stationary)
        self.command_rate = 0.

        # Even a tiny target change resets the Pico's settling clock. Hold the
        # last command in tolerance and keep testing the new measured error.
        if abs(self.error) <= self.tolerance:
            # A delayed servo can pass through the target still moving fast.
            # Require low measured speed throughout the entire dwell.
            if abs(self._velocity) > self.settle_rate:
                self.restart_dwell()
            elif self._aligned_at is None:
                self._aligned_at = t
        else:
            self._aligned_at = None
            candidate = _clamp(self.i + self.ki * self.error * dt, self.i_limit) if integrate else self.i
            requested = target + self.p + candidate + self.d
            step = _clamp(requested - self.command, self.rate * dt)
            self.command = _clamp(self.command + step, self.limit)
            # Integrate only if neither saturation nor slew limits would wind up
            # the controller, or if this update unwinds an existing correction.
            if (requested - self.command) * self.error <= 1e-9:
                self.i = candidate
        self.settled = self._aligned_at is not None and t - self._aligned_at >= self.dwell
        return self.command
