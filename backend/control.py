"""Vision-driven game states and positional servo correction for the red lane."""
import math
import time

from .pico.controller import MAX_AGE_MS, MAX_YAW_DEG


def _finite(x):
    return isinstance(x, (float, int)) and not isinstance(x, bool) and math.isfinite(x)


def _clamp(x, limit):
    return max(-limit, min(limit, x))


class YawPID:
    """Correct an absolute servo setpoint using timestamped camera feedback."""

    def __init__(self, pid, yaw):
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
        self._last_t = self._measured = None
        self.command = self.error = None
        self.restart_dwell()

    def restart_dwell(self):
        self._aligned_at = None
        self.settled = False

    def step(self, target, measured, t):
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
            candidate = _clamp(self.i + self.ki * self.error * dt, self.i_limit)
            requested = target + self.p + candidate + self.d
            step = _clamp(requested - self.command, self.rate * dt)
            self.command = _clamp(self.command + step, self.limit)
            # Integrate only if neither saturation nor slew limits would wind up
            # the controller, or if this update unwinds an existing correction.
            if (requested - self.command) * self.error <= 1e-9:
                self.i = candidate
        self.settled = self._aligned_at is not None and t - self._aligned_at >= self.dwell
        return self.command


class GameController:
    """Single-owner game controller. A press ACK starts motion, never a score."""

    def __init__(self, link, policy, cfg):
        self.link, self.policy = link, policy
        self.pid = YawPID(cfg["pid"], cfg["yaw"])
        self.fsm, self.ball = cfg["fsm"], cfg["ball"]
        self.max_age_ms = min(cfg["communication"]["max_age_ms"], MAX_AGE_MS)
        self.game_state, self.phase = "waiting_for_ball", "idle"
        self.fault = self.target = None
        self.launches = self._present = self._empty = 0
        self._now = self._last_t = self._last_present = None
        self._armed_at = self._pressed_at = None
        self._released_at = self._launched_at = None
        self._healthy = self._window = self._recovering = False

    def get_state(self):
        return dict(game_state=self.game_state, phase=self.phase, fault=self.fault,
                    authorized=self._armed_at is not None, target_deg=self.target,
                    command_deg=self.pid.command, error_deg=self.pid.error,
                    settled=self.pid.settled, window_open=self._window, yaw_rate_deg_s=self.pid._velocity,
                    pid=dict(p=self.pid.p, i=self.pid.i, d=self.pid.d), launches=self.launches)

    def request_launch(self):
        """Authorize at most one press. Never queue a request for the next ball."""
        if (self.game_state != "ball_in" or self.phase != "idle" or self.fault or self._recovering
                or self._present < self.ball["present_frames"] or getattr(self.link, "faulted", False)
                or self._armed_at is not None or not self._healthy or self.target is None):
            return False
        self._armed_at = self._now
        return True

    def reset_fault(self):
        if (not self.fault or not self._healthy or self._recovering or self.phase != "idle"
                or getattr(self.link, "faulted", False)):
            return False
        self.fault = None
        return True

    def _stop(self, fault=None):
        self.fault = self.fault or fault
        self._armed_at = self._pressed_at = self._released_at = self._launched_at = None
        self._present = self._empty = 0
        self._healthy = self._window = False
        self.game_state, self.target = "waiting_for_ball", None
        self.pid.reset()
        # STOP acknowledges cancellation, not completion of a return stroke.
        self._recovering = True
        try:
            if not getattr(self.link, "faulted", False):
                self.link.stop()
                self.phase = self.link.status()
                self._recovering = self.phase != "idle"
        except OSError:
            self.fault = "communication"

    def cancel(self):
        if self._armed_at is not None or self._pressed_at is not None:
            self._stop("press_interrupted" if self._pressed_at is not None else None)
        return self.get_state()

    def _lost(self, reason):
        if self._armed_at is not None or self._pressed_at is not None:
            self._stop(reason)
        else:
            self._healthy = self._window = False
            self._present = self._empty = 0
            self.target = None
            if (reason != "launcher_unknown" or self._last_present is None
                    or (self._now - self._last_present) * 1000 > self.max_age_ms):
                self.game_state = "waiting_for_ball"

    def tick(self, now_s):
        """Advance the link and expire old cues even when no images arrive."""
        if not _finite(now_s) or (self._now is not None and now_s < self._now):
            self._lost("clock")
            return self.get_state()
        self._now = now_s
        try:
            self.link.advance(now_s)
            if self._recovering and not getattr(self.link, "faulted", False):
                self.phase = self.link.status()
                self._recovering = self.phase != "idle"
        except OSError:
            self._stop("communication")
        if self._last_t is not None and (now_s - self._last_t) * 1000 > self.max_age_ms:
            self._lost("camera_timeout")
        elif self._armed_at is not None and now_s - self._armed_at >= self.fsm["arm_timeout_s"]:
            self._stop("arm_timeout")
        elif (self._pressed_at is not None and self._launched_at is None
              and now_s - self._pressed_at >= self.fsm["launch_timeout_s"]):
            self._stop("launch_unconfirmed")
        return self.get_state()

    def _send(self, action, started):
        elapsed = time.monotonic() - started
        age = math.ceil((self._now - self._last_t + elapsed) * 1000)
        if age > self.max_age_ms:
            self._stop("stale")
            return
        try:
            result = self.link.send(action, round(self.pid.command * 100), age)
        except OSError:
            self._stop("communication")
            return
        if action == "PRESS" and result == "moving":
            # This is an explicit negative acknowledgement. Recheck on new
            # observations only. An ambiguous or lost ACK must never be retried.
            self.phase = "tracking"
            self.game_state = "ball_in"
            self.pid.restart_dwell()
        elif action == "PRESS" and result == "pressing":
            self.phase, self._armed_at, self._pressed_at = result, None, self._now
            self._present = self._empty = 0
        elif action in ("ARM", "TRACK") and result == "tracking":
            self.phase = result
        elif action == "KEEP" and result in ("pressing", "returning", "parking", "idle"):
            self.phase = result
        else:
            self._stop("command_rejected")

    def _confirm(self, launcher, tracked, started):
        # A release is a one-frame edge. Vision also latches its capture time
        # for consumers that skipped that exact frame during a USB exchange.
        t = self._last_t
        release = t if launcher.get("lever") == "release" else launcher.get("last_release_t_s")
        if _finite(release) and self._pressed_at < release <= t:
            self._released_at = release
        if not tracked and self._released_at is None:
            self._stop("tracking_lost")
            return
        if self._launched_at is None and self._released_at is not None and self._empty >= self.ball["empty_frames"]:
            self.game_state, self._launched_at = "launched", t
            self.launches += 1
        if self.phase != "idle":
            self._send("KEEP", started)
        # Confirmed departure stays latched if the next ball arrives during
        # return. Observe that new ball afresh only after parking.
        if (self._launched_at is not None and self.phase == "idle"
                and t - self._launched_at >= self.fsm["cooldown_s"] and launcher.get("lever") == "rest"):
            self.game_state = "waiting_for_ball"
            self._pressed_at = self._released_at = self._launched_at = None
            self._present = self._empty = 0
            self.target, self._window = None, False
            self.pid.reset()

    def update(self, state, now_s):
        """Consume a new schema-2 camera record. Times share one monotonic clock."""
        started = time.monotonic()
        self.tick(now_s)
        t = state.get("t_s")
        if (now_s != self._now or state.get("schema") != 2 or not _finite(t)
                or not 0 <= (now_s - t) * 1000 <= self.max_age_ms
                or (self._last_t is not None and t <= self._last_t)):
            self._lost("invalid_frame")
            return self.get_state()
        self._last_t = t
        launcher = state.get("launcher") or {}
        measured, present = launcher.get("yaw_deg"), launcher.get("ball_in_cup")
        resting = launcher.get("lever") == "rest"
        tracked = ((state.get("rig") or {}).get("status") == "tracked"
                   and (state.get("hoop") or {}).get("observed") is True)
        if (launcher.get("status") != "tracked" or not _finite(measured)
                or type(present) is not bool or launcher.get("lever") not in ("rest", "press", "release")):
            self._lost("launcher_unknown")
            return self.get_state()
        self._healthy = tracked and resting
        self._present = self._present + 1 if present and resting else 0
        self._empty = 0 if present or (self._pressed_at is not None and t <= self._pressed_at) else self._empty + 1
        if self._pressed_at is not None:
            self._confirm(launcher, tracked, started)
            return self.get_state()

        # A single bad reading inhibits actuation immediately. The displayed
        # occupancy changes only after consecutive matching camera samples.
        if self._present >= self.ball["present_frames"]:
            self.game_state, self._last_present = "ball_in", t
        elif self._empty >= self.ball["empty_frames"]:
            self.game_state = "waiting_for_ball"

        # Keep the moving-hoop estimator warm even while waiting for the ball.
        self.target, self._window = None, False
        if tracked:
            try:
                plan = self.policy(state)
                if plan is not None:
                    yaw, window = plan
                    if _finite(yaw) and abs(yaw) <= self.pid.limit and type(window) is bool:
                        self.target, self._window = yaw, window
            except Exception:
                self._lost("policy")
                raise
        if self._armed_at is not None:
            if not self._healthy or not present or self.target is None:
                self._stop("cue_lost")
            else:
                self.pid.step(self.target, measured, t)
                if self.phase == "idle":
                    self._send("ARM", started)
                elif self.pid.settled and self._window:
                    self.game_state = "loaded"
                    self._send("PRESS", started)
                else:
                    self._send("TRACK", started)
        return self.get_state()
