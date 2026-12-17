"""Vision-driven game states and positional servo correction for the red lane."""
import math
import time

from .pico.controller import MAX_AGE_MS, MAX_YAW_DEG


def _finite(x):
    return isinstance(x, (float, int)) and not isinstance(x, bool) and math.isfinite(x)


def _clamp(x, limit):
    return max(-limit, min(limit, x))


def measured_yaw(launcher):
    """Use the independent tag angle. Old replay logs only contain joint yaw."""
    return launcher.get("marker_yaw_deg", launcher.get("yaw_deg"))


def rig_observed(state):
    """Use the current tag yaw and rail observations, even if the CAD fit fails."""
    rig = state.get("rig") or {}
    launcher = state.get("launcher") or {}
    if "marker_yaw_deg" in launcher and "hoop_status" in rig:
        return (rig.get("hoop_status") == "tracked" and launcher.get("status") == "tracked"
                and _finite(launcher.get("marker_yaw_deg")))
    # Legacy recordings have only a joint status and no separate measurements.
    return rig.get("status") == "tracked"


def preload_confirmed(launcher):
    """Require positive visual evidence both before and after a USB ticket wait."""
    angle = launcher.get("lever_deg")
    return (launcher.get("lever") == "press" and launcher.get("preload_observed") is True
            and _finite(angle) and angle > 0 and not launcher.get("preload_exceeded", False))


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


class GameController:
    """One authorization per ball. Peer motion and observed game state are separate."""

    def __init__(self, link, policy, cfg):
        self.link, self.policy = link, policy
        self.pid = YawPID(cfg["pid"], cfg["yaw"], cfg["yaw_tracking"])
        self.prediction = cfg["prediction"]
        self.fsm, self.ball = cfg["fsm"], cfg["ball"]
        self.max_age_ms = min(cfg["communication"]["max_age_ms"], MAX_AGE_MS)
        self.phase, self.fault = "idle", None
        self._now = self._last_t = None
        self.launches = 0
        self.ball_loaded = False
        self._clear_cycle()

    def _clear_cycle(self):
        # Cancelling or resetting a fault clears authorization, not the ball.
        self.game_state = "ball_in" if self.ball_loaded else "waiting_for_ball"
        self._healthy = self._window = False
        self.target = self.preview = None
        self._present = self._empty = self.preload_count = 0
        self._armed_at = self._preload_at = self._hold_at = None
        self._pressed_at = self._released_at = self._launched_at = self._recovery_at = None
        self.pid.reset()

    def get_state(self):
        return dict(game_state=self.game_state, phase=self.phase, fault=self.fault,
                    authorized=self._armed_at is not None, target_deg=self.target,
                    command_deg=self.pid.command, error_deg=self.pid.error,
                    settled=self.pid.settled, window_open=self._window, yaw_rate_deg_s=self.pid._velocity,
                    pid=dict(p=self.pid.p, i=self.pid.i, d=self.pid.d), launches=self.launches,
                    pid_gains=dict(kp=self.pid.kp, ki=self.pid.ki, kd=self.pid.kd),
                    policy=self.prediction["policy"], horizon_s=self.prediction["horizon_s"],
                    preview_deg=self.preview,
                    forecast_source=getattr(self.policy, "source", None) if self.target is not None else None,
                    preload_count=self.preload_count, ball_loaded=self.ball_loaded,
                    present_count=self._present, present_frames=self.ball["present_frames"])

    def request_launch(self):
        """Authorize at most one press. Never queue a request for the next ball."""
        if (self.game_state != "ball_in" or self.phase != "idle" or self.fault
                or not self._present or getattr(self.link, "faulted", False)
                or self._armed_at is not None or not self._healthy or self.target is None):
            return False
        self._armed_at = self._now
        return True

    def reset_fault(self):
        if (not self.fault or not self._healthy or self.phase != "idle"
                or getattr(self.link, "faulted", False)):
            return False
        self.fault = None
        self._clear_cycle()
        return True

    def _stop(self, fault=None):
        self._clear_cycle()
        self.fault = self.fault or fault
        # STOP acknowledges cancellation. A partially depressed lever still
        # has to unwind and park, even when the operator cancelled normally.
        try:
            if getattr(self.link, "faulted", False):
                self.fault = "communication"
            else:
                self.link.stop()
                self.phase = self.link.status()
        except OSError:
            self.fault = "communication"
        if self.fault:
            self.game_state = "fault"
        elif self.phase != "idle":
            self.game_state, self._recovery_at = "recovering", self._now

    def cancel(self):
        if self._armed_at is not None or self._pressed_at is not None:
            self._stop("press_interrupted" if self._pressed_at is not None else None)
        return self.get_state()

    def _lost(self, reason):
        if self._armed_at is not None or self._pressed_at is not None or self._recovery_at is not None:
            self._stop(reason)
            return
        self._healthy = self._window = False
        self._present = self._empty = 0
        self.target = self.preview = None

    def tick(self, now_s):
        """Expire stale observations and motion deadlines even without camera input."""
        if not _finite(now_s) or (self._now is not None and now_s < self._now):
            self._lost("clock")
            return self.get_state()
        self._now = now_s
        try:
            self.link.advance(now_s)
            if (self.phase != "idle" and not getattr(self.link, "faulted", False)
                    and (self.fault or (self._recovery_at is not None and self._launched_at is None))):
                self.phase = self.link.status()
        except OSError:
            self._stop("communication")
        if self._last_t is not None and (now_s - self._last_t) * 1000 > self.max_age_ms:
            self._lost("camera_timeout")
        elif self._armed_at is not None and now_s - self._armed_at >= self.fsm["arm_timeout_s"]:
            self._stop("arm_timeout")
        elif (self.game_state == "preloading"
              and now_s - self._preload_at >= self.fsm["preload_timeout_s"]):
            self._stop("preload_timeout")
        elif self._hold_at is not None and now_s - self._hold_at >= self.fsm["max_hold_s"]:
            self._stop("hold_timeout")
        elif self._pressed_at is not None and now_s - self._pressed_at >= self.fsm["launch_timeout_s"]:
            self._stop("launch_unconfirmed")
        elif self._recovery_at is not None and now_s - self._recovery_at >= self.fsm["recovery_timeout_s"]:
            self._stop("recovery_timeout")
        return self.get_state()

    def _send(self, action, started):
        age = math.ceil((self._now - self._last_t + (time.monotonic() - started)) * 1000)
        if age > self.max_age_ms:
            self._stop("stale")
            return
        try:
            result = self.link.send(action, round(self.pid.command * 100), age)
        except OSError:
            self._stop("communication")
            return
        if action == "PRELOAD" and result == "preloading":
            self.phase = self.game_state = result
            self._preload_at = self._now
        elif action == "TRACK" and (result == "tracking" or result == self.phase == "preloading"):
            self.phase = result
        elif action == "PRESS" and result == "moving":
            # Explicit refusal, safe to re-aim. Never retry an ambiguous ACK.
            self.phase, self.game_state = "tracking", "aiming"
            self.pid.restart_dwell()
        elif action == "PRESS" and result == "pressing":
            self.phase, self.game_state = result, "release"
            self._armed_at = self._hold_at = None
            # A USB ticket exchange can overlap camera reads. Only an event
            # captured after sending PRESS can confirm this particular stroke.
            sent = getattr(self.link, "last_press_sent_s", None)
            self._pressed_at = max(self._now, sent) if _finite(sent) else self._now
            self._empty = 0
        elif action == "KEEP" and result in ("pressing", "returning", "parking", "idle"):
            self.phase = result
        else:
            self._stop("command_rejected")

    def tracking_valid(self, state):
        """Use the same fresh observation gate at decision and USB send time."""
        if not rig_observed(state):
            return False
        check = getattr(self.policy, "hoop_observed", None)
        if check is not None:
            return check(state)
        return (state.get("hoop") or {}).get("observed") is True

    def _forecast(self, state, tracked):
        self.target, self.preview, self._window = None, None, False
        forecast = self.policy if tracked else getattr(self.policy, "coast", None)
        if forecast is not None:
            try:
                plan = forecast(state)
                if plan is not None:
                    yaw, window = plan
                    if _finite(yaw) and abs(yaw) <= self.pid.limit and type(window) is bool:
                        self.target, self._window = yaw, tracked and window
                        preview = getattr(self.policy, "intercept", None)
                        if _finite(preview):
                            self.preview = _clamp(preview, self.pid.limit)
            except Exception:
                self._lost("policy")
                raise

    def _aim(self, launcher, tracked, started):
        """Hold the initial yaw until the Pico and the camera agree on preload."""
        measured, lever = measured_yaw(launcher), launcher["lever"]
        if abs(measured) > self.pid.limit:
            self._stop("yaw_out_of_range")
            return
        if launcher.get("preload_exceeded") is True:
            self._stop("preload_exceeded")
            return
        coasting = (not tracked and self.preview is not None
                    and self.game_state in ("loaded", "aiming", "ready"))
        if (not tracked and not coasting) or not launcher["ball_in_cup"] or self.target is None:
            self._stop("cue_lost")
            return
        if self.game_state == "ball_in":
            if not self._healthy:
                self._stop("cue_lost")
                return
            self.pid.command = measured
            self._send("PRELOAD", started)
            return

        confirmed = preload_confirmed(launcher)
        latest_release = launcher.get("last_release_t_s")
        if lever == "release" or (_finite(latest_release) and latest_release > self._preload_at):
            self._stop("unexpected_release")
            return
        if self.game_state == "preloading":
            self._send("TRACK", started)
            if self.phase != "tracking" or self.fault:
                return
            if self._hold_at is None:
                self._hold_at = self._now
            self.preload_count = self.preload_count + 1 if confirmed else 0
            if self.preload_count >= self.fsm["preload_frames"]:
                self.game_state = "loaded"
            return

        if not confirmed:
            self._stop("preload_lost")
            return
        # Lead the servo during pursuit, then hold the command for both settle
        # clocks. Only measured frames may accrue dwell or integral correction.
        preview = self.preview if coasting or abs(self.target - measured) > self.pid.tolerance else None
        self.pid.step(self.target, measured, self._last_t, preview=preview, integrate=tracked)
        if self.game_state == "ready" and self.pid.settled and self._window:
            self._send("PRESS", started)
        else:
            self.game_state = "ready" if self.pid.settled else "aiming"
            self._send("TRACK", started)

    def _confirm(self, launcher, tracked):
        # The camera can latch the release timestamp while USB blocks. Reject
        # old edges and observations captured before this press was issued.
        t = self._last_t
        release = t if launcher["lever"] == "release" else launcher.get("last_release_t_s")
        if _finite(release) and self._pressed_at < release <= t:
            self._released_at = release
        if not tracked and self._released_at is None:
            self._stop("tracking_lost")
            return
        self._empty = self._empty + 1 if launcher["ball_in_cup"] is False and t > self._pressed_at else 0
        if self._released_at is not None and self._empty >= self.ball["empty_frames"]:
            self.ball_loaded = False
            self.game_state = "launched"
            self._launched_at, self._recovery_at = t, self._now
            self._pressed_at = None
            self.launches += 1

    def _return(self, launcher, tracked, started):
        # Leave launched and recovering visible for at least one sample each.
        # Never carry occupancy evidence from this cycle into the next one.
        if self.game_state == "release":
            self._confirm(launcher, tracked)
        elif self.game_state == "launched":
            self.game_state = "recovering"
        elif (self.phase == "idle" and launcher["lever"] == "rest"
              and (self._launched_at is None or self._last_t - self._launched_at >= self.fsm["cooldown_s"])):
            self._clear_cycle()
        if self.phase != "idle" and (self._launched_at is not None or self._pressed_at is not None):
            self._send("KEEP", started)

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
        measured, present = measured_yaw(launcher), launcher.get("ball_in_cup")
        resting = launcher.get("lever") == "rest"
        tracked = self.tracking_valid(state)
        # At high frame rates the departing ball can overlap the cup on the
        # return edge. Keep that observation, but never count it as empty.
        returning = (self.game_state == "release" and present is None
                     and launcher.get("lever") == "release" and t > self._pressed_at
                     and _finite(launcher.get("lever_deg")))
        if (launcher.get("status") != "tracked" or not _finite(measured)
                or (type(present) is not bool and not returning)
                or launcher.get("lever") not in ("rest", "press", "release")):
            self._lost("launcher_unknown")
            return self.get_state()
        self._healthy = tracked and resting and abs(measured) <= self.pid.limit
        if self.fault:
            return self.get_state()
        if self.game_state in ("release", "launched", "recovering"):
            self._return(launcher, tracked, started)
            return self.get_state()

        # Keep the forecast warm even before an operator authorizes a ball.
        self._forecast(state, tracked)
        if self._armed_at is not None:
            self._aim(launcher, tracked, started)
        else:
            required = self.ball["present_frames"]
            self._present = min(self._present + 1, required) if present and resting else 0
            if self._present == required:
                self.ball_loaded = True
                self.game_state = "ball_in"
        return self.get_state()
