"""Vision strategy boundary and Pico links for the tabletop basketball game."""
import math
from pathlib import Path
import time

from .pico.controller import Controller, Protocol, MAX_AGE_MS, MAX_YAW_DEG


def forecast_x(state, horizon_s):
    pred = state.get("prediction")
    if (not pred or not state["hoop"].get("velocity_ready")
            or abs(pred["target_t_s"] - state["t_s"] - horizon_s) > 0.01
            or not math.isfinite(pred["target_t_s"]) or not math.isfinite(pred["x_px"])):
        return None
    return pred["x_px"]


class PixelPolicy:
    """Use a signed pixel calibration measured with this camera and cup."""

    def __init__(self, center_px, px_per_degree, horizon_s=.706):
        if not (math.isfinite(px_per_degree) and px_per_degree and math.isfinite(center_px)
                and 0 < horizon_s <= 1):
            raise ValueError("Invalid pixel calibration or horizon")
        self.center = center_px
        self.scale = px_per_degree
        self.horizon = horizon_s

    def __call__(self, state):
        x = forecast_x(state, self.horizon)
        return None if x is None else ((x - self.center) / self.scale, True)


class RailPolicy:
    """Convert a forecast displacement to yaw using the observed rail geometry."""

    def __init__(self, camera, horizon_s=.706):
        import numpy as np
        self.K = np.asarray(camera["matrix"], float)
        self.dist = np.asarray(camera["distortion"], float)
        if self.K.shape != (3, 3) or not 0 < horizon_s <= 1:
            raise ValueError("Check lens calibration and forecast horizon")
        self.horizon = horizon_s

    def __call__(self, state):
        import cv2
        import numpy as np
        x = forecast_x(state, self.horizon)
        rig = state.get("rig")
        if x is None or not rig or rig.get("status") != "tracked":
            return None
        base = np.asarray(rig.get("T_camera_base"), float)
        rim = np.asarray(rig.get("T_base_rim"), float)
        if any(t.shape != (4, 4) or not np.isfinite(t).all() for t in (base, rim)):
            return None
        # Local image scale along the rail, including perspective and lens distortion.
        q = (base @ rim)[:3, 3]
        points = np.array([q - .01 * base[:3, 1], q + .01 * base[:3, 1]])
        if np.min(points[:, 2]) <= 0 or rim[0, 3] >= 0:
            return None
        pixels = cv2.projectPoints(points, np.zeros(3), np.zeros(3), self.K, self.dist)[0]
        dx = float(pixels[1, 0, 0] - pixels[0, 0, 0])
        if abs(dx) < 3:  # too little horizontal motion to invert reliably
            return None
        lateral = rim[1, 3] + (x - state["hoop"]["x_px"]) * .02 / dx
        if abs(lateral) > .044:
            return 0., False
        return math.degrees(math.atan2(-lateral, -rim[0, 3])), True


class CamPolicy:
    """Estimate the phase of the measured cam from recent board observations."""

    def __init__(self, horizon_s=.706):
        import numpy as np
        csv = Path(__file__).resolve().parents[1] / "autohoops-sim/configs/hoop/cycle.csv"
        self.times, self.offsets = np.loadtxt(csv, delimiter=",", skiprows=1).T
        self.phases = np.arange(0, self.times[-1], .004)
        self.samples = []
        self.horizon = horizon_s

    def __call__(self, state):
        import numpy as np
        rig = state.get("rig") or {}
        if rig.get("status") != "tracked" or rig.get("hoop_offset_m") is None:
            return None
        t = state["t_s"]
        self.samples = [(a, y) for a, y in self.samples if 0 < t - a < 1.8]
        self.samples.append((t, rig["hoop_offset_m"]))
        if len(self.samples) < 8 or t - self.samples[0][0] < .4:
            return 0., False
        ts, y = np.array(self.samples).T

        def offset(times):
            return np.interp(times % self.times[-1], self.times, self.offsets)

        predicted = offset(self.phases[:, None] + (ts - t))
        rms = np.sqrt(np.mean((predicted - y) ** 2, axis=1))
        if rms.min() > .004:
            return 0., False
        # Withhold presses if plausible phases disagree at crossing time.
        future = offset(self.phases[rms <= rms.min() + .001] + self.horizon)
        yaw = math.degrees(math.atan2(-np.median(future), -rig["T_base_rim"][0][3]))
        return yaw, bool(np.ptp(future) < .008)


class VisionController:
    """A policy returns (desired degrees, request a press) or None to cancel."""

    def __init__(self, link, policy):
        self.link = link
        self.policy = policy
        self.phase = "idle"
        self.last_t = None
        self.target = None

    def arm(self):
        if self.phase != "idle":
            return False
        self.phase = "pending"
        return True

    def stop(self):
        self.phase = "idle"
        self.target = None
        self.link.stop()
        return self.phase

    def update(self, state, now_s):
        """now_s and the camera timestamp must share a monotonic clock."""
        started = time.monotonic()
        try:
            self.link.advance(now_s)
            if self.phase == "idle":
                return self.phase
            t = state["t_s"]
            age = now_s - t
            launcher = state.get("launcher") or {}
            hoop = state.get("hoop") or {}
            if (state.get("schema") != 2 or not 0 <= age * 1000 <= MAX_AGE_MS
                    or (self.last_t is not None and t <= self.last_t)
                    or launcher.get("status") != "tracked" or hoop.get("observed") is not True
                    or (state.get("rig") or {}).get("status") != "tracked"
                    or not math.isfinite(launcher["yaw_deg"])):
                return self.stop()
            self.last_t = t
            if self.phase in ("pressing", "returning", "parking"):
                # The cup normally empties during the downstroke.
                action = "KEEP"
            else:
                if launcher.get("ball_in_cup") is not True or launcher.get("lever") != "rest":
                    return self.stop()
                plan = self.policy(state)
                if plan is None:
                    return self.stop()
                yaw, press = plan
                if not abs(yaw) <= MAX_YAW_DEG or type(press) is not bool:
                    return self.stop()
                if self.phase == "pending":
                    action = "ARM"
                elif press and abs(yaw - launcher["yaw_deg"]) <= 1 and abs(yaw - self.target) <= .5:
                    action = "PRESS"
                else:
                    action = "TRACK"
                if action != "PRESS":
                    self.target = yaw
            age_ms = math.ceil(1000 * (age + time.monotonic() - started))
            if age_ms > MAX_AGE_MS:
                return self.stop()
            result = self.link.send(action, round(self.target * 100), age_ms)
            if result == "moving":
                result = "tracking"
            if result not in ("idle", "tracking", "pressing", "returning", "parking"):
                return self.stop()
            self.phase = result
            return self.phase
        except Exception:
            self.stop()
            raise


class MockServos:
    def __init__(self):
        self.samples = []
        self.enabled = False

    def write(self, yaw, depth):
        self.samples.append((yaw, depth))
        self.enabled = True

    def off(self):
        self.enabled = False


class DryRun:
    """Drive the actual firmware state machine in simulated time."""

    def __init__(self):
        self.driver = MockServos()
        self.game = Controller(self.driver)
        self.wire = Protocol(self.game, 0)
        self.now = None

    def advance(self, now_s):
        end = round(now_s * 1000)
        if self.now is None:
            self.now = end
        if end < self.now:
            self.stop()
            raise ValueError("Time rewound. Open a new control session")
        while self.now < end:
            self.now = end if self.game.phase == "idle" else min(end, self.now + 5)
            self.game.tick(self.now)

    def send(self, action, yaw_cd, age_ms):
        token = self.wire.accept("Q", self.now).split()[1]
        line = f"AH1 {token} {action} {yaw_cd} {age_ms}"
        return self.wire.accept(line, self.now).split()[-1]

    def stop(self):
        self.wire.accept("STOP", self.now or 0)


class SerialLink:
    """One outstanding request, no retries or queued actuator commands."""

    def __init__(self, port):
        self.port = port
        self.port.reset_input_buffer()
        self.stop()

    def advance(self, now_s):
        pass  # the Pico keeps its own clock

    def _request(self, line):
        self.port.write((line + "\n").encode("ascii"))
        reply = self.port.read_until(b"\n", 64)
        if not reply.endswith(b"\n"):
            raise TimeoutError("No complete Pico response")
        return reply.decode("ascii").strip().split()

    def send(self, action, yaw_cd, age_ms):
        started = time.monotonic()
        reply = self._request("Q")
        if len(reply) != 2 or reply[0] != "Q" or not reply[1].isdigit():
            raise OSError("Invalid Pico ticket")
        token = reply[1]
        # Conservatively include the first round trip. Firmware also measures
        # elapsed local time from ticket issuance to command receipt.
        age_ms += math.ceil((time.monotonic() - started) * 1000)
        reply = self._request(f"AH1 {token} {action} {yaw_cd} {age_ms}")
        if len(reply) != 3 or reply[:2] != ["ACK", token]:
            raise OSError("Invalid Pico acknowledgement")
        return reply[2]

    def stop(self):
        if self._request("STOP") != ["STOPPED"]:
            raise OSError("Pico did not acknowledge STOP")
