"""Single-owner AH1 command links for USB and the simulated Pico."""
import math
import time

from .pico import settings
from .pico.controller import Controller, Protocol, MAX_AGE_MS, MAX_LINE, MAX_YAW_DEG


_PHASES = ("idle", "preloading", "tracking", "pressing", "returning", "parking")
_ACKS = {
    "PRELOAD": ("preloading",),
    "TRACK": ("preloading", "tracking"),
    "PRESS": ("moving", "pressing"),
    "KEEP": ("pressing", "returning", "parking", "idle"),
}


class _Link:
    """One outstanding ticket. Never replay a command after a lost reply."""

    def __init__(self):
        self.preload_guard = None
        self.press_guard = None
        self.last_press_sent_s = None
        self.round_trip_ms = None
        self.faulted = False
        self._last_ticket = None

    def _abort(self):
        # A late ACK can be mistaken for the next reply. Stop best-effort,
        # preserve the original exception and require a fresh connection.
        self.faulted = True
        try:
            self.stop()
        except Exception:
            pass

    def stop(self):
        """Cancel pending motion. The lever may still be returning."""
        try:
            if self._request("STOP") != ["STOPPED"]:
                raise OSError("Pico did not acknowledge STOP")
        except Exception:
            self.faulted = True
            raise

    def status(self):
        """Read the current motion phase without feeding the watchdog."""
        if self.faulted:
            raise ConnectionError("Reopen the Pico link after a communication error")
        try:
            reply = self._request("STATUS")
            if len(reply) != 2 or reply[0] != "STATUS" or reply[1] not in _PHASES:
                raise OSError("Invalid Pico status")
            return reply[1]
        except Exception:
            self._abort()
            raise

    def send(self, action, yaw_cd, age_ms):
        # Only a real PRESS write can establish a fresh release time boundary.
        self.last_press_sent_s = None
        if self.faulted:
            raise ConnectionError("Reopen the Pico link after a communication error")
        if (action not in _ACKS or type(yaw_cd) is not int or type(age_ms) is not int
                or abs(yaw_cd) > MAX_YAW_DEG * 100 or not 0 <= age_ms <= MAX_AGE_MS):
            self.stop()
            return "rejected"
        try:
            started = self._clock()
            reply = self._request("Q")
            if (len(reply) != 2 or reply[0] != "Q" or not reply[1].isdigit()
                    or len(reply[1]) > 9 or reply[1] == self._last_ticket):
                raise OSError("Invalid or repeated Pico ticket")
            token = self._last_ticket = reply[1]
            # Recheck the latest cues after the blocking ticket round trip.
            if ((action == "PRELOAD" and self.preload_guard is not None and not self.preload_guard())
                    or (action == "PRESS" and self.press_guard is not None and not self.press_guard())):
                self.stop()
                return "rejected"
            # Include host wait time. The Pico independently charges time
            # since ticket issuance, conservatively counting some USB time twice.
            age_ms += math.ceil((self._clock() - started) * 1000)
            if age_ms > MAX_AGE_MS:
                self.stop()
                return "rejected"
            reply = self._request(f"AH1 {token} {action} {yaw_cd} {age_ms}")
            self.round_trip_ms = 1000 * (self._clock() - started)
            if (len(reply) != 3 or reply[:2] != ["ACK", token]
                    or reply[2] not in _ACKS[action] + ("rejected",)):
                raise OSError("Invalid Pico acknowledgement")
            return reply[2]
        except Exception:
            self._abort()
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


class DryRun(_Link):
    """Drive the actual firmware state machine in simulated time."""

    def __init__(self, yaw_rate=settings.YAW_RATE_DEG_S, down_ms=settings.DOWN_MS,
                 up_ms=settings.UP_MS, preload_depth=settings.PRELOAD_DEPTH,
                 max_hold_ms=settings.MAX_HOLD_MS):
        super().__init__()
        self.driver = MockServos()
        self.game = Controller(self.driver, yaw_rate, down_ms, up_ms, preload_depth, max_hold_ms)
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

    def _clock(self):
        return (self.now or 0) / 1000

    def _request(self, line):
        return self.wire.accept(line, self.now or 0).split()


class SerialLink(_Link):
    """USB serial transport. The caller owns the port and closes it on failure."""

    def __init__(self, port):
        super().__init__()
        self.port = port
        if getattr(port, "timeout", 0) is None:
            port.timeout = .08
        if getattr(port, "write_timeout", 0) is None:
            port.write_timeout = .05
        self.port.reset_input_buffer()
        self.stop()

    def advance(self, now_s):
        pass  # the Pico keeps its own clock

    @staticmethod
    def _clock():
        return time.monotonic()

    def _request(self, line):
        data = (line + "\n").encode("ascii")
        if " PRESS " in line:
            # Same monotonic clock as camera.read(). Exclude images captured
            # while acquiring the single-use ticket or evaluating its guard.
            self.last_press_sent_s = time.monotonic()
        written = self.port.write(data)
        if written is not None and written != len(data):
            raise TimeoutError("Incomplete write to Pico")
        reply = self.port.read_until(b"\n", MAX_LINE)
        if not reply.endswith(b"\n"):
            raise TimeoutError("No complete Pico response")
        try:
            return reply.decode("ascii").strip().split()
        except UnicodeDecodeError as exc:
            raise OSError("Non-ASCII Pico response") from exc
