"""Load the single-servo MicroPython helper in RAM on an idle Pico."""

from contextlib import contextmanager
from pathlib import Path
import time

from .pico import servo_calibration as device


class JogLink:
    def __init__(self, port, axis="yaw", sign=1, max_steps=device.MAX_STEPS, smooth=False,
                 start_us=device.CENTER_US, full_range=False):
        self.full_range = full_range
        self.initial = device.initial_steps(start_us, axis, sign, smooth, full_range=full_range)
        self.port = port
        self.axis = axis
        self.sign = sign
        self.smooth = smooth
        self.limit = device.step_limit(max_steps, smooth, axis, full_range)
        self.steps = None

    def request(self, key):
        """Require a matching acknowledgement before issuing another step."""
        target = self.steps
        delta = device.movement(key, self.smooth, self.axis, self.full_range)
        if key == "A" and self.steps is None:
            target = self.initial
        elif delta and self.steps is not None:
            target += delta
        elif key != "?":
            raise ValueError("Invalid calibration command")
        if target is not None:
            if abs(target) > self.limit:
                raise ValueError("Outside calibration travel")
            if self.axis == "press" and not self.full_range and target * self.sign < 0:
                raise ValueError("Cannot move past press rest")
        self.port.write(key.encode("ascii"))
        reply = self.port.read_until(b"\n", 32)
        expected = b"OFF" if target is None else str(target).encode("ascii")
        if not reply.endswith(b"\n") or reply.strip() != expected:
            raise RuntimeError(f"Lost Pico {self.axis} acknowledgement ({reply!r}). Check linkage before restarting.")
        self.steps = target


@contextmanager
def pico(port_name, detached=False, *, axis="yaw", sign=1, max_steps=device.MAX_STEPS, smooth=False,
         start_us=device.CENTER_US, full_range=False):
    if axis not in ("yaw", "press") or sign not in (-1, 1):
        raise ValueError("Invalid servo selection")
    if type(max_steps) is not int or not 1 <= max_steps <= device.MAX_STEPS:
        raise ValueError("Invalid calibration travel")
    if smooth and detached:
        raise ValueError("Detached alignment only supports centering")
    offset = device.initial_steps(start_us, axis, sign, smooth, detached, full_range)
    extra = f", {start_us}" if offset else ""
    if full_range:
        extra = f", {start_us}, True"
    start = f"\nrun({bool(detached)}, {axis!r}, {int(sign)}, {max_steps}, {bool(smooth)}{extra})\n"
    source = Path(device.__file__).read_bytes() + start.encode("ascii")
    with ram_program(port_name, source, axis) as port:
        yield JogLink(port, axis, sign, max_steps, smooth, start_us, full_range)


@contextmanager
def ram_program(port_name, source, axis):
    """Run one helper with a matching READY banner and a common X stop command."""
    import serial

    with serial.Serial(port_name, 115200, timeout=1, write_timeout=.15, exclusive=True) as port:
        # Do not interrupt a running program, reset the board or replace main.py.
        port.write(b"\x01")
        prompt = b"raw REPL; CTRL-B to exit\r\n>"
        if not port.read_until(prompt, 512).endswith(prompt):
            raise RuntimeError("Need an idle MicroPython prompt. Stop other programs and close serial monitors.")
        running = False
        try:
            for i in range(0, len(source), 128):
                port.write(source[i:i + 128])
                time.sleep(.01)
            port.write(b"\x04")
            ready = axis.upper().encode("ascii") + b" READY"
            if port.read(2) != b"OK" or port.read_until(b"\n", 128).strip() != ready:
                raise RuntimeError(f"The Pico did not start its {axis} helper. Check MicroPython.")
            running = True
            port.timeout = .12
            yield port
        finally:
            if running:
                port.write(b"X")
                port.timeout = .5
                if not port.read_until(b"\x04\x04>", 512).endswith(b"\x04\x04>"):
                    raise RuntimeError(f"Could not confirm {axis} shutdown. Disconnect servo power.")
            port.write(b"\x02")
