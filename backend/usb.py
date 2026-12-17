"""Load temporary Pico programs and validate servo acknowledgements."""
from contextlib import contextmanager
from pathlib import Path
import time

from .pico import dual, yaw_pid as firmware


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


def send_position(port, pulse):
    # Each line is a complete absolute position and its complement. A partial
    # command cannot change PWM or refresh the Pico's independent watchdog.
    port.write(f"{pulse:04d}{4000-pulse:04d}\n".encode("ascii"))
    reply = port.read_until(b"\n", 20)
    if not reply.endswith(b"\n") or reply.strip() != str(pulse).encode("ascii"):
        raise RuntimeError("GP0 position acknowledgement failed")


PHASES = ("parking", "rest", "preloading", "settling", "loaded", "firing", "fired", "returning")


def program(mapping, ramp, s):
    # Run one RAM program and own the serial port only once.
    params = (s.rest, s.preload, s.fire, s.speed, s.settle, s.hold, s.limit)
    start = (f"\nimport machine\nyaw = Output(machine, {mapping.min_us}, {mapping.max_us}, {ramp})\n"
             f"serve(DualOutput(yaw, Stroke{params}), 'DUAL')\n")
    return (Path(firmware.__file__).read_bytes() + b"\n" +
            Path(dual.__file__).read_bytes() + start.encode("ascii"))


def exchange(port, pulse, action, stroke):
    port.write(f"{action}{action}{pulse:04d}{4000-pulse:04d}\n".encode("ascii"))
    reply = port.read_until(b"\n", 48)
    parts = reply.decode("ascii", errors="replace").split()
    if (not reply.endswith(b"\n") or len(parts) != 4 or parts[:2] != [action, str(pulse)]
            or parts[2] not in PHASES or not parts[3].isdigit()
            or not min(stroke.rest, stroke.fire) <= int(parts[3]) <= max(stroke.rest, stroke.fire)
            or (action == "F" and parts[2] != "firing")
            or (action == "L" and parts[2] != "preloading")
            or (parts[2] == "loaded" and int(parts[3]) != stroke.preload)):
        raise RuntimeError(f"Dual acknowledgement failed {reply!r}. Stopped without retry.")
    return parts[2], int(parts[3])
