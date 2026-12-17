"""GP0 yaw control with manual, live hoop and predicted arrival modes."""

import argparse
from contextlib import nullcontext
import csv
from datetime import datetime
import json
from pathlib import Path
from time import monotonic, sleep

from .config import pid_label, vision_module
from .pico import yaw_pid as firmware
from .live import OUTPUT, camera_profile, live_options
from .usb import ram_program, send_position
from .aim.yaw import Mapping, YawLoop, simulated_frame
from .stream import LiveVision


class Panel:
    def __init__(self, source, step, gains):
        import tkinter as tk

        self.root = root = tk.Tk()
        root.title("AutoHoops  /  Camera yaw PID")
        root.configure(bg="#102333", padx=24, pady=20)
        root.resizable(False, False)
        self.key = None
        self.quit = False

        def label(text, size=14, color="#d7e4eb"):
            field = tk.Label(root, text=text, bg="#102333", fg=color,
                             font=("Helvetica", size), anchor="w")
            field.pack(fill="x", pady=4)
            return field

        label("YAW PID     /     " + source, 14, "#79ebc6")
        self.mode = label("Manual", 19)
        self.readings = label("Waiting for camera", 22, "#ffffff")
        self.detail = label("")
        self.source = label("", color="#79ebc6")
        label(gains)
        self.info = label("")
        self.buttons = tk.Frame(root, bg="#102333")
        self.buttons.pack(fill="x", pady=8)
        for text, key in [("A   Arm", "a"), ("M   Manual", "m"), ("H   Live", "h"),
                          ("P   Predict", "p"), ("Stop", "space")]:
            tk.Button(self.buttons, text=text, command=lambda k=key: self.input(k)).pack(
                side="left", expand=True, fill="x", padx=2)
        label(f"← / →    Change target by {step:g}°      0    Straight ahead      Space / Q    Stop")
        label("GP0 only     •     Switching away from this window stops control", 13, "#f3ca85")
        root.bind("<KeyPress>", lambda e: self.input(e.keysym.lower()))
        root.bind("<FocusOut>", lambda e: self.input("space") if e.widget == root else None)
        root.protocol("WM_DELETE_WINDOW", lambda: self.input("space"))
        root.update()
        root.focus_set()

    def input(self, key):
        if key in ("space", "escape", "q"):
            self.quit = True
        elif key in ("a", "left", "right", "m", "h", "p", "0"):
            self.key = key

    def render(self, loop):
        def fmt(value):
            return "—" if value is None else f"{value:+.2f}°"
        mode = {"manual": "Manual", "hoop": "Live hoop", "intercept": "Predicted arrival"}[loop.mode]
        self.mode.config(text=f"{mode}    /    {loop.status}")
        self.readings.config(text=f"Aim {fmt(loop.reference)}     Measured {fmt(loop.measured)}")
        f = loop.follow
        lead = f.lead if loop.tracking and f.leading else 0.
        gap = f"     Tag gap {f.gap*1000:.0f} ms" if f.gap else ""
        self.source.config(text=f"Now {fmt(f.current)} ({f.source}){gap}     "
                                f"Arrival +{f.horizon*1000:.0f} ms  {fmt(f.arrival)}")
        self.detail.config(text=f"Yaw estimate {fmt(loop.estimate)}     Error {fmt(loop.pid.error)}     "
                                f"Pulse {str(loop.pulse) + ' µs' if loop.pulse else 'off'}")
        self.info.config(text=f"Servo lead {lead*1000:.0f} ms     Preview {fmt(loop.target)}     "
                              f"P {loop.pid.p:+.2f}     I {loop.pid.i:+.2f}     D {loop.pid.d:+.2f}")


def run(panel, loop, stream, port, writer):
    start = monotonic()
    last_demo, index, angle = start - 1, 0, 0.
    writer.writerow(["frame", "time_s", "mode", "target_deg", "tag_yaw_deg", "hoop_deg",
                     "error_deg", "command_deg", "pulse_us", "p", "i", "d", "age_ms", "ack_ms", "status",
                     "hoop_source", "hoop_now_deg", "tag_gap_s", "lead_s", "cycle_rms_m",
                     "yaw_estimate_deg", "yaw_source", "rim_x_px", "rim_y_px",
                     "aim_deg", "arrival_deg", "horizon_s", "command_rate_deg_s", "kp", "ki", "kd"])
    while True:
        panel.root.update()
        if panel.quit:
            return
        loop.check_time(monotonic())
        if stream is None:
            sleep(.004)
            t = monotonic()
            if t - last_demo < 1 / 30:
                continue
            last_demo, index = t, index + 1
            if loop.pulse:
                angle += .45 * (loop.mapping.angle(loop.pulse) - angle)
            item = simulated_frame(t, index, angle, cycle=loop.follow.cycle, elapsed=t-start)
        else:
            item = stream.observations.take(.005)
            if item is None:
                if stream.observations.closed:
                    raise RuntimeError(f"Camera stopped. {stream.error or ''}")
                continue
        pulse = loop.update(item, monotonic(), panel.key)
        panel.key = None
        now = monotonic()
        loop.check_time(now)
        ack = None
        if pulse is not None and port is not None:
            send_position(port, pulse)
            ack = (monotonic() - now) * 1000
        pid = loop.pid
        f = loop.follow
        rim = (item.state.get("hoop") or {}).get("measurement") or {}
        source = "tag" if loop.measured is not None else "predicted" if loop.estimate is not None else "missing"
        writer.writerow([item.index, item.read_s - start, loop.mode,
                         loop.target, loop.measured, loop.hoop, pid.error, pid.command, pulse,
                         pid.p, pid.i, pid.d, (now - item.read_s) * 1000, ack, loop.status,
                         f.source, f.current, f.gap, f.lead if loop.tracking and f.leading else 0., f.rms,
                         loop.estimate, source, rim.get("x_px"), rim.get("y_px"),
                         loop.reference, f.arrival, f.horizon, pid.command_rate, pid.kp, pid.ki, pid.kd])
        panel.render(loop)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    args, cfg = live_options(ap)
    gains = pid_label(cfg["pid"])
    print(gains)
    mapping = Mapping(**json.loads(args.mapping.read_text()))
    loop = YawLoop(cfg, mapping, driven=bool(args.port or args.demo))
    kind = "demo" if args.demo else ("gp0" if args.port else "preview")
    folder = OUTPUT / "yaw"
    folder.mkdir(parents=True, exist_ok=True)
    log = folder / f"pid-{kind}-{datetime.now():%Y%m%d-%H%M%S-%f}.csv"
    camera = usb = nullcontext()
    if not args.demo:
        v = vision_module()
        profile = camera_profile(args, cfg, ("yaw",))
        if args.port:
            start = f"\nrun({mapping.min_us}, {mapping.max_us}, {cfg['yaw_tracking']['ramp_ms']})\n"
            usb = ram_program(args.port, Path(firmware.__file__).read_bytes() + start.encode("ascii"), "pid")
        pipe = v.VisionPipeline(profile)
        capture, _ = v.open_source(str(args.source), profile)
        camera = LiveVision(capture, pipe)
    with camera as stream, log.open("x", buffering=1) as f:
        panel = Panel({"demo": "SIMULATED", "gp0": "GP0   •   LIVE", "preview": "CAMERA   •   NO OUTPUT"}[kind],
                      mapping.arrow_step_deg, gains)
        try:
            with usb as port:
                run(panel, loop, stream, port, csv.writer(f))
        finally:
            panel.root.destroy()
            print(f"PID recording   {log}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, KeyboardInterrupt) as exc:
        raise SystemExit(str(exc) or "Stopped")
