"""Run a vision controller from the project root with python -m backend.run."""
import argparse
import importlib
import json
from pathlib import Path
import sys
import time

from .host import CamPolicy, DryRun, PixelPolicy, RailPolicy, SerialLink, VisionController


def options(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    src = p.add_mutually_exclusive_group()
    src.add_argument("--source", default="0", help="Webcam index, video file or sim:autohoops_cam")
    src.add_argument("--states", type=Path, help="Replay vision_state JSONL")
    cfg = p.add_mutually_exclusive_group()
    cfg.add_argument("--config", type=Path, help="Calibration from vision_detection/calibrate.py")
    cfg.add_argument("--sim-rig", action="store_true", help="Use simulated rig calibration")
    p.add_argument("--center-px", type=float, help="Pixel policy zero-yaw impact x")
    p.add_argument("--px-per-degree", type=float, help="Signed pixel policy slope")
    p.add_argument("--policy", help="cam for the measured motion or module:callable for a custom policy")
    p.add_argument("--horizon-s", type=float, default=.706, help="Command to rim crossing in seconds")
    p.add_argument("--arm-once", action="store_true", help="Dry runs only, arm on the first usable frame")
    p.add_argument("--port", help="Connect to the physical Pico USB serial port")
    p.add_argument("--show", action="store_true", help="Preview camera and enable A/S/Q keys")
    args = p.parse_args(argv)
    if args.port and (not args.config or args.states or args.arm_once or not args.source.isdecimal()):
        p.error("Physical control requires --config, a camera index and manual arming")
    if args.sim_rig and not args.states and args.source.isdecimal():
        p.error("Use --sim-rig with a simulation stream, video or --states")
    if (args.center_px is None) != (args.px_per_degree is None):
        p.error("Supply both --center-px and --px-per-degree")
    if not 0 < args.horizon_s <= 1:
        p.error("Use a horizon in (0, 1] seconds")
    return args


def observations(args, cfg, vision):
    if args.states:
        with args.states.open() as source:
            for line in source:
                state = json.loads(line)
                yield state, state["t_s"], None
        return
    cfg["prediction"]["horizon_s"] = args.horizon_s
    pipeline = vision.VisionPipeline(cfg)
    simulated = args.source.startswith(vision.SIM_SOURCE_PREFIX)
    camera, live = vision.open_source(args.source, cfg)
    previous = -1
    try:
        while True:
            ok, frame = camera.read(timeout_s=.1) if simulated else camera.read()
            if not ok:
                if simulated and camera.isOpened():
                    continue
                break
            if simulated:
                t = camera.timestamp
                if t == previous:
                    continue
            elif live:
                t = time.monotonic()
            else:
                t = camera.get(vision.cv2.CAP_PROP_POS_MSEC) / 1000
            previous = t
            state, _ = pipeline.process(frame, t)
            yield state, time.monotonic() if live and not simulated else t, frame
    finally:
        camera.release()


def main(argv=None):
    args = options(argv)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vision_detection"))
    import vision
    cfg = json.loads(args.config.read_text()) if args.config else vision.rig_config(
        simulated=args.sim_rig or args.source.startswith(vision.SIM_SOURCE_PREFIX))
    if args.policy == "cam":
        policy = CamPolicy(args.horizon_s)
    elif args.policy:
        module, name = args.policy.split(":")
        policy = getattr(importlib.import_module(module), name)
    elif args.center_px is not None:
        policy = PixelPolicy(args.center_px, args.px_per_degree, args.horizon_s)
    else:
        if not cfg["camera"].get("matrix"):
            raise SystemExit("Rail mode needs a calibrated --config or --sim-rig")
        policy = RailPolicy(cfg["camera"], args.horizon_s)

    port = controller = None
    frames = commands = 0
    source = observations(args, cfg, vision)
    try:
        if args.port:
            import serial
            port = serial.Serial(args.port, 115200, timeout=.08, write_timeout=.05)
            link = SerialLink(port)
            print("Physical Pico connected. A arms one cycle, S stops, Q quits.")
        else:
            link = DryRun()
            print("Dry run with mock servos")
        controller = VisionController(link, policy)
        for state, now, frame in source:
            frames += 1
            launcher = state.get("launcher") or {}
            hoop = state.get("hoop") or {}
            if (args.arm_once and launcher.get("status") == "tracked"
                    and launcher.get("ball_in_cup") is True and launcher.get("lever") == "rest"
                    and hoop.get("observed")
                    and (state.get("rig") or {}).get("status") == "tracked"
                    and (args.policy or (hoop.get("velocity_ready") and state.get("prediction")))):
                controller.arm()
                args.arm_once = False
            before = controller.phase
            phase = controller.update(state, now)
            if phase != before:
                print(f"{state['t_s']:.3f}s   {phase}   target {controller.target}", flush=True)
                commands += int(phase == "pressing")
            if frame is not None and (args.show or port):
                image = vision.draw(frame.copy(), state, show_diagnostics=False)
                vision.cv2.putText(image, f"{phase}   A arm once   S stop   Q quit", (10, 25),
                                   vision.cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 255, 255), 2)
                vision.cv2.imshow("AutoHoops backend", image)
                key = vision.cv2.waitKey(1) & 255
                if key in (ord("q"), 27):
                    break
                if key == ord("a"):
                    controller.arm()
                if key == ord("s"):
                    controller.stop()
    finally:
        try:
            if controller:
                controller.stop()
        finally:
            if port:
                port.close()
            source.close()
            if args.show or port:
                vision.cv2.destroyAllWindows()
    print(f"{frames} frames, {commands} accepted press commands")


if __name__ == "__main__":
    main()
