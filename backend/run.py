"""Camera, preload and yaw controller, and dashboard. Defaults to a mock Pico."""
import argparse
import json
import math
from pathlib import Path
from threading import Event, Thread
import time

from .config import (add_pid_options, apply_pid_options, load_config, make_policy,
                     pid_label, vision_config, vision_module)
from .ah1.game import measured_yaw, preload_confirmed
from .ah1.dashboard import dashboard
from .ah1.session import RunLog, Session
from .stream import LiveVision, Observation
from .ah1.transport import DryRun, SerialLink


def options(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    src = p.add_mutually_exclusive_group()
    src.add_argument("--source", help="Webcam index, video file or sim:autohoops_cam")
    src.add_argument("--states", type=Path, help="Replay vision_state or backend JSONL")
    config = p.add_mutually_exclusive_group()
    config.add_argument("--config", type=Path, help="Physical camera calibration from calibrate.py")
    config.add_argument("--sim-rig", action="store_true", help="Use simulated rig calibration")
    p.add_argument("--control-config", type=Path, help="Full or partial backend/config.json override")
    p.add_argument("--print-config", action="store_true", help="Print effective settings without opening devices")
    p.add_argument("--log-dir", type=Path, help="Save config, frame log and summary below this folder")
    p.add_argument("--center-px", type=float)
    p.add_argument("--px-per-degree", type=float)
    add_pid_options(p)
    p.add_argument("--policy", help="predict (default), cam, rail, pixel, or Python module:callable")
    p.add_argument("--horizon-s", type=float, help="Command to rim crossing in seconds")
    p.add_argument("--arm-once", action="store_true", help="Mock only, request once on a confirmed ball")
    p.add_argument("--port", help="Physical Pico USB serial port, requires a calibrated live camera")
    p.add_argument("--show", action="store_true", help="Show dashboard with A/S/R/Q controls. K toggles the checkerboard in mock mode.")
    args = p.parse_args(argv)
    webcam = args.source is None or args.source.isdecimal()
    if args.port and (not args.config or args.states or args.arm_once or not webcam):
        p.error("Physical control requires --config, a camera index and manual arming")
    if args.sim_rig and not args.states and webcam and not args.print_config:
        p.error("Use --sim-rig with a simulation stream, video or --states")
    if (args.center_px is None) != (args.px_per_degree is None):
        p.error("Supply both --center-px and --px-per-degree")
    if args.center_px is not None and args.policy not in (None, "pixel"):
        p.error("Pixel calibration cannot be combined with a different policy")
    if args.horizon_s is not None and not 0 < args.horizon_s <= 1:
        p.error("Use a horizon in (0, 1] seconds")
    return args


def configure(args):
    sim = args.sim_rig or (args.source or "").startswith("sim:")
    profile = "sim" if sim else "physical"
    cfg = load_config(profile, args.control_config)
    if args.policy or args.center_px is not None:
        cfg["prediction"]["policy"] = args.policy or "pixel"
    if args.horizon_s is not None:
        cfg["prediction"]["horizon_s"] = args.horizon_s
    if args.source is None:
        args.source = str(cfg["camera"]["device"])
    elif args.source.isdecimal():
        cfg["camera"]["device"] = int(args.source)
    apply_pid_options(cfg, args)
    v = vision_config(cfg, sim, args.config)
    if args.port and v["launcher"].get("calibration_mode") == "single_view":
        raise ValueError("Single-view calibration is for preview only. Verify the yaw pivot before connecting a Pico.")
    if args.port and not (v["camera"].get("matrix") and v["camera"].get("distortion")):
        raise ValueError("Calibrate the lens before connecting a Pico")
    return dict(control=cfg, vision=v, profile=profile, source=str(args.states or args.source),
                hardware=bool(args.port), center_px=args.center_px, px_per_degree=args.px_per_degree)


class Operator:
    """The UI signals intent. Only the control worker opens a command ticket."""

    def __init__(self, max_age_ms):
        self.quit, self.stop, self.reset, self.launch = Event(), Event(), Event(), Event()
        self.max_age_s = max_age_ms / 1000
        self.requested_at = None
        self.show_board = False

    def key(self, key):
        if key in (ord("q"), 27):
            self.quit.set()
        elif key == ord("s"):
            self.stop.set()
        elif key == ord("r"):
            self.reset.set()
        elif key == ord("a"):
            self.requested_at = time.monotonic()
            self.launch.set()

    def take(self):
        if self.stop.is_set() or self.quit.is_set():
            self.launch.clear()
            self.reset.clear()
            self.stop.clear()
            return "stop"
        if self.reset.is_set():
            self.launch.clear()
            self.reset.clear()
            return "reset"
        if self.launch.is_set():
            self.launch.clear()
            if time.monotonic() - self.requested_at <= self.max_age_s:
                return "launch"
        return None


def press_allowed(op, stream, item, controller, shared, *, preload=False):
    """A newer camera sample may veto either stroke after the USB ticket exchange."""
    if (op.stop.is_set() or op.quit.is_set() or stream.error or stream.raw.closed
            or (not shared and (time.monotonic() - item.read_s)*1000 > controller.max_age_ms)):
        return False
    latest = stream.latest
    if latest is None:
        return False
    if latest is not item and not 0 < latest.t_s - item.t_s <= controller.max_age_ms / 1000:
        return False
    state = latest.state
    launcher = state.get("launcher") or {}
    yaw = measured_yaw(launcher)
    if not (state.get("schema") == 2
            and controller.tracking_valid(state)
            and launcher.get("status") == "tracked"
            and launcher.get("ball_in_cup") is True and type(yaw) in (int, float)
            and math.isfinite(yaw) and abs(yaw) <= controller.pid.limit):
        return False
    # A brief release might be over by the time the USB ticket arrives.
    released = launcher.get("last_release_t_s")
    if released is not None and (type(released) not in (int, float)
                                 or not math.isfinite(released) or released > item.t_s):
        return False
    if preload:
        start = measured_yaw(item.state.get("launcher") or {})
        return (launcher.get("lever") == "rest" and type(start) in (int, float)
                and abs(yaw - start) <= controller.pid.tolerance)
    if latest is not item:
        # This sample hasn't passed through the PID settle check yet.
        rate = launcher.get("marker_yaw_rate_deg_s" if "marker_yaw_deg" in launcher else "yaw_rate_deg_s")
        if type(rate) not in (int, float) or not abs(rate) <= controller.pid.settle_rate:
            return False
    return (preload_confirmed(launcher) and controller.target is not None
            and abs(yaw - controller.target) <= controller.pid.tolerance)


def show(vision, op, snapshot, *, hardware=False):
    if snapshot:
        item, game, metrics = snapshot
        if item.image is not None:
            image = dashboard(item.image, item.state, game, metrics, vision.draw, hardware=hardware)
            if not hardware and op.show_board:
                image = vision.board_preview(item.image, image)
            vision.cv2.imshow("AutoHoops", image)
    key = vision.cv2.waitKey(1) & 255
    if key == ord("k") and not hardware:
        op.show_board = not op.show_board
        return
    if key == ord("a") and (not snapshot or snapshot[1]["game_state"] != "ball_in"
                            or snapshot[2].get("stale")):
        return
    op.key(key)


def run_live(camera, pipeline, shared, session, vision, preview_fps):
    op = Operator(session.controller.max_age_ms)
    errors = []
    controller = session.controller

    def control(stream):
        try:
            while not op.quit.is_set():
                item = stream.observations.take(.01)
                if stream.error:
                    raise stream.error
                if item is None:
                    if stream.observations.closed:
                        break
                    if op.stop.is_set():
                        op.take()
                        session.auto_request = False
                        controller.cancel()
                    if not shared:
                        session.tick(time.monotonic())
                    continue
                session.link.preload_guard = lambda: press_allowed(op, stream, item, controller, shared, preload=True)
                session.link.press_guard = lambda: press_allowed(op, stream, item, controller, shared)
                now = item.t_s if shared else time.monotonic()
                session.sample(item, now, stream.stats(), op.take())
        except Exception as exc:
            errors.append(exc)
        finally:
            op.quit.set()
            session.last = controller.cancel()

    with LiveVision(camera, pipeline, shared=shared) as stream:
        owner = Thread(target=control, args=(stream,), name="controller")
        owner.start()
        try:
            if preview_fps:
                while not op.quit.wait(1 / preview_fps):
                    show(vision, op, session.display, hardware=session.hardware)
            else:
                while not op.quit.wait(.1):
                    pass
        finally:
            op.quit.set()
            owner.join()
        if errors:
            raise errors[0]
        if stream.error:
            raise stream.error
        return stream.stats()


def replay(args, v, vision):
    """Keep source timestamps and every frame. No wall-clock freshness checks."""
    if args.states:
        with args.states.open() as source:
            for i, line in enumerate(source):
                row = json.loads(line)
                state = row.get("vision", row)
                read = time.monotonic()
                yield Observation(i, state["t_s"], read, None, state, read)
        return
    pipeline = vision.VisionPipeline(v)
    camera, _ = vision.open_source(args.source, v)
    try:
        fps = camera.get(vision.cv2.CAP_PROP_FPS) or v["camera"]["fps"]
        previous = -1
        i = 0
        while True:
            ok, frame = camera.read()
            if not ok:
                break
            read = time.monotonic()
            t = camera.get(vision.cv2.CAP_PROP_POS_MSEC) / 1000
            if t <= previous:
                t = previous + 1 / fps
            state, _ = pipeline.process(frame, t)
            yield Observation(i, t, read, frame, state, time.monotonic())
            previous = t
            i += 1
    finally:
        camera.release()


def main(argv=None):
    args = options(argv)
    effective = configure(args)
    if args.print_config:
        print(json.dumps(effective, indent=2, allow_nan=False))
        return
    vision = vision_module()
    cfg, v = effective["control"], effective["vision"]
    policy = make_policy(cfg, v, args.center_px, args.px_per_degree)
    print(f"Aim {cfg['prediction']['policy']}    +{cfg['prediction']['horizon_s']*1000:g} ms    "
          + pid_label(cfg["pid"]))
    preview = cfg["logging"]["preview_fps"] if args.show or args.port else 0
    com = cfg["communication"]
    port = session = link = None
    stats = {}
    log = RunLog(effective, args.log_dir)
    try:
        if args.port:
            import serial
            timeout = com["ack_timeout_ms"] / 1000
            port = serial.Serial(args.port, com["baud"], timeout=timeout, write_timeout=timeout)
            link = SerialLink(port)
            if link.status() != "idle":
                raise RuntimeError("Pico has not finished parking. Wait for idle before starting.")
            print("Pico connected. A requests one cycle, S cancels, R resets faults, Q quits.")
        else:
            link = DryRun()
            print("Dry run with mock servos")
        session = Session(link, policy, cfg, log, bool(args.port), args.arm_once)
        shared = args.source.startswith(vision.SIM_SOURCE_PREFIX)
        if not args.states and (shared or args.source.isdecimal()):
            pipeline = vision.VisionPipeline(v)
            camera, _ = vision.open_source(args.source, v)
            if not shared:
                print("Camera mode", *(camera.get(p) for p in (vision.cv2.CAP_PROP_FRAME_WIDTH,
                      vision.cv2.CAP_PROP_FRAME_HEIGHT, vision.cv2.CAP_PROP_FPS)))
            stats = run_live(camera, pipeline, shared, session, vision, preview)
        else:
            op = Operator(session.controller.max_age_ms)
            source = replay(args, v, vision)
            try:
                for item in source:
                    session.sample(item, item.t_s, action=op.take())
                    if preview and item.image is not None:
                        show(vision, op, session.display)
                        if op.quit.is_set():
                            break
            finally:
                source.close()
    finally:
        try:
            if link and not link.faulted:
                link.stop()
        finally:
            if port:
                port.close()
            if preview:
                vision.cv2.destroyAllWindows()
            if session:
                stats.update(session.summary())
            log.close(stats)
            if log.path:
                print("Log", log.path)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
