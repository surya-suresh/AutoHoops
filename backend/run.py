"""Preview camera or replay observations with the robot station and virtual Pico only."""
import argparse
import json
from pathlib import Path

from .config import add_pid_options, apply_pid_options, load_config, vision_config, vision_module
from .replay import Replay, RunLog
from .stream import LiveVision, Observation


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
    add_pid_options(p)
    p.add_argument("--show", action="store_true", help="A arms AUTO, R returns, Space or Q stops")
    p.add_argument("--horizon-s", type=float, help="Command to rim crossing in seconds")
    p.add_argument("--arm-once", action="store_true", help="Mock only, request once on a confirmed ball")
    args = p.parse_args(argv)
    webcam = args.source is None or args.source.isdecimal()
    if args.sim_rig and not args.states and webcam and not args.print_config:
        p.error("Use --sim-rig with a simulation stream, video or --states")
    if args.horizon_s is not None and not 0 < args.horizon_s <= 1:
        p.error("Use a horizon in (0, 1] seconds")
    return args


def configure(args):
    sim = args.sim_rig or (args.source or "").startswith("sim:")
    profile = "sim" if sim else "physical"
    cfg = load_config(profile, args.control_config)
    if args.horizon_s is not None:
        cfg["prediction"]["horizon_s"] = args.horizon_s
    if args.source is None:
        args.source = str(cfg["camera"]["device"])
    elif args.source.isdecimal():
        cfg["camera"]["device"] = int(args.source)
    apply_pid_options(cfg, args)
    v = vision_config(cfg, sim, args.config)
    return dict(control=cfg, vision=v, profile=profile, source=str(args.states or args.source))


def replay(args, v, vision):
    """Keep source timestamps and every frame. No wall-clock freshness checks."""
    if args.states:
        with args.states.open() as source:
            for i, line in enumerate(source):
                row = json.loads(line)
                state = row.get("vision", row)
                t = state["t_s"]
                yield Observation(i, t, t, None, state, t)
        return
    pipeline = vision.VisionPipeline(v, masks=False)
    camera, _ = vision.open_source(args.source, v)
    shared = args.source.startswith(vision.SIM_SOURCE_PREFIX)
    if shared or args.source.isdecimal():
        with LiveVision(camera, pipeline, shared) as stream:
            while (item := stream.observations.take()) is not None:
                yield item
            if stream.error:
                raise stream.error
        return
    try:
        fps = camera.get(vision.cv2.CAP_PROP_FPS) or v["camera"]["fps"]
        previous = -1
        i = 0
        while True:
            ok, frame = camera.read()
            if not ok:
                break
            t = camera.get(vision.cv2.CAP_PROP_POS_MSEC) / 1000
            if t <= previous:
                t = previous + 1 / fps
            state, _ = pipeline.process(frame, t)
            yield Observation(i, t, t, frame, state, t)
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
    log = RunLog(effective, args.log_dir)
    session = Replay(effective["control"], log)
    source = replay(args, effective["vision"], vision)
    key = None
    try:
        for item in source:
            if args.arm_once and not session.station.yaw.armed:
                key = "a"
            station = session.sample(item, key)
            key = None
            if args.show and item.image is not None:
                vision.cv2.imshow("AutoHoops / simulated outputs", session.render(item, vision.draw))
                key = chr(vision.cv2.waitKey(1) & 255).lower()
                if key in ("q", " ", "\x1b"):
                    break
            if args.arm_once and station.shots and station.phase == "rest":
                break
    finally:
        session.close()
        source.close()
        if args.show:
            vision.cv2.destroyAllWindows()
        log.close(session.summary())
    print(json.dumps(session.summary(), indent=2))
    if log.path:
        print("Log", log.path)


if __name__ == "__main__":
    main()
