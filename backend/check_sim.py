"""Exercise the full image-to-servo loop without opening a physical port."""
import argparse
from pathlib import Path
import sys
from time import monotonic

from .config import ROOT, load_config, make_policy, vision_config, vision_module
from .ah1.dashboard import dashboard
from .ah1.session import RunLog, Session
from .stream import Observation
from .ah1.transport import DryRun


def check(moving=False, offset_mm=15, *, profile=None, phase_s=0., video=None, raw_video=None,
          log_dir=None, seed=23, cancel_at=None, no_red_rim=False):
    sys.path.insert(0, str(ROOT / "autohoops-sim"))
    from simulation.camera import SimulatedCamera
    from simulation.sim import Simulation

    if cancel_at not in (None, "aiming"):
        raise ValueError("Use --cancel-at aiming to check recovery before release")
    cfg = load_config("sim", profile)
    if not moving:
        cfg["prediction"]["policy"] = "rail"
    vision = vision_module()
    v = vision_config(cfg, True)
    if no_red_rim:
        v["hoop"]["enabled"] = False
    pipeline = vision.VisionPipeline(v)
    sim = Simulation(overrides={"product": {"mechanism": {"enabled": True}},
                                "motion": {"time_offset_s": phase_s}})
    if not moving:
        sim.set_manual_position(offset_mm / 1000)
    sim.set_shooting(True)
    camera = SimulatedCamera(sim=sim, mode="external", seed=seed, ground_truth=False,
                             overrides={"fps": cfg["camera"]["fps"]})
    link = DryRun()
    log = RunLog(dict(control=cfg, vision=v, moving=moving, phase_s=phase_s,
                      seed=seed, offset_mm=offset_mm, cancel_at=cancel_at,
                      preload_depth=link.game.preload_depth), log_dir)
    session = Session(link, make_policy(cfg, v), cfg, log, arm_once=True)
    drive = sim.launchers["red"]
    releases = preload_frames = 0
    cancelled = False
    release_delay_ms = None
    initial_yaw_error = None
    max_yaw_error = max_depth_error = 0.
    phases, seen = set(), set()
    writers = {}
    result = None

    def record(path, image):
        import cv2
        if path not in writers:
            path.parent.mkdir(parents=True, exist_ok=True)
            codec = "FFV1" if path.suffix.lower() in (".avi", ".mkv") else "mp4v"
            writers[path] = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec),
                                            camera.fps, image.shape[1::-1])
            if not writers[path].isOpened():
                raise RuntimeError(f"Cannot write {path}")
        writers[path].write(image)

    try:
        for i in range(round(7 * camera.fps)):
            sim.step(1 / camera.fps)
            ok, image = camera.read()
            if not ok:
                raise RuntimeError("No simulated webcam frame")
            item = Observation(i, camera.timestamp, monotonic(), image)
            item.state, _ = pipeline.process(image, item.t_s)
            item.ready_s = monotonic()
            launcher = item.state["launcher"]
            preload_frames += int(launcher["preload_observed"])
            # At 60 Hz the lever can visibly return a frame before the cup clears.
            releases += int(launcher["lever"] == "release" and launcher["ball_in_cup"] is not True)
            # Compare both models at exposure time, before sending this frame's
            # command. PRELOAD initializes the Pico yaw from the camera sample.
            # The separate CAD plant cannot respond to that until the next step.
            link.advance(item.t_s)
            depth = (drive.state.cam_deg - drive.park) / (drive.end - drive.park)
            max_yaw_error = max(max_yaw_error, abs(drive.state.yaw_deg - link.game.yaw))
            max_depth_error = max(max_depth_error, abs(depth - link.game.depth))
            before = session.presses
            cancel = cancel_at is not None and not cancelled and session.last["game_state"] == cancel_at
            game = session.sample(item, item.t_s, dict(captured=i+1, source_fps=camera.fps),
                                  action="stop" if cancel else None)
            cancelled |= cancel
            seen.add(game["game_state"])
            phases.add(game["phase"])
            if video:
                record(video, dashboard(image, item.state, game, session.display[2], vision.draw))
            if raw_video:
                record(raw_video, image)
            # Drive the independent CAD mechanism from accepted Pico targets.
            # Its own rates and contact geometry determine the pose seen on
            # the next frame. Neither position nor phase feeds the host.
            pico = link.game
            drive.aim(pico.target)
            if pico.phase == "preloading" and drive.state.phase == "parked":
                initial_yaw_error = abs(drive.state.yaw_deg - pico.yaw)
                if not drive.preload(pico.preload_depth):
                    raise RuntimeError("Preload target outside the cam's contact-to-release interval")
            elif session.presses > before:
                if drive.state.phase != "preloaded" or not sim.shot.release(sim.t):
                    raise RuntimeError("Pico pressed before the simulated mechanism was preloaded")
                release_delay_ms = 1000 * (sim.shot.fired_at - sim.t)
            elif pico.phase in ("returning", "parking", "idle"):
                drive.unload()  # only reverses if the cam has not yet tripped
            finished = cancelled or (game["launches"] and sim.shot.last_result)
            end_state = "ball_in" if cancelled else "waiting_for_ball"
            if game["fault"] or (finished and game["game_state"] == end_state
                                 and game["phase"] == "idle"):
                break
        result = dict(session.summary(), attempts=sim.shot.attempts, baskets=sim.shot.makes,
                      visual_releases=releases, preload_frames=preload_frames, cancelled=cancelled,
                      release_delay_ms=release_delay_ms, phases=sorted(phases), game_states=sorted(seen),
                      initial_yaw_error_deg=initial_yaw_error, peak_servo_delta_deg=max_yaw_error,
                      peak_depth_delta=max_depth_error)
        print(result)
        expected_states = {"waiting_for_ball", "ball_in", "preloading", "loaded", "aiming", "recovering"}
        expected_phases = {"idle", "preloading", "tracking", "returning", "parking"}
        expected_shots = 0 if cancel_at else 1
        if not cancel_at:
            expected_states.update(("ready", "release", "launched"))
            expected_phases.add("pressing")
        counts = (result["presses"], result["launches"], sim.shot.attempts, sim.shot.makes,
                  drive.state.shots, releases)
        if (result["fault"] or cancelled != bool(cancel_at) or seen != expected_states
                or not expected_phases.issubset(phases) or any(n != expected_shots for n in counts)
                or preload_frames < cfg["fsm"]["preload_frames"]
                or launcher["ball_in_cup"] is not cancelled or launcher["lever"] != "rest"
                or game["game_state"] != end_state or game["ball_loaded"] != cancelled or link.driver.enabled
                or drive.state.phase != "parked" or link.game.phase != "idle" or link.game.depth != 0
                or initial_yaw_error is None or initial_yaw_error > cfg["yaw"]["tolerance_deg"]
                or max_yaw_error > .2 or max_depth_error > .04):
            raise RuntimeError("Closed-loop check failed")
        return result
    finally:
        link.stop()
        camera.release()
        for writer in writers.values():
            writer.release()
        log.close(result or session.summary())
        if log.path:
            print("Log", log.path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--moving", action="store_true", help="Use the measured moving hoop")
    parser.add_argument("--no-red-rim", action="store_true", help="Test aiming with ArUco alone")
    parser.add_argument("--cancel-at", choices=("aiming",),
                        help="Cancel at aiming and verify the ball stays seated through recovery")
    parser.add_argument("--offset-mm", type=float, default=15, help="Stationary rim location")
    parser.add_argument("--phase-s", type=float, default=0., help="Offset the simulated cam cycle")
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--control-config", dest="profile", type=Path)
    parser.add_argument("--video", type=Path, help="Save a dashboard MP4")
    parser.add_argument("--raw-video", type=Path,
                        help="Save camera frames for vision replay (.avi or .mkv for lossless FFV1)")
    parser.add_argument("--log-dir", type=Path)
    check(**vars(parser.parse_args()))
