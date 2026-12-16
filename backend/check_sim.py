"""Exercise the full image-to-servo loop without opening a physical port."""
import argparse
from pathlib import Path
import sys
from time import monotonic

from .config import ROOT, load_config, make_policy, vision_config, vision_module
from .dashboard import dashboard
from .session import RunLog, Session
from .stream import Observation
from .transport import DryRun


def check(moving=False, offset_mm=15, *, profile=None, phase_s=0., video=None, raw_video=None,
          log_dir=None, seed=23):
    sys.path.insert(0, str(ROOT / "autohoops-sim"))
    from simulation.camera import SimulatedCamera
    from simulation.sim import Simulation

    cfg = load_config("sim", profile)
    if not moving:
        cfg["prediction"]["policy"] = "rail"
    vision = vision_module()
    v = vision_config(cfg, True)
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
                      seed=seed, offset_mm=offset_mm), log_dir)
    session = Session(link, make_policy(cfg, v), cfg, log, arm_once=True)
    drive = sim.launchers["red"]
    releases = 0
    max_yaw_error = max_depth_error = 0.
    phases, seen = set(), set()
    writers = {}
    result = None

    def record(path, image):
        import cv2
        if path not in writers:
            path.parent.mkdir(parents=True, exist_ok=True)
            writers[path] = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"),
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
            releases += int(item.state["launcher"]["lever"] == "release")
            before = session.presses
            game = session.sample(item, item.t_s, dict(captured=i+1, source_fps=camera.fps))
            seen.add(game["game_state"])
            phases.add(game["phase"])
            if video:
                record(video, dashboard(image, item.state, game, session.display[2], vision.draw))
            if raw_video:
                record(raw_video, image)
            # Only accepted servo commands go to the simulated physical plant.
            drive.aim(link.game.target)
            if session.presses > before and not sim.shot.release(sim.t):
                raise RuntimeError("Simulation rejected the accepted press")
            depth = (drive.state.cam_deg - drive.park) / (drive.end - drive.park)
            max_yaw_error = max(max_yaw_error, abs(drive.state.yaw_deg - link.game.yaw))
            max_depth_error = max(max_depth_error, abs(depth - link.game.depth))
            if game["fault"] or (game["launches"] and game["game_state"] == "waiting_for_ball"
                                 and game["phase"] == "idle" and sim.shot.last_result):
                break
        result = dict(session.summary(), attempts=sim.shot.attempts, baskets=sim.shot.makes,
                      visual_releases=releases, phases=sorted(phases), game_states=sorted(seen),
                      peak_servo_delta_deg=max_yaw_error, peak_depth_delta=max_depth_error)
        print(result)
        if (result["presses"] != 1 or result["launches"] != 1 or result["fault"]
                or seen != {"waiting_for_ball", "ball_in", "loaded", "launched"}
                or not {"pressing", "returning", "parking"}.issubset(phases)
                or sim.shot.attempts != 1 or drive.state.shots != 1 or releases != 1
                or game["game_state"] != "waiting_for_ball" or link.driver.enabled
                or link.game.phase != "idle" or link.game.depth != 0
                or max_yaw_error > .2 or max_depth_error > .04 or sim.shot.makes != 1):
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
    parser.add_argument("--offset-mm", type=float, default=15, help="Stationary rim location")
    parser.add_argument("--phase-s", type=float, default=0., help="Offset the simulated cam cycle")
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--control-config", dest="profile", type=Path)
    parser.add_argument("--video", type=Path, help="Save a dashboard MP4")
    parser.add_argument("--raw-video", type=Path, help="Save an unannotated webcam clip")
    parser.add_argument("--log-dir", type=Path)
    check(**vars(parser.parse_args()))
