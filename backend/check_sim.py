"""Exercise the full image-to-servo loop without opening a physical port."""
import argparse
from pathlib import Path
import sys

from .config import ROOT, load_config, vision_config, vision_module
from .replay import Mechanism, RunLog
from .stream import Observation


def check(moving=False, offset_mm=15, *, profile=None, phase_s=0., video=None, raw_video=None,
          log_dir=None, seed=23, cancel_at=None):
    sys.path.insert(0, str(ROOT / "autohoops-sim"))
    from simulation.camera import SimulatedCamera
    from simulation.sim import Simulation

    if cancel_at not in (None, "aiming"):
        raise ValueError("Use --cancel-at aiming to check recovery before release")
    cfg = load_config("sim", profile)
    vision = vision_module()
    v = vision_config(cfg, True)
    pipeline = vision.VisionPipeline(v, masks=False)
    sim = Simulation(overrides={"product": {"mechanism": {"enabled": True}},
                                "motion": {"time_offset_s": phase_s}})
    if not moving:
        sim.set_manual_position(offset_mm / 1000)
    sim.set_shooting(True)
    camera = SimulatedCamera(sim=sim, mode="external", seed=seed, ground_truth=False,
                             overrides={"fps": cfg["camera"]["fps"]})
    log = RunLog(dict(control=cfg, vision=v, moving=moving, phase_s=phase_s,
                      seed=seed, offset_mm=offset_mm, cancel_at=cancel_at), log_dir)
    session = Mechanism(sim, cfg, log)
    station = session.station
    drive = sim.launchers["red"]
    releases = preload_frames = 0
    cancelled = False
    release_delay_ms = None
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
            item = Observation(i, camera.timestamp, camera.timestamp, image)
            item.state, _ = pipeline.process(image, item.t_s)
            launcher = item.state["launcher"]
            preload_frames += int(launcher["preload_observed"])
            # at 60 Hz the lever can visibly return a frame before the cup clears.
            releases += int(launcher["lever"] == "release" and launcher["ball_in_cup"] is not True)
            cancel = bool(cancel_at and not cancelled and station.phase == "loaded")
            session.step(item, cancel)
            cancelled |= cancel
            if video:
                record(video, session.render(item, vision.draw))
            if raw_video:
                record(raw_video, image)

            if station.action == "F":
                release_delay_ms = 1000 * (sim.shot.fired_at - sim.t)
            if ((cancelled or sim.shot.last_result) and station.phase == "rest"
                    and drive.state.phase == "parked" and (cancelled or not station.need_empty)):
                break

        result = dict(session.summary(), attempts=sim.shot.attempts, baskets=sim.shot.makes,
                      launches=drive.state.shots, visual_releases=releases,
                      preload_frames=preload_frames, cancelled=cancelled, release_delay_ms=release_delay_ms)
        print(result, station.reason)
        required = {"rest", "preloading", "settling", "loaded", "returning", "parking"}
        if not cancel_at:
            required.update(("firing", "fired"))
        expected = 0 if cancel_at else 1
        counts = (station.shots, sim.shot.attempts, sim.shot.makes, drive.state.shots, releases)
        if (cancelled != bool(cancel_at) or not required <= session.phases
                or any(n != expected for n in counts) or preload_frames < 3
                or (not cancelled and station.need_empty)
                or launcher["ball_in_cup"] is not cancelled or launcher["lever"] != "rest"
                or station.phase != "rest" or drive.state.phase != "parked"
                or session.port.device.stopped or station.press_us != station.stroke.rest):
            raise RuntimeError("Closed-loop check failed")
        return result
    finally:
        session.close()
        camera.release()
        for writer in writers.values():
            writer.release()
        log.close(result or session.summary())
        if log.path:
            print("Log", log.path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--moving", action="store_true", help="Use the measured moving hoop")
    parser.add_argument("--no-red-rim", action="store_true", help="Compatibility flag. Rig tracking always uses ArUco.")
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
    options = vars(parser.parse_args())
    options.pop("no_red_rim")
    check(**options)
