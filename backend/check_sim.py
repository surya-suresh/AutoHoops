"""Run the Pico logic in a rendered feedback loop without a serial device."""
import argparse
from pathlib import Path
import sys

from .host import CamPolicy, DryRun, RailPolicy, VisionController

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "autohoops-sim"), str(ROOT / "vision_detection")]
from simulation.camera import SimulatedCamera
from simulation.sim import Simulation
from vision import VisionPipeline, rig_config


def check(moving=False, offset_mm=15):
    sim = Simulation(overrides={"product": {"mechanism": {"enabled": True}}})
    if not moving:
        sim.set_manual_position(offset_mm / 1000)
    sim.set_shooting(True)
    cam = SimulatedCamera(sim=sim, mode="external", seed=23, ground_truth=False)
    cfg = rig_config(simulated=True)
    cfg["prediction"]["horizon_s"] = .706
    vision = VisionPipeline(cfg)
    link = DryRun()
    host = VisionController(link, CamPolicy() if moving else RailPolicy(cfg["camera"]))
    drive = sim.launchers["red"]
    armed = False
    releases = 0
    max_yaw_error = max_depth_error = 0.
    try:
        for i in range(round(6 * cam.fps)):
            sim.step(1 / cam.fps)
            ok, image = cam.read()
            if not ok:
                raise RuntimeError("No simulated webcam frame")
            state, _ = vision.process(image, cam.timestamp)
            releases += int(state["launcher"]["lever"] == "release")
            if not armed and state["prediction"] and state["rig"]["status"] == "tracked":
                armed = host.arm()
            previous = host.phase
            phase = host.update(state, cam.timestamp)
            if phase != previous:
                print(f"{cam.timestamp:.3f}s   {phase}   target {host.target}")
            # The two engines use the same nominal slew rates. Drive the sim
            # with accepted commands, then compare the independent trajectories.
            drive.aim(link.game.target)
            if phase == "pressing" and previous != phase:
                if not sim.shot.release(sim.t):
                    raise RuntimeError("Sim rejected the accepted press")
            depth = (drive.state.cam_deg - drive.park) / (drive.end - drive.park)
            max_yaw_error = max(max_yaw_error, abs(drive.state.yaw_deg - link.game.yaw))
            max_depth_error = max(max_depth_error, abs(depth - link.game.depth))
            if armed and phase == "idle" and sim.shot.last_result:
                break
    finally:
        host.stop()
        cam.release()
    print(f"{i + 1} frames, {sim.shot.attempts} attempts, {sim.shot.makes} baskets, "
          f"{releases} visual releases, peak servo differences {max_yaw_error:.3f} deg "
          f"and {max_depth_error:.1%} of press travel")
    if (sim.shot.attempts != 1 or releases != 1 or link.driver.enabled
            or link.game.phase != "idle" or link.game.depth != 0
            or max_yaw_error > .2 or max_depth_error > .04 or sim.shot.makes != 1):
        raise RuntimeError("Closed-loop check failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--moving", action="store_true", help="Use the measured moving hoop instead")
    parser.add_argument("--offset-mm", type=float, default=15, help="Stationary rim location")
    args = parser.parse_args()
    check(args.moving, args.offset_mm)
