"""Run the simulated webcam without a window and publish frames over shared
memory. Read them with examples/live_client.py.

    .venv/bin/python scripts/webcam_server.py [--mode realtime|deterministic] [--preset realistic --seed 3]
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from simulation.camera import SimulatedCamera
from simulation.sim import Simulation
from simulation.live import FramePublisher
from simulation.ground_truth import to_jsonable
from simulation.config import load_yaml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/camera.yaml")
    ap.add_argument("--mode", default="realtime", choices=["realtime", "deterministic"])
    ap.add_argument("--name", default="autohoops_cam")
    ap.add_argument("--preset", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--full-gt", action="store_true", help="also compute masks/depth/visibility (slower)")
    ap.add_argument("--frames", type=int, default=0)
    ap.add_argument("--mechanism", action="store_true", help="fit the red rig and load its cup")
    a = ap.parse_args()
    sim = Simulation(overrides={"product": {"mechanism": {"enabled": True}}} if a.mechanism else None)
    if a.mechanism:
        sim.set_shooting(True)
    gt = {"masks": True, "depth": False} if a.full_gt else {"masks": False, "depth": False}
    cam = SimulatedCamera(a.config, sim=sim, mode=a.mode, ground_truth=gt)
    if a.preset:
        from simulation.randomization import Randomizer
        env, cc, mot = Randomizer(a.preset).sample(a.seed, load_yaml("configs/environment.yaml"), cam.cfg, load_yaml("configs/hoop_motion.yaml"))
        sim.set_environment_config(env, a.seed)
        sim.set_motion_config(mot)
        cam.cfg = cc
        cam.configure({})
        cam.reset()
    pub = FramePublisher(a.name, max(1920, cam.width), max(1080, cam.height))
    print(f"publishing {cam.width}x{cam.height} @ {cam.fps} fps to shared memory '{a.name}' (Ctrl-C to stop)")
    n, t0 = 0, time.time()
    try:
        while not a.frames or n < a.frames:
            ok, img = cam.read()
            pub.publish(img, cam.timestamp, cam.sequence, to_jsonable(cam.ground_truth) if cam.ground_truth else None)
            n += 1
            if n % 150 == 0:
                print(f"{n} frames, {n / (time.time() - t0):.1f} fps, dropped {cam.dropped_frames}")
    except KeyboardInterrupt:
        pass
    finally:
        pub.close()


if __name__ == "__main__":
    main()
