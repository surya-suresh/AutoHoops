"""Compare rev3.3 webcam observations to the simulated rig through five shots."""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT.parent / "vision_detection")]

from simulation.camera import SimulatedCamera
from simulation.sim import Simulation
from vision import VisionPipeline, draw, rig_config


def image_error(model, point, track):
    if point is None or not track or not track["observed"]:
        return None
    uv = model.project(point)[0][0]
    return float(np.linalg.norm(uv - [track["x_px"], track["y_px"]]))


def evaluate(video=None, states=None):
    sim = Simulation(overrides={"product": {"mechanism": {"enabled": True}}})
    sim.set_shooting(True)
    cam = SimulatedCamera(sim=sim, mode="external", seed=23, ground_truth=False)
    drive, shot = sim.launchers["red"], sim.shot
    pipeline = VisionPipeline(rig_config(simulated=True), masks=False)
    pipeline.cfg["prediction"]["horizon_s"] = round(shot.forecast_s, 3)
    rows, writer = [], None
    try:
        if video:
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"),
                                     cam.fps, (cam.width, cam.height))
            if not writer.isOpened():
                raise RuntimeError(f"Cannot write {video}")
        for target in (-30, -15, 0, 15, 30):
            drive.aim(target)
            for i in range(round(1.8 * cam.fps)):
                if i == round(cam.fps / 3) and not shot.release(sim.t):
                    raise RuntimeError(f"Unable to start cycle at {target} degrees")
                before = drive.state.shots
                sim.step(1 / cam.fps)
                ok, image = cam.read()
                if not ok:
                    raise RuntimeError("Missing webcam frame")
                # only the camera image and timestamp go to the tracker.
                state, _ = pipeline.process(image, cam.timestamp)
                if states is not None:
                    states.write(json.dumps(state, allow_nan=False) + "\n")
                if writer is not None:
                    writer.write(draw(image, state))

                hoop = sim.hoop_state("red")
                rig = state["rig"]
                offset = rig["hoop_offset_m"]
                rail_error = None if offset is None else 1000 * (offset - hoop["offset_m"])
                rim = hoop["rim_center_world"]
                uv = cam.model.project([rim, rim + hoop["velocity_world"] * .001])[0]
                track = state["hoop"]
                vx_error = None
                if track and track["observed"] and track["velocity_ready"]:
                    vx_error = float(track["vx_px_s"] - (uv[1, 0] - uv[0, 0]) * 1000)
                phase = shot.phase(sim.t)
                ball = shot.position(sim.t, hoop["offset_m"])
                if ball is not None:
                    ball = ball + shot.world_offset
                rows.append(dict(t_s=sim.t, yaw=drive.state.yaw_deg, angle=drive.state.lever_deg,
                                 phase=phase, released=bool(drive.state.shots > before),
                                 launcher=state["launcher"], tags=rig["status"], rail_error_mm=rail_error,
                                 rim_error=image_error(cam.model, rim, track), vx_error=vx_error,
                                 ball_error=image_error(cam.model, ball, state["ball"]),
                                 ball_seen=bool(state["ball"] and state["ball"]["observed"])))
    finally:
        cam.release()
        if writer is not None:
            writer.release()
    return rows


def summary(rows):
    def rms(values):
        return round(float(np.sqrt(np.mean(np.square(values)))), 3) if values else None

    yaw = [r["launcher"]["yaw_deg"] - r["yaw"] for r in rows if r["launcher"]["yaw_deg"] is not None]
    tag_yaw = [r["launcher"]["marker_yaw_deg"] - r["yaw"] for r in rows
               if r["launcher"].get("marker_yaw_deg") is not None]
    rim = [r["rim_error"] for r in rows if r["rim_error"] is not None]
    vx = [r["vx_error"] for r in rows if r["vx_error"] is not None]
    rail = [r["rail_error_mm"] for r in rows if r["rail_error_mm"] is not None]
    flight = [r for r in rows if r["phase"] == "in flight"]
    ball = [r["ball_error"] for r in flight if r["ball_error"] is not None]
    releases = {i for i, r in enumerate(rows) if r["released"]}
    found = {i for i, r in enumerate(rows) if r["launcher"]["lever"] == "release"}
    rest = [r for r in rows if r["angle"] < 0.1 and not r["released"]]
    press = [r for r in rows if r["angle"] >= 3]
    return dict(frames=len(rows), yaw_seen=len(yaw), yaw_rms_deg=rms(yaw),
                tag_yaw_seen=len(tag_yaw), tag_yaw_rms_deg=rms(tag_yaw),
                three_tag_frames=sum(r["tags"] == "tracked" for r in rows), rail_rms_mm=rms(rail),
                rim_seen=len(rim), rim_rms_px=rms(rim), rim_vx_rms_px_s=rms(vx),
                cup_correct=sum(r["launcher"]["ball_in_cup"] == (r["phase"] in ("loaded", "pressing"))
                                for r in rows),
                press_frames=len(press), press_correct=sum(r["launcher"]["lever"] == "press" for r in press),
                rest_frames=len(rest), rest_correct=sum(r["launcher"]["lever"] == "rest" for r in rest),
                releases=len(releases), on_time=len(found & releases), extra_releases=len(found - releases),
                flight_frames=len(flight), flight_seen=len(ball), flight_rms_px=rms(ball),
                false_balls_on_reload=sum(r["ball_seen"] and r["phase"] == "reloading" for r in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, help="Write an annotated MP4")
    parser.add_argument("--log", type=Path, help="Write per-frame comparisons as JSON")
    parser.add_argument("--states", type=Path, help="Write image-only vision states as JSONL for backend replay")
    args = parser.parse_args()
    if args.states:
        with args.states.open("w") as stream:
            samples = evaluate(args.video, stream)
    else:
        samples = evaluate(args.video)
    scores = summary(samples)
    print(json.dumps(scores, indent=2, allow_nan=False))
    if args.log:
        args.log.write_text(json.dumps(dict(summary=scores, rows=samples), allow_nan=False, indent=2))
