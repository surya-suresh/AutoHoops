"""SimulatedCamera: a simulated USB webcam with a cv2.VideoCapture-style API.

    cam = SimulatedCamera(config="configs/camera.yaml")
    ok, frame = cam.read()     # BGR uint8
    gt = cam.ground_truth      # labels for that frame
    cam.release()

Modes:
    deterministic  frame k is taken at t0 + k / fps; same seed -> same output
    realtime       paced by the wall clock; frames are dropped if the reader is slow
    external       something else (e.g. the viewer) owns the clock
"""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import numpy as np
import cv2

from .config import load_yaml, deep_update, resolve, save_yaml
from .camera_model import CameraModel
from .sensor import WebcamSensor
from .ground_truth import GroundTruth, to_jsonable, draw_overlay
from .renderer import SEMANTIC_IDS


class SimulatedCamera:
    def __init__(self, config="configs/camera.yaml", sim=None, mode: str = "deterministic",
                 quality: str | None = None, seed: int | None = None, ground_truth: bool | dict = True,
                 color: str = "bgr", overrides: dict | None = None, start_time: float = 0.0,
                 simulation_kwargs: dict | None = None):
        if sim is None:
            from .sim import Simulation
            sim = Simulation(quality=quality, seed=seed, **(simulation_kwargs or {}))
            self._owns_sim = True
        else:
            self._owns_sim = False
        self.sim = sim
        self.cfg = load_yaml(config)
        rig_pose = self.cfg.pop("mechanism_pose", None)
        if sim.launchers and rig_pose:
            self.cfg["pose"] = rig_pose
        deep_update(self.cfg, overrides)
        if seed is not None:
            self.cfg.setdefault("sensor", {}).setdefault("noise", {})["seed"] = int(seed)
        self.mode = mode
        self.color = color
        self.model = CameraModel.from_config(self.cfg)
        self.sensor = WebcamSensor(self.cfg.get("sensor", {}), self.model.width, self.model.height, (self.model.cx, self.model.cy))
        gt_opts = ground_truth if isinstance(ground_truth, dict) else {}
        self.gt_enabled = bool(ground_truth)
        self.gt = GroundTruth(sim, gt_opts)
        self._plan = None
        self._plan_key = None
        self._opened = True
        self.frame_index = 0
        self.dropped_frames = 0
        self.t0 = float(start_time)
        if mode != "external":
            self.sim.set_time(self.t0)
        self._wall0 = None
        self._sim_slot = 0
        self._skip_step = False
        self.last_frame = None
        self.last_ground_truth = None
        self.last_timestamp = None
        self.last_meta = {}
        self._grabbed = None
        self._recorder = None
        self.timings = {}

    # ------------------------------------------------------------- properties
    @property
    def fps(self):
        return float(self.cfg.get("fps", 30.0))

    @property
    def width(self):
        return self.model.width

    @property
    def height(self):
        return self.model.height

    @property
    def K(self):
        return self.model.K

    @property
    def dist_coeffs(self):
        return self.model.dist.copy()

    @property
    def ground_truth(self):
        return self.last_ground_truth

    @property
    def timestamp(self):
        return self.last_timestamp

    def isOpened(self):
        return self._opened

    def release(self):
        self.stop_recording()
        self._opened = False

    # ----------------------------------------------------------- configuration
    def configure(self, changes: dict):
        """Deep-merge config changes (same schema as camera.yaml) and rebuild the model."""
        deep_update(self.cfg, changes)
        self.model = CameraModel.from_config(self.cfg)
        self.sensor.configure(self.cfg.get("sensor", {}), self.model.width, self.model.height, (self.model.cx, self.model.cy))
        self._plan_key = None

    def set_resolution(self, width, height):
        self.configure({"resolution": [int(width), int(height)]})

    def set_pose(self, position, target=None, roll_deg=0.0, yaw_deg=None, pitch_deg=None):
        if target is not None:
            self.configure({"pose": {"mode": "look_at", "position": list(map(float, position)), "target": list(map(float, target)), "roll_deg": float(roll_deg)}})
        else:
            self.configure({"pose": {"mode": "ypr", "position": list(map(float, position)), "yaw_deg": float(yaw_deg),
                                     "pitch_deg": float(pitch_deg), "roll_deg": float(roll_deg)}})

    def set_model(self, model: CameraModel):
        """Use an explicit CameraModel (e.g. one edited in the GUI)."""
        self.model = model
        self.sensor.configure(None, model.width, model.height, (model.cx, model.cy))
        self._plan_key = None

    def save_config(self, path):
        save_yaml(self.cfg, path)

    def describe(self):
        d = self.model.describe()
        d["mode"] = self.mode
        d["fps"] = self.fps
        return d

    # ------------------------------------------------------------------- clock
    def reset(self, seed: int | None = None, start_time: float | None = None):
        """Rewind to frame 0 (and optionally reseed noise + motion)."""
        if seed is not None:
            self.cfg.setdefault("sensor", {}).setdefault("noise", {})["seed"] = int(seed)
            self.sensor.configure(self.cfg.get("sensor", {}))
            self.sim.reset(seed)
        elif self.mode != "external":
            self.sim.reset()
        if start_time is not None:
            self.t0 = float(start_time)
        if self.mode != "external":
            self.sim.set_time(self.t0)
        self.sensor.reset()
        self.frame_index = 0
        self.dropped_frames = 0
        self._wall0 = None

    def _advance_clock(self):
        dt = 1.0 / self.fps
        if self.mode == "deterministic":
            if self.frame_index > 0 and not self._skip_step:
                self.sim.step(dt)
            self._skip_step = False
        elif self.mode == "realtime":
            now = time.perf_counter()
            if self._wall0 is None:
                self._wall0 = now
                return
            # next slot strictly after the last delivered frame
            due = self._wall0 + self.frame_index * dt
            if now < due:
                time.sleep(due - now)
                now = time.perf_counter()
            slot = int(np.floor((now - self._wall0) / dt + 1e-9))
            slot = max(slot, self.frame_index)
            self.dropped_frames += slot - self.frame_index
            steps = slot - self._sim_slot
            if steps > 0:
                self.sim.step(steps * dt)
            self._sim_slot = slot
            self.frame_index = slot
        # external: someone else advances the simulation

    # --------------------------------------------------------------- rendering
    def _render_plan(self):
        m = self.model
        key = (m.width, m.height, m.fx, m.fy, m.cx, m.cy, tuple(m.dist))
        if key != self._plan_key:
            self._plan = m.render_plan()
            self._plan_key = key
        return self._plan

    def _render_linear(self):
        r = self.sim.renderer
        m = self.model
        plan = self._render_plan()
        ssaa = int(self.sim.quality.get("ssaa", 1))
        mb = self.cfg.get("sensor", {}).get("motion_blur", {}) or {}
        shot = self.sim.shot
        moving = self.sim.motor_on or (shot is not None and shot.phase(self.sim.t) in ("pressing", "in flight"))
        n_sub = int(mb.get("samples", 1)) if mb.get("enabled", False) and moving and not self.sim.paused else 1
        if n_sub <= 1:
            img = r.render_linear(m, plan["width"], plan["height"], plan["K"], ssaa)
        else:
            T = float(mb.get("exposure_time_s", 0.012))
            offs = (np.arange(n_sub) + 0.5) / n_sub * T - T / 2   # centred on the frame timestamp
            acc = None
            for dtau in offs:
                self.sim.apply(dtau)
                im = r.render_linear(m, plan["width"], plan["height"], plan["K"], ssaa)
                acc = im if acc is None else acc + im
            img = acc / n_sub
            self.sim.apply()
        if plan["map1"] is not None:
            img = cv2.remap(img, plan["map1"], plan["map2"], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        return img

    def _plan_valid(self, plan):
        """Plan-space mask of pixels that land in the output image (all True without distortion)."""
        if plan.get("valid") is None and plan["map1"] is not None:
            v = np.zeros((plan["height"], plan["width"]), np.uint8)
            xs = np.clip(np.rint(plan["map_x"]).astype(np.int32), 0, plan["width"] - 1)
            ys = np.clip(np.rint(plan["map_y"]).astype(np.int32), 0, plan["height"] - 1)
            v[ys, xs] = 1
            plan["valid"] = cv2.dilate(v, np.ones((3, 3), np.uint8)).astype(bool)
        return plan.get("valid")

    def _render_gt_maps(self):
        """Semantic mask + depth (output geometry) and per-side rim visibility counts."""
        r = self.sim.renderer
        m = self.model
        plan = self._render_plan()
        Wp, Hp, Kp = plan["width"], plan["height"], plan["K"]
        o = self.gt.opt
        if not (o.get("masks", True) or o.get("depth", True)):
            return None, None, {}
        sem_p, depth_p = r.render_ids_depth(m, Wp, Hp, Kp)
        stats = {}
        if o.get("masks", True) and o.get("amodal_masks", True):
            valid = self._plan_valid(plan)
            for side in o["sides"]:
                rid = SEMANTIC_IDS[f"rim_{side}"]
                pts = self.gt.rim_world_samples(side)
                Xc = m.world_to_cam(pts)
                if np.any(Xc[:, 2] <= m.near):
                    stats[side] = None
                    continue
                u = Kp[0, 0] * Xc[:, 0] / Xc[:, 2] + Kp[0, 2]
                v = Kp[1, 1] * Xc[:, 1] / Xc[:, 2] + Kp[1, 2]
                x0, y0 = max(int(np.floor(u.min())) - 2, 0), max(int(np.floor(v.min())) - 2, 0)
                x1, y1 = min(int(np.ceil(u.max())) + 3, Wp), min(int(np.ceil(v.max())) + 3, Hp)
                if x1 <= x0 or y1 <= y0:
                    stats[side] = {"amodal_px": 0, "visible_px": 0}
                    continue
                ids = r.render_ids_roi(m, Kp, (x0, y0, x1 - x0, y1 - y0), only={rid})
                am = ids == rid
                vi = sem_p[y0:y1, x0:x1] == rid
                if valid is not None:
                    vv = valid[y0:y1, x0:x1]
                    am &= vv
                    vi &= vv
                stats[side] = {"amodal_px": int(am.sum()), "visible_px": int((vi & am).sum())}

        def warp(a, fill):
            if plan["map1"] is None:
                return a
            return cv2.remap(a, plan["map1"], plan["map2"], cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=fill)
        sem = warp(sem_p, 0) if o.get("masks", True) else None
        depth = warp(depth_p, float("inf")) if o.get("depth", True) else None
        return sem, depth, stats

    def grab(self) -> bool:
        if not self._opened:
            return False
        if self.mode == "realtime" and self._wall0 is None:
            self._sim_slot = 0
        self._advance_clock()
        t_cap = self.sim.t
        tic = time.perf_counter()
        lin = self._render_linear()
        t1 = time.perf_counter()
        img, meta = self.sensor.process(lin, self.frame_index, output=self.color)
        t2 = time.perf_counter()
        gt = None
        if self.gt_enabled:
            sem, depth, amodal = self._render_gt_maps()
            gt = self.gt.compute(self.model, self.frame_index, t_cap, sem, depth, amodal)
            if sem is not None:
                gt["masks"] = {"semantic": sem, "ids": SEMANTIC_IDS}
            if depth is not None:
                gt["depth"] = depth
            gt["sensor"] = meta
        t3 = time.perf_counter()
        self.timings = {"render_ms": (t1 - tic) * 1e3, "sensor_ms": (t2 - t1) * 1e3, "ground_truth_ms": (t3 - t2) * 1e3,
                        "total_ms": (t3 - tic) * 1e3}
        self._grabbed = (img, gt, t_cap, self.frame_index, meta)
        self.frame_index += 1
        return True

    def retrieve(self):
        if self._grabbed is None:
            return False, None
        img, gt, t, k, meta = self._grabbed
        self.last_frame, self.last_ground_truth, self.last_timestamp, self.last_meta = img, gt, t, meta
        self.sequence = k
        if self._recorder is not None:
            self._recorder.write(img, gt, self.color)
        return True, img

    def read(self):
        """(ok, frame) like cv2.VideoCapture.read(). Ground truth: ``cam.ground_truth``."""
        if not self.grab():
            return False, None
        return self.retrieve()

    def read_with_ground_truth(self):
        ok, img = self.read()
        return ok, img, self.last_ground_truth

    def frames(self, n: int | None = None):
        """Generator of (frame, ground_truth) for live streaming loops."""
        k = 0
        while self._opened and (n is None or k < n):
            ok, img = self.read()
            if not ok:
                return
            yield img, self.last_ground_truth
            k += 1

    # ------------------------------------------------------ cv2-style get/set
    def get(self, prop):
        m = {
            cv2.CAP_PROP_FRAME_WIDTH: self.width, cv2.CAP_PROP_FRAME_HEIGHT: self.height, cv2.CAP_PROP_FPS: self.fps,
            cv2.CAP_PROP_POS_FRAMES: self.frame_index, cv2.CAP_PROP_POS_MSEC: self.sim.t * 1000.0,
            cv2.CAP_PROP_EXPOSURE: self.cfg.get("sensor", {}).get("exposure_ev", 0.0),
            cv2.CAP_PROP_AUTO_EXPOSURE: 1.0 if self.cfg.get("sensor", {}).get("auto_exposure") else 0.0,
            cv2.CAP_PROP_AUTO_WB: 1.0 if self.cfg.get("sensor", {}).get("white_balance", {}).get("mode") == "auto" else 0.0,
            cv2.CAP_PROP_WB_TEMPERATURE: self.cfg.get("sensor", {}).get("white_balance", {}).get("temperature_k", 0),
        }
        return float(m.get(prop, 0.0))

    def set(self, prop, value) -> bool:
        if prop == cv2.CAP_PROP_FRAME_WIDTH:
            self.set_resolution(int(value), int(round(int(value) * self.height / self.width)))
        elif prop == cv2.CAP_PROP_FRAME_HEIGHT:
            self.set_resolution(self.width, int(value))
        elif prop == cv2.CAP_PROP_FPS:
            self.cfg["fps"] = float(value)
        elif prop == cv2.CAP_PROP_EXPOSURE:
            self.configure({"sensor": {"exposure_ev": float(value)}})
        elif prop == cv2.CAP_PROP_AUTO_EXPOSURE:
            self.configure({"sensor": {"auto_exposure": bool(value)}})
        elif prop == cv2.CAP_PROP_AUTO_WB:
            self.configure({"sensor": {"white_balance": {"mode": "auto" if value else "fixed"}}})
        elif prop == cv2.CAP_PROP_WB_TEMPERATURE:
            self.configure({"sensor": {"white_balance": {"mode": "fixed", "temperature_k": float(value)}}})
        elif prop == cv2.CAP_PROP_POS_FRAMES and self.mode == "deterministic":
            self.reset()
            self.sim.set_time(self.t0 + int(value) / self.fps)
            self.frame_index = int(value)
            self._skip_step = True
        else:
            return False
        return True

    # ---------------------------------------------------------------- output
    def overlay(self, img=None, gt=None, **kw):
        img = self.last_frame if img is None else img
        gt = self.last_ground_truth if gt is None else gt
        if self.color == "rgb":
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        return draw_overlay(img, gt, **kw)

    def start_recording(self, path, ground_truth=True, masks=False):
        self.stop_recording()
        self._recorder = Recorder(path, self.width, self.height, self.fps, ground_truth, masks, self.describe())

    def stop_recording(self):
        if self._recorder is not None:
            self._recorder.close()
            self._recorder = None

    def export_sequence(self, out_dir, n_frames: int, ext="png", masks=True, depth=False, overlay=False):
        """Write n frames as an image sequence plus per-frame ground truth (JSON lines)."""
        out = resolve(out_dir)
        (out / "images").mkdir(parents=True, exist_ok=True)
        if masks:
            (out / "masks").mkdir(exist_ok=True)
        if depth:
            (out / "depth").mkdir(exist_ok=True)
        if overlay:
            (out / "overlay").mkdir(exist_ok=True)
        with open(out / "camera.json", "w") as f:
            json.dump(self.describe(), f, indent=1)
        with open(out / "ground_truth.jsonl", "w") as f:
            for i in range(n_frames):
                ok, img = self.read()
                gt = self.last_ground_truth
                bgr = img if self.color == "bgr" else cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                name = f"{self.sequence:06d}"
                cv2.imwrite(str(out / "images" / f"{name}.{ext}"), bgr)
                if gt is not None:
                    if masks and gt.get("masks") is not None:
                        cv2.imwrite(str(out / "masks" / f"{name}.png"), gt["masks"]["semantic"])
                    if depth and gt.get("depth") is not None:
                        d = gt["depth"].copy()
                        d[~np.isfinite(d)] = 0
                        cv2.imwrite(str(out / "depth" / f"{name}.png"), np.clip(d * 10000, 0, 65535).astype(np.uint16))
                    if overlay:
                        cv2.imwrite(str(out / "overlay" / f"{name}.jpg"), draw_overlay(bgr, gt))
                    rec = to_jsonable(gt)
                    rec["image"] = f"images/{name}.{ext}"
                    f.write(json.dumps(rec) + "\n")
        return out


class Recorder:
    """MP4 video + JSON-lines ground truth recorder."""

    def __init__(self, path, W, H, fps, ground_truth=True, masks=False, camera_info=None):
        self.path = resolve(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.vw = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
        self.gt_f = open(self.path.with_suffix(".jsonl"), "w") if ground_truth else None
        self.mask_dir = None
        if masks:
            self.mask_dir = self.path.with_suffix("")
            self.mask_dir = self.mask_dir.parent / (self.mask_dir.name + "_masks")
            self.mask_dir.mkdir(exist_ok=True)
        if camera_info is not None:
            with open(self.path.with_suffix(".camera.json"), "w") as f:
                json.dump(camera_info, f, indent=1)
        self.n = 0

    def write(self, img, gt, color="bgr"):
        bgr = img if color == "bgr" else cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        self.vw.write(bgr)
        if self.gt_f is not None and gt is not None:
            self.gt_f.write(json.dumps(to_jsonable(gt)) + "\n")
        if self.mask_dir is not None and gt is not None and gt.get("masks") is not None:
            cv2.imwrite(str(self.mask_dir / f"{self.n:06d}.png"), gt["masks"]["semantic"])
        self.n += 1

    def close(self):
        self.vw.release()
        if self.gt_f:
            self.gt_f.close()
