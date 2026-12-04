"""Score a hoop detector against the simulator's labels.

    .venv/bin/python examples/evaluate_detector.py --preset realistic --scenes 5
    .venv/bin/python examples/evaluate_detector.py --detector mypkg.mydet:detect

A detector is any function detect(frame_bgr) -> {"center": (u, v), "bbox": [x0, y0, x1, y1]} or None.
Reports detection rate, false positives, centre error (px and mm), bbox IoU,
success rate, tracking, velocity and prediction error, and writes a report
and plots to --out.
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "examples"))

import numpy as np
import cv2

from simulation.sim import Simulation
from simulation.camera import SimulatedCamera
from simulation.randomization import Randomizer
from simulation.config import load_yaml


class AlphaBetaTracker:
    """Constant-velocity alpha-beta filter in the image plane (a minimal tracker baseline)."""

    def __init__(self, alpha=0.6, beta=0.15, max_coast=6):
        self.a, self.b, self.max_coast = alpha, beta, max_coast
        self.x = None
        self.v = np.zeros(2)
        self.coast = 0

    def update(self, z, dt):
        if self.x is None:
            if z is not None:
                self.x = np.array(z, float)
            return self.x, self.v
        xp = self.x + self.v * dt
        if z is None:
            self.coast += 1
            self.x = xp
            if self.coast > self.max_coast:
                self.x, self.v, self.coast = None, np.zeros(2), 0
            return self.x, self.v
        self.coast = 0
        r = np.asarray(z, float) - xp
        self.x = xp + self.a * r
        self.v = self.v + self.b * r / dt
        return self.x, self.v

    def predict(self, h):
        return None if self.x is None else self.x + self.v * h


def iou(a, b):
    if a is None or b is None:
        return None
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def load_detector(spec):
    mod, fn = spec.split(":")
    return getattr(importlib.import_module(mod), fn)


def run_scene(cam, detect, n_frames, side, horizons, success_px):
    fps = cam.fps
    dt = 1.0 / fps
    trk = AlphaBetaTracker()
    rows = []
    for k in range(n_frames):
        ok, img = cam.read()
        g = cam.ground_truth["hoops"][side]
        d = detect(img)
        c_gt = np.array(g["rim_center_image"])
        vis = (g.get("rim_visible_fraction") or 0) >= 0.3 and g["rim_center_in_frame"]
        x, v = trk.update(None if d is None else d["center"], dt)
        preds = {h: trk.predict(h) for h in horizons}
        rows.append({"k": k, "t": cam.timestamp, "visible": vis, "gt": c_gt, "gt_v": np.array(g["velocity_image_pxps"]),
                     "depth": g["rim_center_depth_m"], "fx": cam.model.fx,
                     "det": None if d is None else np.array(d["center"], float),
                     "bbox": None if d is None else d.get("bbox"), "gt_bbox": g.get("bbox_rim_visible"),
                     "trk": None if x is None else x.copy(), "trk_v": v.copy(), "pred": preds})
    # metrics
    vis_rows = [r for r in rows if r["visible"]]
    inv_rows = [r for r in rows if not r["visible"]]
    det_vis = [r for r in vis_rows if r["det"] is not None]
    err = np.array([np.linalg.norm(r["det"] - r["gt"]) for r in det_vis]) if det_vis else np.array([])
    err_mm = np.array([np.linalg.norm(r["det"] - r["gt"]) * r["depth"] / r["fx"] * 1000 for r in det_vis]) if det_vis else np.array([])
    ious = [iou(r["bbox"], r["gt_bbox"]) for r in det_vis if r["bbox"] is not None and r["gt_bbox"] is not None]
    succ = 0
    for r in vis_rows:
        if r["det"] is None:
            continue
        e = np.linalg.norm(r["det"] - r["gt"])
        io = iou(r["bbox"], r["gt_bbox"]) if r["bbox"] is not None and r["gt_bbox"] is not None else 1.0
        succ += int(e <= success_px and io >= 0.5)
    warm = 5
    trk_rows = [r for r in vis_rows if r["trk"] is not None and r["k"] >= warm]
    trk_err = np.array([np.linalg.norm(r["trk"] - r["gt"]) for r in trk_rows])
    vel_err = np.array([np.linalg.norm(r["trk_v"] - r["gt_v"]) for r in trk_rows])
    pred_err = {}
    for h in horizons:
        kh = int(round(h * fps))
        e = [np.linalg.norm(r["pred"][h] - rows[r["k"] + kh]["gt"]) for r in trk_rows
             if r["pred"][h] is not None and r["k"] + kh < len(rows) and rows[r["k"] + kh]["visible"]]
        pred_err[f"{h:.3f}s"] = _stats(np.array(e))
    m = {
        "frames": len(rows), "visible_frames": len(vis_rows),
        "detection_rate": len(det_vis) / max(len(vis_rows), 1),
        "false_positive_rate": sum(r["det"] is not None for r in inv_rows) / max(len(inv_rows), 1) if inv_rows else None,
        "center_error_px": _stats(err), "center_error_mm": _stats(err_mm),
        "bbox_iou_mean": float(np.mean(ious)) if ious else None,
        "success_rate": succ / max(len(vis_rows), 1),
        "tracking_error_px": _stats(trk_err), "velocity_error_pxps": _stats(vel_err),
        "prediction_error_px": pred_err,
    }
    return m, rows


def _stats(a):
    if a is None or len(a) == 0:
        return None
    return {"mean": float(a.mean()), "median": float(np.median(a)), "p90": float(np.percentile(a, 90)), "max": float(a.max()), "n": int(len(a))}


def plot_scene(rows, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = np.array([r["t"] for r in rows])
    gt = np.array([r["gt"] for r in rows])
    det = np.array([r["det"] if r["det"] is not None else [np.nan, np.nan] for r in rows])
    trk = np.array([r["trk"] if r["trk"] is not None else [np.nan, np.nan] for r in rows])
    fig, ax = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    ax[0].plot(t, gt[:, 0], "k-", lw=2, label="GT projected rim centre")
    ax[0].plot(t, det[:, 0], ".", ms=4, color="tab:red", label="detection")
    ax[0].plot(t, trk[:, 0], "-", lw=1, color="tab:blue", label="alpha-beta track")
    ax[0].set_ylabel("u (px)")
    ax[0].legend(loc="upper right", fontsize=8)
    ax[1].plot(t, np.linalg.norm(det - gt, axis=1), ".", ms=4, color="tab:red", label="detection error")
    ax[1].plot(t, np.linalg.norm(trk - gt, axis=1), "-", lw=1, color="tab:blue", label="track error")
    ax[1].set_ylabel("error (px)")
    ax[1].legend(loc="upper right", fontsize=8)
    gv = np.array([r["gt_v"][0] for r in rows])
    tv = np.array([r["trk_v"][0] if r["trk"] is not None else np.nan for r in rows])
    ax[2].plot(t, gv, "k-", lw=2, label="GT du/dt")
    ax[2].plot(t, tv, "-", color="tab:blue", lw=1, label="track du/dt")
    ax[2].set_ylabel("u velocity (px/s)")
    ax[2].set_xlabel("simulation time (s)")
    ax[2].legend(loc="upper right", fontsize=8)
    vis = np.array([r["visible"] for r in rows])
    for a_ in ax:
        a_.fill_between(t, 0, 1, where=~vis, transform=a_.get_xaxis_transform(), color="0.85", alpha=0.6, lw=0)
        a_.grid(alpha=0.3)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--detector", default="simple_hoop_detector:detect")
    ap.add_argument("--preset", default=None, help="baseline | realistic | stress (default: unrandomised configs)")
    ap.add_argument("--scenes", type=int, default=1)
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--side", default="red")
    ap.add_argument("--success-px", type=float, default=5.0)
    ap.add_argument("--horizons", default="0.1,0.25")
    ap.add_argument("--out", default="outputs/evaluation")
    a = ap.parse_args(argv)
    horizons = [float(h) for h in a.horizons.split(",")]
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    detect = load_detector(a.detector)

    sim = Simulation()
    cam = SimulatedCamera("configs/camera.yaml", sim=sim, mode="deterministic",
                          ground_truth={"sides": [a.side], "target_side": a.side, "depth": False})
    base = (load_yaml("configs/environment.yaml"), load_yaml("configs/camera.yaml"), load_yaml("configs/hoop_motion.yaml"))
    rz = Randomizer(a.preset) if a.preset else None
    per_scene, all_rows = [], []
    for si in range(a.scenes):
        if rz is not None:
            seed = a.seed * 100003 + si
            env, camcfg, mot = rz.sample(seed, *base)
            sim.set_environment_config(env, seed)
            sim.set_motion_config(mot)
            cam.cfg = camcfg
            cam.configure({})
        cam.reset(start_time=0.0)
        m, rows = run_scene(cam, detect, a.frames, a.side, horizons, a.success_px)
        m["scene"] = si
        if rz is not None:
            m["factors"] = rz.describe(seed, env, camcfg, mot)
        per_scene.append(m)
        all_rows += rows
        plot_scene(rows, out / f"scene_{si:03d}.png", f"{a.detector} | {a.preset or 'default'} scene {si}")
        ce = m["center_error_px"]
        print(f"scene {si}: det rate {m['detection_rate']:.2f}  success {m['success_rate']:.2f}  "
              f"centre err {('%.2f' % ce['median']) if ce else 'n/a'} px (median)")
    # pooled
    vis = [r for r in all_rows if r["visible"]]
    det = [r for r in vis if r["det"] is not None]
    pooled = {
        "detector": a.detector, "preset": a.preset or "default", "scenes": a.scenes, "frames": len(all_rows),
        "detection_rate": len(det) / max(len(vis), 1),
        "success_rate": float(np.mean([m["success_rate"] for m in per_scene])),
        "center_error_px": _stats(np.array([np.linalg.norm(r["det"] - r["gt"]) for r in det])),
        "per_scene": per_scene,
    }
    with open(out / "report.json", "w") as f:
        json.dump(pooled, f, indent=1)
    lines = [f"# Detector evaluation: `{a.detector}`", "",
             f"Preset: **{pooled['preset']}**, scenes: {a.scenes}, frames: {len(all_rows)} (deterministic simulator, seed {a.seed}).", "",
             "| scene | det. rate | FP rate | centre err median / p90 (px) | err median (mm) | bbox IoU | success | track err (px) | vel. err (px/s) | " +
             " | ".join(f"pred {h:g}s (px)" for h in horizons) + " |",
             "|" + "---|" * (9 + len(horizons))]
    for m in per_scene:
        ce, cm, te, ve = m["center_error_px"], m["center_error_mm"], m["tracking_error_px"], m["velocity_error_pxps"]
        f2 = lambda s, k="median": "-" if s is None else f"{s[k]:.2f}"
        lines.append(f"| {m['scene']} | {m['detection_rate']:.2f} | {'-' if m['false_positive_rate'] is None else '%.2f' % m['false_positive_rate']} | "
                     f"{f2(ce)} / {f2(ce, 'p90')} | {f2(cm)} | {'-' if m['bbox_iou_mean'] is None else '%.2f' % m['bbox_iou_mean']} | "
                     f"{m['success_rate']:.2f} | {f2(te)} | {f2(ve)} | " +
                     " | ".join(f2(m["prediction_error_px"][f"{h:.3f}s"]) for h in horizons) + " |")
    lines += ["", "Centre error is measured against the GT *projected 3D rim centre* (not the bbox centre).",
              "Frames where the rim is < 30 % visible or its centre is out of frame count as negatives (FP rate)."]
    (out / "report.md").write_text("\n".join(lines) + "\n")
    print(f"report -> {out / 'report.md'}")


if __name__ == "__main__":
    main()
