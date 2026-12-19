"""Generate a labelled dataset with randomised scenes.

    .venv/bin/python scripts/generate_dataset.py --preset realistic --scenes 20 --frames-per-scene 8

Output: images/, masks/, optional depth/ (16-bit, 0.1 mm units),
labels.jsonl, scenes.jsonl, coco_rim.json and contact_sheet.jpg.
The same preset and --seed always produce the same dataset.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import cv2

from simulation.sim import Simulation
from simulation.camera import SimulatedCamera
from simulation.randomization import Randomizer
from simulation.ground_truth import to_jsonable, draw_overlay
from simulation.renderer import SEMANTIC_IDS
from simulation.config import load_yaml

KP_NAMES = ["rim_center", "rim_front", "rim_back", "rim_left", "rim_right", "net_bottom_center"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="realistic", help="baseline | realistic | stress | path to yaml")
    ap.add_argument("--scenes", type=int, default=10)
    ap.add_argument("--frames-per-scene", type=int, default=6)
    ap.add_argument("--frame-stride", type=int, default=4, help="webcam frames between saved samples (30 fps base)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--quality", default="interactive", choices=["interactive", "high_fidelity"])
    ap.add_argument("--depth", action="store_true")
    ap.add_argument("--resolution", default=None, help="e.g. 1280x720 (default: camera.yaml)")
    ap.add_argument("--side", default="red", choices=["red", "blue"], help="which hoop is the detection target")
    a = ap.parse_args(argv)

    preset = a.preset
    rz = Randomizer(load_yaml(preset) if preset.endswith(".yaml") else preset)
    out = Path(a.out) if a.out else ROOT / "outputs" / "datasets" / f"{rz.name}_seed{a.seed}"
    out = out if out.is_absolute() else ROOT / out
    for d in ("images", "masks") + (("depth",) if a.depth else ()):
        (out / d).mkdir(parents=True, exist_ok=True)

    sim = Simulation(quality=a.quality)
    base_env = load_yaml("configs/environment.yaml")
    base_cam = load_yaml("configs/camera.yaml")
    if a.resolution:
        base_cam["resolution"] = [int(v) for v in a.resolution.lower().split("x")]
    base_mot = load_yaml("configs/hoop_motion.yaml")
    cam = SimulatedCamera(base_cam, sim=sim, mode="deterministic",
                          ground_truth={"sides": ["red", "blue"], "target_side": a.side, "depth": a.depth})

    coco = {"info": {"description": f"AutoHoops synthetic rim dataset, preset={rz.name}, seed={a.seed}",
                     "coordinate_note": "COCO pixel coordinates (top-left image corner = (0,0)) = OpenCV centre convention + 0.5"},
            "images": [], "annotations": [],
            "categories": [{"id": 1, "name": f"rim_{a.side}", "keypoints": KP_NAMES, "skeleton": [[2, 3], [4, 5], [1, 6]]}]}
    sheet = []
    t_start = time.time()
    n_img = 0
    with open(out / "labels.jsonl", "w") as fl, open(out / "scenes.jsonl", "w") as fs:
        for si in range(a.scenes):
            seed = a.seed * 100003 + si
            env_cfg, cam_cfg, mot_cfg = rz.sample(seed, base_env, base_cam, base_mot)
            sim.set_environment_config(env_cfg, seed)
            sim.set_motion_config(mot_cfg)
            cam.cfg = cam_cfg
            cam.configure({})
            cam.reset(start_time=0.0)
            fs.write(json.dumps({"scene": si, **rz.describe(seed, env_cfg, cam_cfg, mot_cfg)}) + "\n")
            for fi in range(a.frames_per_scene):
                for _ in range(a.frame_stride if fi > 0 else 1):
                    ok, img = cam.read()
                gt = cam.ground_truth
                name = f"s{si:04d}_f{fi:04d}"
                cv2.imwrite(str(out / "images" / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
                cv2.imwrite(str(out / "masks" / f"{name}.png"), gt["masks"]["semantic"])
                if a.depth:
                    d = gt["depth"].copy()
                    d[~np.isfinite(d)] = 0
                    cv2.imwrite(str(out / "depth" / f"{name}.png"), np.clip(d * 10000, 0, 65535).astype(np.uint16))
                rec = to_jsonable(gt)
                rec.update({"image": f"images/{name}.jpg", "mask": f"masks/{name}.png", "scene": si})
                fl.write(json.dumps(rec) + "\n")
                # write a COCO entry
                H, W = img.shape[:2]
                coco["images"].append({"id": n_img, "file_name": f"images/{name}.jpg", "width": W, "height": H, "scene": si})
                h = gt["hoops"][a.side]
                b = h.get("bbox_rim_visible")
                if b is not None:
                    kps = []
                    for k in KP_NAMES:
                        kp = h["keypoints"][k]
                        v = 0 if not kp["in_frame"] else (2 if kp["visible"] else 1)
                        kps += [kp["image"][0] + 0.5, kp["image"][1] + 0.5, v] if v else [0, 0, 0]
                    coco["annotations"].append({
                        "id": len(coco["annotations"]), "image_id": n_img, "category_id": 1, "iscrowd": 0,
                        "bbox": [b[0] + 0.5, b[1] + 0.5, b[2] - b[0], b[3] - b[1]], "area": float(h["rim_visible_pixels"]),
                        "keypoints": kps, "num_keypoints": int(sum(1 for i in range(2, len(kps), 3) if kps[i] > 0)),
                        "rim_center_image": [h["rim_center_image"][0] + 0.5, h["rim_center_image"][1] + 0.5],
                        "visibility": h["visibility"], "rim_visible_fraction": h.get("rim_visible_fraction")})
                if fi == 0:
                    sheet.append(cv2.resize(draw_overlay(img, gt, sides=[a.side]), (480, int(480 * H / W)), interpolation=cv2.INTER_AREA))
                n_img += 1
            print(f"scene {si + 1}/{a.scenes}: {rz.describe(seed, env_cfg, cam_cfg, mot_cfg)['table']}, "
                  f"{n_img} images, {time.time() - t_start:.1f}s", flush=True)
    with open(out / "coco_rim.json", "w") as f:
        json.dump(coco, f)
    with open(out / "masks_legend.json", "w") as f:
        json.dump(SEMANTIC_IDS, f, indent=1)
    cols = 4
    while len(sheet) % cols:
        sheet.append(np.zeros_like(sheet[0]))
    rows = [np.hstack(sheet[i:i + cols]) for i in range(0, len(sheet), cols)]
    cv2.imwrite(str(out / "contact_sheet.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])
    (out / "README.txt").write_text(__doc__ + f"\nGenerated {n_img} images from {a.scenes} scenes in {time.time() - t_start:.1f} s.\n")
    print(f"done: {n_img} images -> {out}")


if __name__ == "__main__":
    main()
