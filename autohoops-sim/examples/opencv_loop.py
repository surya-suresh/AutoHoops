"""OpenCV loop using the simulated webcam in place of cv2.VideoCapture(0).

    .venv/bin/python examples/opencv_loop.py      # q quit, g labels, space pause, r reset
    .venv/bin/python examples/opencv_loop.py --headless --frames 90
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2

from simulation.camera import SimulatedCamera


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/camera.yaml")
    ap.add_argument("--mode", default="realtime", choices=["realtime", "deterministic"])
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--frames", type=int, default=0, help="stop after N frames (0 = run until q)")
    ap.add_argument("--out", default=None, help="headless: directory for a few sample frames")
    a = ap.parse_args()

    cap = SimulatedCamera(a.config, mode=a.mode if not a.headless else "deterministic")
    print("camera:", {k: cap.describe()[k] for k in ("resolution", "fx", "fy", "cx", "cy", "hfov_deg", "distortion")})
    show_gt, paused, n, t0 = False, False, 0, time.perf_counter()
    out = Path(a.out) if a.out else None
    if out:
        (ROOT / out).mkdir(parents=True, exist_ok=True)
    while cap.isOpened():
        if not paused:
            ok, frame = cap.read()                 # returns BGR uint8, like cv2.VideoCapture
            if not ok:
                break
            gt = cap.ground_truth                  # labels for this frame (separate from the image)
            n += 1
        view = cap.overlay(frame, gt) if show_gt else frame
        fps = n / (time.perf_counter() - t0)
        cv2.putText(view, f"frame {cap.sequence}  t={cap.timestamp:.3f}s  {fps:.1f} fps  dropped {cap.dropped_frames}",
                    (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1, cv2.LINE_AA)
        if a.headless:
            if out and n % 30 == 1:
                cv2.imwrite(str(ROOT / out / f"frame_{n:04d}.jpg"), cap.overlay(frame, gt))
        else:
            cv2.imshow("AutoHoops simulated webcam", view)
            k = cv2.waitKey(1) & 0xFF
            if k == ord("q"):
                break
            if k == ord("g"):
                show_gt = not show_gt
            if k == ord(" "):
                paused = not paused
            if k == ord("r"):
                cap.reset()
        if a.frames and n >= a.frames:
            break
    print(f"{n} frames in {time.perf_counter() - t0:.2f} s ({n / (time.perf_counter() - t0):.1f} fps)")
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
