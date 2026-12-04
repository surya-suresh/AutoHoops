"""Read the simulated webcam from another process. Start ./launch.sh server
(or the viewer with --stream) first.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2

from simulation.live import LiveCamera


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="autohoops_cam")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--frames", type=int, default=0)
    a = ap.parse_args()
    cap = LiveCamera(a.name)
    n, t0 = 0, time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            print("no frame (publisher stopped?)")
            break
        n += 1
        gt = cap.ground_truth
        c = gt["hoop"]["rim_center_image"] if gt else None
        if a.headless:
            if n % 30 == 0:
                print(f"frame {cap.frame_index} t={cap.timestamp:.3f}s  GT rim centre {c}  {n / (time.time() - t0):.1f} fps")
        else:
            if c:
                cv2.drawMarker(frame, (int(c[0]), int(c[1])), (0, 255, 255), cv2.MARKER_CROSS, 16, 2)
            cv2.imshow("live client (shared memory)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        if a.frames and n >= a.frames:
            break
    cap.release()


if __name__ == "__main__":
    main()
