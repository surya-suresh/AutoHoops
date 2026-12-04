"""Measure frame rates on this machine: webcam frame time at several
resolutions and quality levels, with and without labels, real-time mode
delivery, viewer frame time and memory. Writes outputs/benchmarks/.
"""
from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import psutil


def sysinfo():
    def sh(c):
        try:
            return subprocess.check_output(c, shell=True, text=True).strip()
        except Exception:
            return None
    import simulation.renderer  # noqa: F401  (enables float32 GPU features before the device exists)
    import wgpu
    import pygfx
    info = {"machine": platform.machine(), "macos": platform.mac_ver()[0], "python": platform.python_version(),
            "cpu": sh("sysctl -n machdep.cpu.brand_string"), "cores": os.cpu_count(),
            "ram_gb": round(psutil.virtual_memory().total / 2 ** 30, 1), "pygfx": pygfx.__version__, "wgpu": wgpu.__version__}
    try:
        from pygfx.renderers.wgpu import get_shared
        ai = get_shared().adapter.info
        info["gpu_adapter"] = {k: ai.get(k) for k in ("vendor", "device", "backend_type", "adapter_type")}
    except Exception as e:
        info["gpu_adapter"] = str(e)
    return info


def bench_camera(sim, res, gt_mode, n=60, warm=8):
    from simulation.camera import SimulatedCamera
    gt = False if gt_mode == "off" else ({"masks": False, "depth": False} if gt_mode == "analytic" else {"masks": True, "depth": True})
    cam = SimulatedCamera("configs/camera.yaml", sim=sim, mode="deterministic", ground_truth=gt,
                          overrides={"resolution": list(res)})
    for _ in range(warm):
        cam.read()
    ts, st = [], {"render_ms": [], "sensor_ms": [], "ground_truth_ms": []}
    for _ in range(n):
        t0 = time.perf_counter()
        cam.read()
        ts.append(time.perf_counter() - t0)
        for k in st:
            st[k].append(cam.timings[k])
    ts = np.array(ts) * 1e3
    return {"resolution": f"{res[0]}x{res[1]}", "ground_truth": gt_mode, "frames": n,
            "mean_ms": float(ts.mean()), "p50_ms": float(np.median(ts)), "p95_ms": float(np.percentile(ts, 95)),
            "fps": float(1000 / ts.mean()), **{k: float(np.mean(v)) for k, v in st.items()}}


def bench_realtime(sim, seconds=5.0, gt=False):
    from simulation.camera import SimulatedCamera
    cam = SimulatedCamera("configs/camera.yaml", sim=sim, mode="realtime", ground_truth=gt)
    cam.read()
    lat, age = [], []
    t_start = time.perf_counter()
    n = 0
    w0 = None
    while time.perf_counter() - t_start < seconds:
        t0 = time.perf_counter()
        cam.read()
        t1 = time.perf_counter()
        lat.append(t1 - t0)
        slot_start = cam._wall0 + (cam.sequence) / cam.fps
        age.append(t1 - slot_start)
        n += 1
    el = time.perf_counter() - t_start
    lat, age = np.array(lat) * 1e3, np.array(age) * 1e3
    return {"target_fps": cam.fps, "achieved_fps": n / el, "frames": n, "dropped_frames": cam.dropped_frames,
            "ground_truth": "full" if gt else "off",
            "read_latency_ms_mean": float(lat.mean()), "frame_age_at_delivery_ms_mean": float(age.mean()),
            "frame_age_at_delivery_ms_p95": float(np.percentile(age, 95))}


def bench_viewer(ticks=90):
    from app.viewer import Viewer
    v = Viewer((1600, 960), offscreen=True)
    v.preview_overlay = False
    v.show_gt3d = False
    for _ in range(10):
        v.canvas.request_draw(v.tick)
        v.canvas.draw()
    ts = []
    for _ in range(ticks):
        t0 = time.perf_counter()
        v.canvas.request_draw(v.tick)
        v.canvas.draw()
        ts.append(time.perf_counter() - t0)
    ts = np.array(ts) * 1e3
    v.preview_on = False
    ts2 = []
    for _ in range(ticks):
        t0 = time.perf_counter()
        v.canvas.request_draw(v.tick)
        v.canvas.draw()
        ts2.append(time.perf_counter() - t0)
    ts2 = np.array(ts2) * 1e3
    return {"window": "1600x960 (offscreen, includes GUI)", "with_webcam_preview_720p": {"mean_ms": float(ts.mean()), "fps": float(1000 / ts.mean())},
            "without_preview": {"mean_ms": float(ts2.mean()), "fps": float(1000 / ts2.mean())},
            "note": "the webcam preview captures a webcam frame only when >= 1/fps of sim time has elapsed; "
                    "offscreen ticks here run faster than real time, so most ticks capture a frame (worst case)"}


def main():
    out = ROOT / "outputs" / "benchmarks"
    out.mkdir(parents=True, exist_ok=True)
    proc = psutil.Process()
    from simulation.sim import Simulation
    res_list = [(640, 480), (1280, 720), (1920, 1080)]
    report = {"system": sysinfo(), "date": time.strftime("%Y-%m-%d %H:%M"), "camera": [], "realtime": [], "memory": {}}
    rss0 = proc.memory_info().rss
    for q in ("interactive", "high_fidelity"):
        t0 = time.perf_counter()
        sim = Simulation(quality=q)
        report.setdefault("startup_s", {})[q] = time.perf_counter() - t0
        for res in res_list:
            for g in ("off", "analytic", "full"):
                r = bench_camera(sim, res, g)
                r["quality"] = q
                report["camera"].append(r)
                print(f"{q:14s} {r['resolution']:10s} GT={g:8s} {r['mean_ms']:6.1f} ms  {r['fps']:5.1f} fps "
                      f"(render {r['render_ms']:.1f}, sensor {r['sensor_ms']:.1f}, GT {r['ground_truth_ms']:.1f})", flush=True)
        if q == "interactive":
            report["realtime"].append(bench_realtime(sim, gt=False))
            report["realtime"].append(bench_realtime(sim, gt=True))
            for r in report["realtime"]:
                print("realtime", r, flush=True)
        report["memory"][f"rss_after_{q}_mb"] = proc.memory_info().rss / 2 ** 20
        del sim
    report["viewer"] = bench_viewer()
    print("viewer", report["viewer"], flush=True)
    report["memory"]["rss_start_mb"] = rss0 / 2 ** 20
    report["memory"]["rss_end_mb"] = proc.memory_info().rss / 2 ** 20
    report["memory"]["note"] = "Apple Silicon unified memory: GPU allocations are not fully reflected in process RSS"
    with open(out / "benchmark.json", "w") as f:
        json.dump(report, f, indent=1)
    L = ["# Benchmarks (measured)", "", f"Date: {report['date']}  ", f"System: {report['system']}", "",
         "## Simulated webcam, deterministic back-to-back reads", "",
         "| quality | resolution | ground truth | mean ms | p95 ms | FPS | render ms | sensor ms | GT ms |", "|---|---|---|---|---|---|---|---|---|"]
    for r in report["camera"]:
        L.append(f"| {r['quality']} | {r['resolution']} | {r['ground_truth']} | {r['mean_ms']:.1f} | {r['p95_ms']:.1f} | {r['fps']:.1f} | "
                 f"{r['render_ms']:.1f} | {r['sensor_ms']:.1f} | {r['ground_truth_ms']:.1f} |")
    L += ["", "Ground truth: *off* = image only; *analytic* = projected centre/keypoints/ellipse/boxes/kinematics (no extra render pass); "
              "*full* = analytic + semantic mask + depth + occlusion-aware visibility (one combined ID/depth pass + a small amodal rim pass).", "",
          "## Real-time mode (1280x720, 30 fps target, interactive quality)", "",
          "| GT | achieved FPS | dropped | read() latency ms | frame age at delivery ms (mean / p95) |", "|---|---|---|---|---|"]
    for r in report["realtime"]:
        L.append(f"| {r['ground_truth']} | {r['achieved_fps']:.1f} | {r['dropped_frames']} | {r['read_latency_ms_mean']:.1f} | "
                 f"{r['frame_age_at_delivery_ms_mean']:.1f} / {r['frame_age_at_delivery_ms_p95']:.1f} |")
    v = report["viewer"]
    L += ["", "## Interactive viewer", "", f"{v['window']}: {v['with_webcam_preview_720p']['fps']:.1f} FPS with the live 720p webcam preview, "
          f"{v['without_preview']['fps']:.1f} FPS without. {v['note']}.", "",
          "## Memory", "", "\n".join(f"* {k}: {val:.0f} MB" if isinstance(val, float) else f"* {k}: {val}" for k, val in report["memory"].items()), "",
          "## Start-up", "", "\n".join(f"* {k}: {val:.2f} s (product + environment build, GPU init)" for k, val in report["startup_s"].items())]
    (out / "benchmark.md").write_text("\n".join(L) + "\n")
    print("->", out / "benchmark.md")


if __name__ == "__main__":
    main()
