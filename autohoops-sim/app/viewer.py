"""Interactive 3D viewer for the game, the simulated webcam and the servo launcher.

Start it with ./launch.sh. Mouse: left-drag orbit, right-drag pan, scroll zoom.
Keys: WASD/QE fly (Shift faster), Space pause, . step, R reset view,
1-9 preset views, V webcam viewpoint, F frustum, G label overlay, H hide GUI,
L shoot (in practice mode or with the servos).

The camera you fly around with is separate from the simulated webcam. Set the
webcam up in the "Webcam" panel or in configs/camera.yaml.
"""
from __future__ import annotations

import argparse
import copy
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import cv2
import pygfx as gfx
import wgpu
from imgui_bundle import imgui

from simulation.sim import Simulation
from simulation.motion import hoop_replay
from simulation.camera import SimulatedCamera, Recorder
from simulation.ground_truth import draw_overlay, to_jsonable
from simulation.config import load_yaml, save_yaml, ROOT as SIM_ROOT
from simulation.renderer import camera_world_matrix
from simulation.environment import WOOD_PRESETS

# Each view is (camera position, point it looks at), in metres.
PRESETS = {
    "1 Hero 3/4": ((0.95, 0.75, 0.62), (0.0, 0.0, 0.06)),
    "2 Red player": ((0.75, 0.0, 0.26), (0.05, 0.0, 0.14)),
    "3 Top": ((0.0, 0.0001, 1.05), (0.0, 0.0, 0.05)),
    "4 Side": ((0.0, -0.85, 0.22), (0.0, 0.0, 0.10)),
    "5 Hoop close-up": ((0.22, 0.10, 0.20), (0.035, 0.0, 0.16)),
    "6 Blue player": ((-0.75, 0.0, 0.26), (-0.05, 0.0, 0.14)),
    "7 Red flight": ((0.165, -0.59, 0.21), (0.106, 0.0, 0.16)),
    "8 Launcher": ((0.55, -0.34, 0.27), (0.33, -0.02, 0.07)),
    "9 Launcher side": ((0.32, -0.46, 0.10), (0.32, 0.0, 0.08)),
}
RESOLUTIONS = [(640, 480), (1280, 720), (1920, 1080), (800, 600), (1024, 576)]
MOTION_MODES = ["cam_strokes", "random_strokes", "sinusoidal", "triangle", "constant_speed_bounce", "keyframes", "manual"]
WB_MODES = ["fixed", "auto", "off"]
TABLES = list(WOOD_PRESETS.keys())


class Viewer:
    def __init__(self, size=(1600, 960), offscreen=False, quality=None, camera_config="configs/camera.yaml",
                 stream=False, stream_name="autohoops_cam", mechanism=None):
        self.offscreen = offscreen
        if offscreen:
            from rendercanvas.offscreen import RenderCanvas
            self.canvas = RenderCanvas(size=size, pixel_ratio=1)
        else:
            from rendercanvas.glfw import RenderCanvas
            self.canvas = RenderCanvas(size=size, title="AutoHoops Sim",
                                       update_mode="continuous", max_fps=60, vsync=True)
        self.sim = Simulation(quality=quality, overrides={"product": {"mechanism": {"enabled": True}}} if mechanism else None)
        self.webcam = SimulatedCamera(camera_config, sim=self.sim, mode="external",
                                      ground_truth={"sides": ["red", "blue"], "amodal_masks": True})
        self.renderer = gfx.WgpuRenderer(self.canvas)
        self.device = self.renderer.device

        # The camera the user flies around
        self.view_cam = gfx.PerspectiveCamera(45, size[0] / size[1], depth_range=(0.01, 30))
        self.view_cam.world.reference_up = (0, 0, 1)
        self.controller = gfx.OrbitController(self.view_cam, register_events=self.renderer)
        self.set_preset("1 Hero 3/4")

        # Frustum and label markers, drawn over the scene
        self.overlay = gfx.Scene()
        self.frustum_obj = None
        self.gt_markers = gfx.Group()
        self.overlay.add(self.gt_markers)
        self.overlay.add(self._axes(0.06))
        self.show_frustum = True
        self.show_gt3d = True
        self._build_frustum()

        # State
        self.playing = True
        self.time_scale = 1.0
        self.preview_on = True
        self.preview_overlay = False
        self.preview_masks = False
        self.vision_pipeline = None
        self.vision_state = None
        self.vision_masks = None
        self.show_vision_masks = False
        self.vision_mask_tex = None
        self.vision_mask_ref = None
        self.vision_timestamp = None
        self.vision_camera_model = None
        self.shot_status = ""
        self.robot = None
        self.auto_shooting = False
        self.hold_ball_force = False
        self.arc = None
        self.arc_yaw = None
        self.show_arc = True
        self.gui_visible = True
        self.keys = set()
        self.last_wall = time.perf_counter()
        self.fps_hist = []
        self.webcam_dt_hist = []
        self.last_capture_t = -1e9
        self.preview_tex = None
        self.preview_ref = None
        self.recorder = None
        self.status = ""
        self.rand_seed = 0
        self.rand_preset = 0
        self.light_scale = {"ambient": 1.0, "ceiling": 1.0, "window": 1.0}
        self._light_base = {ln.name: ln.intensity for ln in self.sim.renderer.light_nodes}
        self.stream = None
        if stream:
            self.toggle_stream(stream_name)

        # Side panel
        from wgpu.utils.imgui import ImguiRenderer
        self.gui = ImguiRenderer(self.device, self.canvas)
        self.gui.set_gui(self._draw_gui)
        io = imgui.get_io()
        io.config_flags |= imgui.ConfigFlags_.nav_enable_keyboard
        imgui.style_colors_dark()
        st = imgui.get_style()
        st.window_rounding = 4
        st.frame_rounding = 3
        self.canvas.add_event_handler(self._on_key, "key_down", "key_up")
        self.canvas.add_event_handler(self._on_resize, "resize")

    def _axes(self, L):
        pos = np.array([[0, 0, 0], [L, 0, 0], [0, 0, 0], [0, L, 0], [0, 0, 0], [0, 0, L]], np.float32)
        col = np.array([[1, 0, 0, 1]] * 2 + [[0, 1, 0, 1]] * 2 + [[0.2, 0.4, 1, 1]] * 2, np.float32)
        return gfx.Line(gfx.Geometry(positions=pos, colors=col),
                        gfx.LineSegmentMaterial(thickness=2.5, color_mode="vertex", depth_test=False))

    def _build_frustum(self):
        if self.frustum_obj is not None:
            self.overlay.remove(self.frustum_obj)
        m = self.webcam.model
        tgt = np.array(self.webcam.cfg.get("pose", {}).get("target", m.position + m.R_wc[:, 2] * 0.3), float)
        depth = float(np.clip(np.dot(tgt - m.position, m.R_wc[:, 2]), 0.08, 2.0)) * 0.6
        W, H = m.width, m.height
        n = 24
        e = -0.5
        border = np.concatenate([
            np.c_[np.linspace(e, W + e, n), np.full(n, e)], np.c_[np.full(n, W + e), np.linspace(e, H + e, n)],
            np.c_[np.linspace(W + e, e, n), np.full(n, H + e)], np.c_[np.full(n, e), np.linspace(H + e, e, n)]])
        und = m.undistort_pixels(border)  # image border, with lens distortion undone
        rays = np.c_[und, np.ones(len(und))] * depth
        pts_w = rays @ m.R_wc.T + m.position
        segs = []
        for i in range(len(pts_w)):
            segs += [pts_w[i], pts_w[(i + 1) % len(pts_w)]]
        for k in (0, n, 2 * n, 3 * n):
            segs += [m.position, pts_w[k]]
        segs += [m.position, tgt]  # line from the webcam to the point it looks at
        # short line on the top edge showing which way is up
        top = (pts_w[n // 2] + pts_w[n // 2 - 1]) / 2
        segs += [top, top - m.R_wc[:, 1] * depth * 0.12]
        pos = np.array(segs, np.float32)
        col = np.tile(np.array([[1.0, 0.75, 0.1, 1.0]], np.float32), (len(pos), 1))
        col[-4:-2] = (0.2, 1.0, 1.0, 1.0)
        g = gfx.Group()
        g.add(gfx.Line(gfx.Geometry(positions=pos, colors=col), gfx.LineSegmentMaterial(thickness=2.0, color_mode="vertex")))
        body = gfx.Mesh(gfx.box_geometry(0.03, 0.02, 0.025), gfx.MeshBasicMaterial(color="#202020"))
        body.local.matrix = camera_world_matrix(m) @ np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0.0125], [0, 0, 0, 1.0]])
        g.add(body)
        g.visible = self.show_frustum
        self.frustum_obj = g
        self.overlay.add(g)

    def _update_gt_markers(self, gt):
        for c in list(self.gt_markers.children):
            self.gt_markers.remove(c)
        if gt is None or not self.show_gt3d:
            return
        for side, rec in gt["hoops"].items():
            s = gfx.Mesh(gfx.sphere_geometry(0.004, 16, 12), gfx.MeshBasicMaterial(color="#00FF66" if side == "red" else "#66CCFF", depth_test=False))
            s.local.position = tuple(rec["rim_center_world"])
            self.gt_markers.add(s)
            p = np.array(rec["rim_center_world"])
            v = np.array(rec["velocity_world_mps"]) * 0.5
            self.gt_markers.add(gfx.Line(gfx.Geometry(positions=np.array([p, p + v], np.float32)),
                                         gfx.LineSegmentMaterial(thickness=3, color="#FFFF00", depth_test=False)))

    def set_preset(self, name):
        pos, tgt = PRESETS[name]
        if self.sim.launchers and name == "7 Red flight":
            pos, tgt = (0.17, -0.76, 0.20), (0.116, 0.0, 0.167)
        self.view_cam.local.position = pos
        self.view_cam.show_pos(tgt, up=(0, 0, 1))
        self.view_cam.fov = 45

    def webcam_pov(self):
        m = self.webcam.model
        self.view_cam.local.matrix = camera_world_matrix(m)
        self.view_cam.fov = float(m.fov_deg()[1])
        tgt = m.position + m.R_wc[:, 2] * 0.4
        self.view_cam.show_pos(tuple(tgt), up=(0, 0, 1))

    def webcam_from_view(self):
        M = self.view_cam.world.matrix
        pos = M[:3, 3]
        fwd = -M[:3, 2] / np.linalg.norm(M[:3, 2])
        self.webcam.configure({"pose": {"mode": "look_at", "position": pos.tolist(), "target": (pos + fwd * 0.4).tolist(), "roll_deg": 0.0}})
        self._build_frustum()

    def toggle_stream(self, name="autohoops_cam"):
        from simulation.live import FramePublisher
        if self.stream is None:
            self.stream = FramePublisher(name, 1920, 1080)
            self.status = f"streaming to shared memory '{name}'"
        else:
            self.stream.close()
            self.stream = None
            self.status = "streaming stopped"

    # Keyboard and window events
    def _on_key(self, ev):
        k = ev["key"].lower() if len(ev["key"]) == 1 else ev["key"]
        down = ev["event_type"] == "key_down"
        if imgui.get_io().want_capture_keyboard:
            self.keys.discard(k)
            return
        if down:
            self.keys.add(k)
        else:
            self.keys.discard(k)
            return
        if k == " ":
            self.playing = not self.playing
        elif k == ".":
            self.sim.single_step(1.0 / self.webcam.fps)
            self.last_capture_t = -1e9
        elif k == "r":
            self.set_preset("1 Hero 3/4")
        elif k in "123456789" and len(k) == 1:
            self.set_preset([p for p in PRESETS if p.startswith(k)][0])
        elif k == "l" and not self.auto_shooting:
            if self.sim.shot is not None:
                self.sim.shot.release(self.sim.t, wind_up=True)
            else:
                for m in self.sim.launchers.values():
                    m.fire()
        elif k == "v":
            self.webcam_pov()
        elif k == "f":
            self.show_frustum = not self.show_frustum
            self.frustum_obj.visible = self.show_frustum
        elif k == "g":
            self.preview_overlay = not self.preview_overlay
        elif k == "h":
            self.gui_visible = not self.gui_visible

    def _on_resize(self, ev):
        self.view_cam.aspect = ev["width"] / max(ev["height"], 1)

    def _move(self, dt):
        if not self.keys or imgui.get_io().want_capture_keyboard:
            return
        M = self.view_cam.world.matrix
        fwd = -M[:3, 2]
        right = M[:3, 0]
        up = np.array([0, 0, 1.0])
        speed = 0.35 * (4 if "Shift" in self.keys else 1) * dt
        d = np.zeros(3)
        d += fwd * (("w" in self.keys) - ("s" in self.keys))
        d += right * (("d" in self.keys) - ("a" in self.keys))
        d += up * (("e" in self.keys) - ("q" in self.keys))
        if np.any(d):
            self.view_cam.local.position = tuple(np.asarray(self.view_cam.local.position) + d * speed)

    # Vision tracking and shooting
    def _stop_robot(self):
        if self.robot:
            self.robot.close()
            self.robot = None

    def set_vision_tracking(self, enabled):
        if enabled and "red" not in self.sim.launchers:
            raise ValueError("ArUco tracking requires the mechanism")
        self._stop_robot()
        if enabled:
            vision_root = ROOT.parent / "vision_detection"
            if str(vision_root) not in sys.path:
                sys.path.insert(0, str(vision_root))
            from vision import VisionPipeline, draw, launcher_label, rig_config

            config = rig_config(simulated=True)
            if self.auto_shooting:
                if str(ROOT.parent) not in sys.path:
                    sys.path.insert(0, str(ROOT.parent))
                from backend.config import load_config, vision_config
                from backend.replay import Mechanism
                cfg = load_config("sim")
                config = vision_config(cfg, True)
                self.robot = Mechanism(self.sim, cfg)
            elif self.sim.shot is not None:
                config["prediction"]["horizon_s"] = self.sim.shot.forecast_s or 0
            self.preview_on = True
            self.vision_pipeline = VisionPipeline(config)
            self._draw_vision = draw
            self._launcher_label = launcher_label
        else:
            if self.auto_shooting:
                self.auto_shooting = False
                self.sim.set_shooting(False)
                self._update_arc()
            self.vision_pipeline = None
        self.vision_state = None
        self.vision_masks = None
        self.vision_timestamp = None
        self.vision_camera_model = None
        self.last_capture_t = -1e9

    def set_auto_shooting(self, enabled):
        if enabled and "red" not in self.sim.launchers:
            raise ValueError("ArUco tracking requires the mechanism")
        self._stop_robot()
        self.auto_shooting = enabled
        self.sim.set_shooting(enabled)
        if enabled:
            self.preview_on = True
        self.set_vision_tracking(True)
        self._update_arc()
        self.shot_status = "Waiting for the first frame"

    def start_practice(self):
        self._stop_robot()
        self.auto_shooting = False
        self.sim.set_shooting(True)
        self.sim.motion_cfg.update(mode="manual", initial_position_m=0.0)
        self.sim.set_manual_position(0.0)
        # the side nets were taken off in the videos used for the measurements
        for lane in ("red", "blue"):
            for side in ("left", "right"):
                self.sim.renderer.set_visible(f"side_net_{lane}_{side}", False)
        self.time_scale = 0.35
        self.preview_on = self.show_frustum = self.frustum_obj.visible = False
        self.set_preset("7 Red flight")
        self._update_arc()

    def _update_arc(self):
        # Drawn in the viewer only, so the webcam doesn't see it.
        if self.arc is not None:
            self.overlay.remove(self.arc)
            self.arc = None
        shot = self.sim.shot
        if shot is not None and self.show_arc:
            times = np.linspace(0, shot.flight_s or shot.floor_s, 96)
            points = np.array([shot.trajectory(t) for t in times], np.float32)
            self.arc = gfx.Line(gfx.Geometry(positions=points),
                                gfx.LineSegmentMaterial(thickness=2.5, color="#0DADAD", depth_test=False))
            self.arc.local.position = shot.world_offset
            self.arc_yaw = shot.yaw_deg
            self.overlay.add(self.arc)

    def _track_vision(self, img):
        config = self.vision_pipeline.cfg["camera"]
        if img.shape[:2] != (config["height"], config["width"]):
            self.vision_state = None
            self.vision_masks = None
            self.shot_status = "Use the calibrated 1280x720 webcam"
            return
        timestamp = self.webcam.timestamp
        if self.vision_timestamp is not None and (
            self.vision_camera_model is not self.webcam.model or timestamp <= self.vision_timestamp
        ):
            if self.robot:
                self.set_vision_tracking(True)
            else:
                self.vision_pipeline.reset()
        shot = self.sim.shot
        if not self.robot and shot and shot.phase(timestamp) == "loaded":
            self.vision_pipeline.cfg["prediction"]["horizon_s"] = shot.forecast_s or 0
        self.vision_pipeline.masks = self.show_vision_masks
        self.vision_state, self.vision_masks = self.vision_pipeline.process(img, timestamp)
        if self.robot and self.playing:
            from backend.stream import Observation
            from backend.station import CameraPause
            item = Observation(self.sim.frame, timestamp, timestamp, img, self.vision_state)
            try:
                station = self.robot.step(item)
                self.shot_status = f"{station.phase} / {station.reason}"
                if station.action == "F":
                    self.vision_pipeline.on_launch(shot.fired_at)
            except (CameraPause, RuntimeError) as exc:
                self._stop_robot()
                self.auto_shooting = False
                self.shot_status = str(exc)
                print("Auto shoot stopped:", exc)
        if self.show_vision_masks:
            self._upload_vision_masks()
        self.vision_timestamp = timestamp
        self.vision_camera_model = self.webcam.model

    # Webcam capture and preview
    def _capture(self):
        t0 = time.perf_counter()
        need_gt = self.preview_overlay or self.show_gt3d or self.recorder is not None or self.stream is not None
        self.webcam.gt_enabled = need_gt
        self.webcam.gt.opt["masks"] = self.preview_masks or self.recorder is not None
        self.webcam.gt.opt["depth"] = self.recorder is not None
        ok, img = self.webcam.read()
        gt = self.webcam.ground_truth
        if self.recorder is not None:
            self.recorder.write(img, gt)
        if self.stream is not None:
            self.stream.publish(img, self.sim.t, self.webcam.sequence, to_jsonable(gt) if gt else None)
        if self.vision_pipeline is not None:
            self._track_vision(img)
        if self.preview_overlay and gt is not None:
            img = draw_overlay(img, gt, show_mask=self.preview_masks)
        if self.vision_state is not None:
            img = self._draw_vision(img.copy(), self.vision_state, show_diagnostics=False)
        self._update_gt_markers(gt)
        self.webcam_dt_hist = (self.webcam_dt_hist + [time.perf_counter() - t0])[-30:]
        self._upload_preview(img)

    def _upload_preview(self, img_bgr):
        rgba = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGBA)
        self.preview_tex, self.preview_ref = self._upload_rgba(rgba, self.preview_tex, self.preview_ref)

    def _upload_vision_masks(self):
        if self.vision_masks is not None:
            rgba = cv2.cvtColor(cv2.hconcat(self.vision_masks), cv2.COLOR_GRAY2RGBA)
            self.vision_mask_tex, self.vision_mask_ref = self._upload_rgba(
                rgba, self.vision_mask_tex, self.vision_mask_ref
            )

    def _upload_rgba(self, rgba, texture, ref):
        H, W = rgba.shape[:2]
        if texture is None or texture.size[:2] != (W, H):
            if ref is not None:
                self.gui.backend.unregister_texture(ref)
            # The window shows these bytes as they are, so the texture must not be sRGB.
            texture = self.device.create_texture(
                size=(W, H, 1), format=wgpu.TextureFormat.rgba8unorm,
                usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST)
            ref = self.gui.backend.register_texture(texture.create_view())
        self.device.queue.write_texture({"texture": texture, "mip_level": 0, "origin": (0, 0, 0)},
                                        rgba, {"offset": 0, "bytes_per_row": W * 4}, (W, H, 1))
        return texture, ref

    # Main loop
    def tick(self):
        now = time.perf_counter()
        dt = min(now - self.last_wall, 0.1)
        self.last_wall = now
        self.fps_hist = (self.fps_hist + [dt])[-60:]
        if self.playing:
            step = dt * self.time_scale
            # On a slow display, take steps no longer than one webcam frame, or the Pico would time out.
            self.sim.step(min(step, 1 / self.webcam.fps) if self.robot else step)
        if self.arc is not None and self.sim.shot and self.arc_yaw != self.sim.shot.yaw_deg:
            self._update_arc()
        self._move(dt)
        if self.preview_on and (self.sim.t - self.last_capture_t >= 1.0 / self.webcam.fps - 1e-9
                                or self.sim.t < self.last_capture_t):
            self.last_capture_t = self.sim.t
            self._capture()
        self.renderer.render(self.sim.renderer.scene, self.view_cam, flush=False)
        self.renderer.render(self.overlay, self.view_cam)
        if self.gui_visible:
            self.gui.render()

    def run(self):
        from rendercanvas.auto import loop
        self.canvas.request_draw(self.tick)
        try:
            loop.run()
        finally:
            if self.stream is not None:
                self.toggle_stream()

    def screenshot(self, path, ticks=5):
        for _ in range(ticks):
            self.canvas.request_draw(self.tick)
            img = np.asarray(self.canvas.draw())
        cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGBA2BGR))
        return path

    # Side panel
    def _draw_gui(self):
        io = imgui.get_io()
        W, H = io.display_size.x, io.display_size.y
        imgui.set_next_window_pos(imgui.ImVec2(8, 8), imgui.Cond_.first_use_ever)
        imgui.set_next_window_size(imgui.ImVec2(440, H - 16), imgui.Cond_.first_use_ever)
        imgui.begin("AutoHoops Sim")
        imgui.push_item_width(-170)
        fps = 1.0 / max(np.mean(self.fps_hist), 1e-6) if self.fps_hist else 0
        wms = np.mean(self.webcam_dt_hist) * 1e3 if self.webcam_dt_hist else 0
        imgui.text(f"viewer {fps:5.1f} FPS | webcam frame {wms:5.1f} ms | t = {self.sim.t:7.2f} s")
        tm = self.webcam.timings
        if tm:
            imgui.text_disabled(f"render {tm['render_ms']:.1f}  sensor {tm['sensor_ms']:.1f}  GT {tm['ground_truth_ms']:.1f} ms")
        if self.status:
            imgui.text_colored(imgui.ImVec4(0.5, 1, 0.6, 1), self.status)
        self._gui_sim()
        self._gui_launchers()
        self._gui_view()
        self._gui_webcam()
        self._gui_sensor()
        self._gui_env()
        self._gui_output()
        imgui.pop_item_width()
        imgui.end()

        if self.preview_on and self.preview_ref is not None:
            pw = min(640, W * 0.42)
            ph = pw * self.webcam.height / self.webcam.width
            imgui.set_next_window_pos(imgui.ImVec2(W - pw - 24, 8), imgui.Cond_.first_use_ever)
            panel_height = ph + (210 if "red" in self.sim.launchers else 146)
            imgui.set_next_window_size(imgui.ImVec2(pw + 16, panel_height), imgui.Cond_.first_use_ever)
            imgui.begin("Webcam preview (simulated USB camera)")
            avail = imgui.get_content_region_avail().x
            imgui.image(self.preview_ref, imgui.ImVec2(avail, avail * self.webcam.height / self.webcam.width))
            m = self.webcam.model
            h = self.webcam.ground_truth["hoop"] if self.webcam.ground_truth else None
            imgui.text(f"{m.width}x{m.height} @ {self.webcam.fps:g} fps   fx={m.fx:.1f} fy={m.fy:.1f} cx={m.cx:.1f} cy={m.cy:.1f}")
            if h:
                u, v = h["rim_center_image"]
                imgui.text(f"GT red rim centre: ({u:.1f}, {v:.1f}) px   depth {h['rim_center_depth_m']:.3f} m   {h['visibility']}")
            _, self.preview_overlay = imgui.checkbox("GT overlay (G)", self.preview_overlay)
            imgui.same_line()
            _, self.preview_masks = imgui.checkbox("GT masks", self.preview_masks)
            imgui.same_line()
            _, self.show_gt3d = imgui.checkbox("3D GT markers", self.show_gt3d)
            if "red" in self.sim.launchers:
                changed, enabled = imgui.checkbox("Vision tracking", self.vision_pipeline is not None)
                if changed:
                    self.set_vision_tracking(enabled)
            if self.vision_pipeline is not None:
                imgui.same_line()
                changed, self.show_vision_masks = imgui.checkbox("Vision masks", self.show_vision_masks)
                if changed and self.show_vision_masks:
                    self._upload_vision_masks()
                if self.vision_state is None:
                    imgui.text_disabled("Vision calibration uses 1280x720")
                else:
                    labels = []
                    for target in ("hoop", "ball"):
                        track = self.vision_state[target]
                        labels.append(f"{target.title()} {'tracked' if track and track['observed'] else 'searching'}")
                    imgui.text("   ".join(labels))
                    launcher = self.vision_state.get("launcher")
                    if launcher is not None:
                        imgui.text(self._launcher_label(launcher))
                        rig = self.vision_state.get("rig")
                        if rig:
                            label = f"Rig {rig['status']}   tags {', '.join(rig['corners_px']) or 'missing'}"
                            if rig["hoop_offset_m"] is not None:
                                label += f"   rail {rig['hoop_offset_m'] * 1000:+.1f} mm"
                            imgui.text(label)
                        hoop = self.vision_state["hoop"]
                        if hoop:
                            imgui.text(f"Rim ({hoop['x_px']:.1f}, {hoop['y_px']:.1f}) px   "
                                       f"Velocity ({hoop['vx_px_s']:+.0f}, {hoop['vy_px_s']:+.0f}) px/s")
                        if launcher["marker_camera_m"] is not None:
                            x, y, z = np.array(launcher["marker_camera_m"]) * 1000
                            imgui.text(f"Tag ({x:.1f}, {y:.1f}, {z:.1f}) mm   "
                                       f"Fit {launcher['marker_error_px']:.2f} px")
            imgui.end()
            if self.show_vision_masks and self.vision_masks is not None:
                self._gui_vision_masks(W - pw - 24, panel_height + 16, pw)

    def _gui_vision_masks(self, x, y, width):
        aspect = self.vision_mask_tex.size[1] / self.vision_mask_tex.size[0]
        imgui.set_next_window_pos(imgui.ImVec2(x, y), imgui.Cond_.first_use_ever)
        imgui.set_next_window_size(imgui.ImVec2(width + 16, width * aspect + 65), imgui.Cond_.first_use_ever)
        imgui.begin("Vision masks")
        avail = imgui.get_content_region_avail().x
        left = imgui.get_cursor_pos_x()
        imgui.text("ArUco tags")
        imgui.same_line(left + avail / 2)
        imgui.text("Ball mask")
        imgui.image(self.vision_mask_ref, imgui.ImVec2(avail, avail * aspect))
        imgui.end()

    def _gui_sim(self):
        if not imgui.collapsing_header("Simulation & hoop motion", imgui.TreeNodeFlags_.default_open):
            return
        s = self.sim
        if imgui.button("Pause (Space)" if self.playing else "Play (Space)"):
            self.playing = not self.playing
        imgui.same_line()
        if imgui.button("Step (.)"):
            s.single_step(1.0 / self.webcam.fps)
            self.last_capture_t = -1e9
        imgui.same_line()
        if imgui.button("Reset"):
            s.reset()
            self.last_capture_t = -1e9
        imgui.same_line()
        if imgui.button("Motor on" if not s.motor_on else "Motor off"):
            s.motor_on = not s.motor_on
        _, self.time_scale = imgui.slider_float("time scale", self.time_scale, 0.0, 3.0, "%.2fx")
        if "red" in self.sim.launchers:
            changed, enabled = imgui.checkbox("Auto shoot (red lane)", self.auto_shooting)
            if changed:
                self.set_auto_shooting(enabled)
        if not self.auto_shooting:
            imgui.same_line()
            changed, enabled = imgui.checkbox("Manual shots", s.shot is not None)
            if changed:
                s.set_shooting(enabled)
                if self.vision_pipeline is not None:
                    self.set_vision_tracking(True)
                self._update_arc()
        if s.shot is not None:
            self._gui_shot(s.shot)
        mc = s.motion_cfg
        mode = mc.get("mode", "cam_strokes") if s.motion.mode != "manual" else "manual"
        ch, idx = imgui.combo("motion mode", MOTION_MODES.index(mode) if mode in MOTION_MODES else 0, MOTION_MODES)
        if ch:
            mc["mode"] = MOTION_MODES[idx]
            s.set_motion_config(mc)
        ch, v = imgui.slider_float("speed scale", float(mc.get("speed_scale", 1.0)), 0.1, 4.0, "%.2f")
        if ch:
            mc["speed_scale"] = v
            s.set_motion_config(mc)
        if s.motion.mode == "keyframes":
            imgui.text(f"Recorded motion   {mc['keyframes'].get('csv', 'inline points')}")
        else:
            ch, v = imgui.slider_float("travel (mm)", s.motion.travel * 1000, 5, 88, "%.1f")
            if ch:
                mc["travel_m"] = v / 1000
                s.set_motion_config(mc)
        ch, v = imgui.input_int("motion seed", int(mc.get("seed", 0)))
        if ch:
            mc["seed"] = v
            s.set_motion_config(mc)
        cps = ["mirror", "independent", "static"]
        ch, idx = imgui.combo("blue coupling", cps.index(s.coupling), cps)
        if ch:
            mc.setdefault("coupling", {})["blue"] = cps[idx]
            s.set_motion_config(mc)
        cur = s.hoop_offset("red") * 1000
        ch, v = imgui.slider_float("manual position (mm)", cur, -44, 44, "%.1f")
        if ch:
            s.set_manual_position(v / 1000)
        st = s.hoop_state("red")
        imgui.text(f"red: s={st['offset_m']*1000:+6.1f} mm  v={st['speed_mps']*1000:+6.0f} mm/s  a={st['accel_mps2']:+5.2f} m/s2")

    def _gui_shot(self, shot):
        s = self.sim
        phase = shot.phase(s.t)
        if not self.auto_shooting and phase == "loaded":
            balls = s.product_cfg["balls"]
            target = shot.drive.yaw_target if shot.drive else shot.yaw_deg
            if balls.get("mass_g") is not None:
                _, self.hold_ball_force = imgui.checkbox("Keep force fixed when changing mass", self.hold_ball_force)
                changed, mass = imgui.input_float("Ball mass (g)", float(balls["mass_g"]), 0.1, 1.0, "%.2f")
                if changed and np.isfinite(mass) and mass > 0:
                    scale = shot.energy_scale
                    if self.hold_ball_force:
                        try:
                            scale = shot.energy_from_force(shot.ball_load()["mean_force_N"], mass)
                        except ValueError:
                            scale = 0
                    if 0.35 <= scale <= 1.25:
                        balls["mass_g"] = mass
                        shot.configure(target, scale)
                        self._update_arc()
                        self.status = ""
                    else:
                        self.status = "Fixed force would exceed the energy slider range"
            yaw_changed, yaw = imgui.slider_float("Yaw", float(target), -30, 30, "%.1f deg")
            energy_changed, energy = imgui.slider_float("Release energy", float(shot.energy_scale), 0.35, 1.25, "%.3fx")
            if imgui.button("Reference shot"):
                yaw_changed, yaw, energy = True, 0.0, 1.0
            if yaw_changed or energy_changed:
                shot.configure(yaw, energy)
                s.apply()
                self._update_arc()
            imgui.same_line()
            if imgui.button("Press and launch (L)"):
                shot.release(s.t, wind_up=True)
        changed, self.show_arc = imgui.checkbox("Free flight path", self.show_arc)
        if changed:
            self._update_arc()
        imgui.same_line()
        if imgui.button("Side view (7)"):
            self.set_preset("7 Red flight")
        if self.auto_shooting and phase == "loaded":
            phase = self.shot_status if self.preview_on else "Enable live preview"
        imgui.text(phase.capitalize() if self.playing else "Paused")
        depth, planar = shot.swivel_distances(s.hoop_offset("red"))
        imgui.text(f"Swivel to rim   {depth*1000:.0f} mm along lane")
        imgui.text(f"Horizontal distance now   {planar*1000:.1f} mm")
        timing = f"{shot.flight_s*1000:.0f} ms to rim" if shot.flight_s else "Below rim"
        peak = (shot.apex[2] + shot.world_offset[2]) * 1000
        imgui.text(f"{shot.speed:.2f} m/s   {timing}   {peak:.0f} mm peak")
        if shot.drive and shot.phase(s.t) == "loaded":
            delay = shot.drive.release_delay_s
            if delay is None and not self.robot:
                imgui.text("Cannot release. Check cam pose and travel.")
                return
            if delay is not None and shot.forecast_s is not None:
                imgui.text(f"Cam {delay*1000:.0f} ms   Command to rim {shot.forecast_s*1000:.0f} ms")
        load = shot.ball_load()
        unit = "N per gram" if load["per_gram"] else "N"
        imgui.text(f"Mean force on ball ~{load['mean_force_N']:.3f} {unit}")
        if not load["per_gram"]:
            imgui.text(f"Assumed {load['mass_g']:g} g   |   Kinetic energy {1000*load['kinetic_J']:.2f} mJ")
        imgui.text_disabled(f"Assumes {load['stroke_mm']:.1f} mm stroke. Flex is uncalibrated.")
        last = shot.contact or shot.last_result or "-"
        imgui.text(f"Shots {shot.attempts}   Makes {shot.makes}   Last result {last}")

    def _gui_launchers(self):
        for side, m in self.sim.launchers.items():
            if not imgui.collapsing_header(f"Launcher servos ({side})", imgui.TreeNodeFlags_.default_open):
                continue
            st = m.state
            linked = side == "red" and self.sim.shot is not None
            if linked and self.robot:
                imgui.text(f"Station control / yaw {st.yaw_deg:.1f} deg / {st.phase}")
                continue
            if not linked or self.auto_shooting:
                ch, v = imgui.slider_float(f"yaw (deg)##{side}", m.yaw_target, -m.yaw_limit, m.yaw_limit, "%.1f")
                if ch:
                    m.aim(v)
            ch, v = imgui.slider_float(f"cam (deg)##{side}", st.cam_deg, m.park, m.end, "%.1f")
            if ch and st.phase == "parked":
                m.pose(cam=v)
                self.sim.apply()
            if not linked:
                if imgui.button(f"Cycle servo##{side}"):
                    m.fire()
                imgui.same_line()
            imgui.text(f"{st.phase} | tab {st.drop_m * 1000:.1f} mm | nose fold {st.fold_deg:.0f} deg"
                       + (f" | elbow {st.elbow_deg:.0f} deg" if m.has_elbow else "") + f" | shots {st.shots}")
            noses = list(m.mech["cam"]["noses"])
            ch, i = imgui.combo(f"cam nose##{side}", noses.index(m.nose), noses)
            if ch and st.phase == "parked":
                m.set_adjust(nose=noses[i])
                m.pose(cam=st.cam_deg)
                self.sim.apply()
            if m.has_elbow:
                ch, v = imgui.slider_float(f"elbow fold, by hand (deg)##{side}", m.elbow_preview, 0.0, 90.0, "%.0f")
                if ch and st.phase == "parked":
                    m.elbow_preview = v
                    m.pose(cam=st.cam_deg)
                    self.sim.apply()
            if imgui.tree_node(f"Mount adjusters (mm)##{side}"):
                for k, (lo, hi) in m.ranges.items():
                    ch, v = imgui.slider_float(f"{k}##{side}", m.adjust[k], lo, hi, "%.1f")
                    if ch and st.phase == "parked":
                        m.set_adjust({k: v})
                        self.sim.apply()
                if imgui.button(f"nominal##{side}") and st.phase == "parked":
                    m.set_adjust(dict(m.nominal))
                    self.sim.apply()
                imgui.text(f"contact {m.contact:.0f} deg, release {m.release:.0f} deg, press {m.peak_m * 1000:.1f} mm"
                           + ("" if m.usable else "  NOT USABLE on this lever"))
                imgui.tree_pop()

    def _gui_view(self):
        if not imgui.collapsing_header("Inspection camera (viewer)"):
            return
        for i, name in enumerate(PRESETS):
            if imgui.button(name):
                self.set_preset(name)
            if i % 3 != 2:
                imgui.same_line()
        imgui.new_line()
        if imgui.button("Webcam POV (V)"):
            self.webcam_pov()
        imgui.same_line()
        if imgui.button("Reset view (R)"):
            self.set_preset("1 Hero 3/4")
        ch, v = imgui.slider_float("viewer FOV", float(self.view_cam.fov), 10, 100, "%.0f deg")
        if ch:
            self.view_cam.fov = v
        ch, self.show_frustum = imgui.checkbox("show webcam frustum (F)", self.show_frustum)
        if ch:
            self.frustum_obj.visible = self.show_frustum
        imgui.text_disabled("mouse: L-drag orbit, R-drag pan, wheel zoom; WASD/QE fly")

    def _gui_webcam(self):
        if not imgui.collapsing_header("Webcam: intrinsics & pose", imgui.TreeNodeFlags_.default_open):
            return
        cam = self.webcam
        cfg = cam.cfg
        _, self.preview_on = imgui.checkbox("live preview", self.preview_on)
        res_names = [f"{w}x{h}" for w, h in RESOLUTIONS]
        cur = tuple(cfg.get("resolution", [1280, 720]))
        ch, idx = imgui.combo("resolution", RESOLUTIONS.index(cur) if cur in RESOLUTIONS else 1, res_names)
        if ch:
            self._cfg_change({"resolution": list(RESOLUTIONS[idx])})
        ch, v = imgui.slider_float("fps", float(cfg.get("fps", 30)), 5, 60, "%.0f")
        if ch:
            cfg["fps"] = v
        pj = cfg.setdefault("projection", {"mode": "fov", "diagonal_deg": 78})
        modes = ["fov", "focal_mm"]
        ch, idx = imgui.combo("projection", modes.index(pj.get("mode", "fov")) if pj.get("mode") in modes else 0, modes)
        if ch:
            m = cam.model
            if modes[idx] == "focal_mm":
                self._cfg_change({"projection": {"mode": "focal_mm", "focal_length_mm": float(m.fx * m.pixel_size_um / 1000),
                                                 "sensor_width_mm": float(pj.get("sensor_width_mm", 4.8))}})
            else:
                self._cfg_change({"projection": {"mode": "fov", "diagonal_deg": float(m.fov_deg()[2])}})
        if pj.get("mode") == "focal_mm":
            ch, v = imgui.slider_float("focal length (mm)", float(pj["focal_length_mm"]), 1.0, 20.0, "%.2f")
            if ch:
                self._cfg_change({"projection": {"focal_length_mm": v}})
            ch, v = imgui.slider_float("sensor width (mm)", float(pj.get("sensor_width_mm", 4.8)), 2.0, 12.0, "%.2f")
            if ch:
                self._cfg_change({"projection": {"sensor_width_mm": v}})
        else:
            ch, v = imgui.slider_float("diagonal FOV", float(pj.get("diagonal_deg", 78)), 20, 140, "%.1f deg")
            if ch:
                self._cfg_change({"projection": {"diagonal_deg": v}})
        po = list(pj.get("principal_offset_px", [0.0, 0.0]))
        ch, v = imgui.drag_float2("principal offset px", po, 0.5, -200, 200, "%.1f")
        if ch:
            self._cfg_change({"projection": {"principal_offset_px": v}})
        m = cam.model
        hf, vf, df = m.fov_deg()
        imgui.text_disabled(f"K: fx {m.fx:.1f} fy {m.fy:.1f} cx {m.cx:.1f} cy {m.cy:.1f} | HFOV {hf:.1f} VFOV {vf:.1f} DFOV {df:.1f}")
        imgui.text_disabled(f"focal {m.fx*m.pixel_size_um/1000:.2f} mm, pixel {m.pixel_size_um:.2f} um")
        dc = cfg.setdefault("distortion", {"enabled": True, "coeffs": [0, 0, 0, 0, 0]})
        ch, en = imgui.checkbox("lens distortion", bool(dc.get("enabled", True)))
        if ch:
            self._cfg_change({"distortion": {"enabled": en}})
        k = list(dc.get("coeffs", [0, 0, 0, 0, 0]))
        ch1, k12 = imgui.drag_float3("k1 k2 k3", [k[0], k[1], k[4]], 0.002, -1, 1, "%.3f")
        ch2, p12 = imgui.drag_float2("p1 p2", [k[2], k[3]], 0.0005, -0.1, 0.1, "%.4f")
        if ch1 or ch2:
            dc["coeffs"] = [k12[0], k12[1], p12[0], p12[1], k12[2]]
        if imgui.is_item_deactivated_after_edit() or (ch1 and not imgui.is_mouse_down(0)):
            self._cfg_change({"distortion": {"coeffs": dc["coeffs"]}})
        clip = cfg.setdefault("clip", {"near": 0.02, "far": 20})
        ch, v = imgui.drag_float2("near / far (m)", [clip["near"], clip["far"]], 0.005, 0.001, 100, "%.3f")
        if ch:
            self._cfg_change({"clip": {"near": max(v[0], 0.001), "far": max(v[1], v[0] + 0.01)}})

        imgui.separator()
        pose = cfg.setdefault("pose", {"mode": "look_at"})
        if pose.get("mode") != "look_at":
            m = cam.model
            pose.update({"mode": "look_at", "position": m.position.tolist(), "target": (m.position + 0.4 * m.R_wc[:, 2]).tolist()})
        ch, p = imgui.drag_float3("position (m)", list(pose["position"]), 0.002, -3, 3, "%.3f")
        if ch:
            self._cfg_change({"pose": {"position": p}})
        ch, t = imgui.drag_float3("look-at target (m)", list(pose["target"]), 0.002, -3, 3, "%.3f")
        if ch:
            self._cfg_change({"pose": {"target": t}})
        ch, r = imgui.slider_float("roll (deg)", float(pose.get("roll_deg", 0.0)), -45, 45, "%.1f")
        if ch:
            self._cfg_change({"pose": {"roll_deg": r}})
        y, pch, rl = cam.model.ypr
        imgui.text_disabled(f"yaw {y:.1f}  pitch {pch:.1f}  roll {rl:.1f} deg   (extrinsics: see Save)")
        if imgui.button("Webcam <- current view"):
            self.webcam_from_view()
        imgui.same_line()
        if imgui.button("Reload camera.yaml"):
            self.webcam.cfg = load_yaml("configs/camera.yaml")
            self._cfg_change({})
        imgui.same_line()
        if imgui.button("Save camera.yaml"):
            save_yaml(cam.cfg, "configs/camera.yaml")
            self.status = "saved configs/camera.yaml"

    def _gui_sensor(self):
        if not imgui.collapsing_header("Webcam: sensor / image formation"):
            return
        sc = self.webcam.cfg.setdefault("sensor", {})
        ch, v = imgui.slider_float("exposure (EV)", float(sc.get("exposure_ev", 0.0)), -4, 4, "%.2f")
        if ch:
            self._sensor_change({"exposure_ev": v})
        ch, v = imgui.checkbox("auto exposure", bool(sc.get("auto_exposure", False)))
        if ch:
            self._sensor_change({"auto_exposure": v})
        wb = sc.setdefault("white_balance", {"mode": "fixed", "temperature_k": 4300})
        ch, idx = imgui.combo("white balance", WB_MODES.index(wb.get("mode", "fixed")), WB_MODES)
        if ch:
            self._sensor_change({"white_balance": {"mode": WB_MODES[idx]}})
        if wb.get("mode") == "fixed":
            ch, v = imgui.slider_float("WB temperature (K)", float(wb.get("temperature_k", 4300)), 2500, 9000, "%.0f")
            if ch:
                self._sensor_change({"white_balance": {"temperature_k": v}})
        nz = sc.setdefault("noise", {"enabled": True, "shot": 0.0025, "read": 0.0015, "row": 0.0006})
        ch, v = imgui.checkbox("sensor noise", bool(nz.get("enabled", True)))
        if ch:
            self._sensor_change({"noise": {"enabled": v}})
        ch, v = imgui.slider_float("shot noise", float(nz.get("shot", 0.0025)), 0, 0.03, "%.4f")
        if ch:
            self._sensor_change({"noise": {"shot": v}})
        ch, v = imgui.slider_float("read noise", float(nz.get("read", 0.0015)), 0, 0.03, "%.4f")
        if ch:
            self._sensor_change({"noise": {"read": v}})
        mb = sc.setdefault("motion_blur", {"enabled": False, "exposure_time_s": 0.012, "samples": 6})
        ch, v = imgui.checkbox("motion blur", bool(mb.get("enabled", False)))
        if ch:
            self._sensor_change({"motion_blur": {"enabled": v}})
        if mb.get("enabled"):
            ch, v = imgui.slider_float("exposure time (ms)", float(mb.get("exposure_time_s", 0.012)) * 1000, 1, 33, "%.1f")
            if ch:
                self._sensor_change({"motion_blur": {"exposure_time_s": v / 1000}})
            ch, v = imgui.slider_int("blur sub-frames", int(mb.get("samples", 6)), 2, 16)
            if ch:
                self._sensor_change({"motion_blur": {"samples": v}})
        for key, lo, hi in (("vignetting", 0.0, 0.8), ("sharpening", 0.0, 1.5), ("chromatic_aberration_px", 0.0, 3.0)):
            ch, v = imgui.slider_float(key.replace("_", " "), float(sc.get(key, 0.0)), lo, hi, "%.2f")
            if ch:
                self._sensor_change({key: v})
        jp = sc.setdefault("jpeg", {"enabled": True, "quality": 85})
        ch, v = imgui.checkbox("MJPEG compression", bool(jp.get("enabled", True)))
        if ch:
            self._sensor_change({"jpeg": {"enabled": v}})
        imgui.same_line()
        ch, v = imgui.slider_int("quality", int(jp.get("quality", 85)), 5, 100)
        if ch:
            self._sensor_change({"jpeg": {"quality": v}})
        gm = ["srgb", "filmic"]
        ch, idx = imgui.combo("tone curve", gm.index(sc.get("gamma", "srgb")), gm)
        if ch:
            self._sensor_change({"gamma": gm[idx]})

    def _gui_env(self):
        if not imgui.collapsing_header("Environment, lighting & randomisation"):
            return
        ec = self.sim.env_cfg
        tb = ec["table"]
        ch, idx = imgui.combo("table surface", TABLES.index(tb.get("material", "dark_wood")), TABLES)
        if ch:
            tb["material"] = TABLES[idx]
            self._env_rebuild()
        for name in ("ambient", "ceiling", "window"):
            ch, v = imgui.slider_float(f"{name} light", self.light_scale[name], 0.0, 3.0, "%.2fx")
            if ch:
                self.light_scale[name] = v
                for ln in self.sim.renderer.light_nodes:
                    if ln.name == name:
                        ln.intensity = self._light_base.get(name, 1.0) * v
                self.last_capture_t = -1e9
        cl = ec.setdefault("clutter", {"enabled": False})
        ch, v = imgui.checkbox("desk clutter", bool(cl.get("enabled", False)))
        if ch:
            cl["enabled"] = v
            self._env_rebuild()
        imgui.separator()
        presets = ["baseline", "realistic", "stress"]
        _, self.rand_preset = imgui.combo("randomisation preset", self.rand_preset, presets)
        _, self.rand_seed = imgui.input_int("randomisation seed", self.rand_seed)
        if imgui.button("Apply randomisation"):
            self.apply_randomization(presets[self.rand_preset], self.rand_seed)
        imgui.same_line()
        if imgui.button("Next seed"):
            self.rand_seed += 1
            self.apply_randomization(presets[self.rand_preset], self.rand_seed)
        imgui.same_line()
        if imgui.button("Restore defaults"):
            self.restore_defaults()

    def _gui_output(self):
        if not imgui.collapsing_header("Recording, export & streaming"):
            return
        out = SIM_ROOT / "outputs"
        if self.recorder is None:
            if imgui.button("Start recording webcam (mp4 + GT jsonl)"):
                path = out / "recordings" / time.strftime("webcam_%Y%m%d_%H%M%S.mp4")
                self.recorder = Recorder(path, self.webcam.width, self.webcam.height, self.webcam.fps, True, True, self.webcam.describe())
                self.status = f"recording -> {path.relative_to(SIM_ROOT)}"
        else:
            if imgui.button(f"Stop recording ({self.recorder.n} frames)"):
                self.recorder.close()
                self.status = f"saved {self.recorder.n} frames -> {self.recorder.path.relative_to(SIM_ROOT)}"
                self.recorder = None
        if imgui.button("Screenshot webcam frame"):
            p = out / "screenshots" / time.strftime("webcam_%Y%m%d_%H%M%S.png")
            p.parent.mkdir(parents=True, exist_ok=True)
            if self.webcam.last_frame is not None:
                cv2.imwrite(str(p), self.webcam.last_frame)
                self.status = f"saved {p.relative_to(SIM_ROOT)}"
        imgui.same_line()
        if imgui.button("Screenshot 3D view"):
            p = out / "screenshots" / time.strftime("view_%Y%m%d_%H%M%S.png")
            p.parent.mkdir(parents=True, exist_ok=True)
            img = self.renderer.snapshot()
            cv2.imwrite(str(p), cv2.cvtColor(np.asarray(img), cv2.COLOR_RGBA2BGR))
            self.status = f"saved {p.relative_to(SIM_ROOT)}"
        if imgui.button("Stop shared-memory stream" if self.stream else "Start shared-memory stream"):
            self.toggle_stream()
        imgui.text_disabled("Vision source: sim:autohoops_cam")

    # Applying changes made in the panel
    def _cfg_change(self, changes):
        try:
            self.webcam.configure(changes)
            self._build_frustum()
            self.last_capture_t = -1e9
        except Exception as e:  # an invalid setting shows a message instead of closing the viewer
            self.status = f"camera config error: {e}"

    def _sensor_change(self, changes):
        self.webcam.configure({"sensor": changes})
        self.last_capture_t = -1e9

    def _env_rebuild(self):
        self.sim.set_environment_config(self.sim.env_cfg)
        self._light_base = {ln.name: ln.intensity for ln in self.sim.renderer.light_nodes}
        self.light_scale = {k: 1.0 for k in self.light_scale}
        self.last_capture_t = -1e9

    def apply_randomization(self, preset, seed):
        from simulation.randomization import Randomizer
        if not hasattr(self, "_defaults"):
            self._defaults = (copy.deepcopy(self.sim.env_cfg), copy.deepcopy(self.webcam.cfg), copy.deepcopy(self.sim.motion_cfg))
        rz = Randomizer(preset)
        env_cfg, cam_cfg, motion_cfg = rz.sample(seed, *self._defaults)
        self.sim.set_environment_config(env_cfg, seed)
        self.sim.set_motion_config(motion_cfg)
        self.webcam.cfg = cam_cfg
        self._cfg_change({})
        self._light_base = {ln.name: ln.intensity for ln in self.sim.renderer.light_nodes}
        self.status = f"randomised: preset={preset} seed={seed}"

    def restore_defaults(self):
        if hasattr(self, "_defaults"):
            env_cfg, cam_cfg, motion_cfg = copy.deepcopy(self._defaults)
            self.sim.set_environment_config(env_cfg)
            self.sim.set_motion_config(motion_cfg)
            self.webcam.cfg = cam_cfg
            self._cfg_change({})
            self._light_base = {ln.name: ln.intensity for ln in self.sim.renderer.light_nodes}
            self.status = "defaults restored"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quality", choices=["interactive", "high_fidelity"], default=None)
    ap.add_argument("--camera", default="configs/camera.yaml")
    ap.add_argument("--size", default="1600x960")
    ap.add_argument("--stream", action="store_true", help="publish webcam frames to shared memory 'autohoops_cam'")
    ap.add_argument("--vision", action="store_true", help="track rim, ball and fitted red launcher in the webcam preview")
    ap.add_argument("--masks", action="store_true", help="start vision tracking and show both detector masks")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--auto-shoot", action="store_true", help="use webcam tracking to time shots from the simulated red cup")
    mode.add_argument("--practice", action="store_true", help="inspect a centered red-lane shot in slow motion, L to launch")
    ap.add_argument("--hoop-replay", choices=("1032", "1033"), help="replay the measured hoop offsets from one recording")
    ap.add_argument("--screenshot", default=None, help="render offscreen and save a screenshot of the full UI, then exit")
    ap.add_argument("--preset", choices=list("123456789"), help="view to start from")
    ap.add_argument("--overlay", action="store_true", help="start with the label overlay on")
    ap.add_argument("--mechanism", action="store_true", help="fit the printed servo mechanism (raises the game 45 mm)")
    ap.add_argument("--fire", type=float, default=None, help="with --mechanism --screenshot: cam angle to show (0 = release)")
    ap.add_argument("--yaw", type=float, default=0.0, help="with --mechanism: launcher yaw in degrees")
    ap.add_argument("--nose", default=None, help="with --mechanism: fit this nose (S12, M15, L18, X22, or X22T for the two-joint nose)")
    ap.add_argument("--elbow", type=float, default=0.0, help="with --nose X22T: how far to fold the second joint while parked (deg)")
    ap.add_argument("--hide-ui", action="store_true", help="start with the panels hidden (H toggles them)")
    ap.add_argument("--run-seconds", type=float, default=0, help="close the window after N seconds")
    a = ap.parse_args(argv)
    if a.practice and a.hoop_replay:
        ap.error("--practice centers the hoop and cannot be used with --hoop-replay")
    w, h = map(int, a.size.lower().split("x"))
    v = Viewer((w, h), offscreen=a.screenshot is not None, quality=a.quality, camera_config=a.camera, stream=a.stream, mechanism=a.mechanism or a.auto_shoot or a.vision or a.masks)
    if a.hoop_replay:
        v.sim.set_motion_config({**v.sim.motion_cfg, **hoop_replay(a.hoop_replay)}, keep_time=False)
    if a.practice:
        v.start_practice()
    elif "red" in v.sim.launchers:
        v.sim.set_shooting(True)
        v._update_arc()
        v.set_preset("8 Launcher")
    if a.preset:
        v.set_preset([p for p in PRESETS if p.startswith(a.preset)][0])
    v.preview_overlay = a.overlay
    if a.auto_shoot:
        v.set_auto_shooting(True)
    elif a.vision or a.masks:
        v.set_vision_tracking(True)
    v.show_vision_masks = a.masks
    v.gui_visible = not a.hide_ui
    for m in v.sim.launchers.values():
        if a.nose:
            m.set_adjust(nose=a.nose)
            m.elbow_preview = a.elbow
            m.pose(cam=m.park)
        m.aim(a.yaw)
        if a.screenshot:
            m.pose(yaw=a.yaw, cam=a.fire)
    if a.screenshot:
        v.sim.set_time(0.6)
        v._update_arc()
        v.playing = False
        v.screenshot(a.screenshot, ticks=4)
        print("saved", a.screenshot)
        return
    if a.run_seconds > 0:
        t_end = time.perf_counter() + a.run_seconds
        tick = v.tick

        def timed_tick():
            tick()
            if time.perf_counter() > t_end:
                fps = 1.0 / max(np.mean(v.fps_hist), 1e-6)
                print(f"viewer ran {a.run_seconds:.0f}s OK, last-60-tick FPS {fps:.1f}, webcam frames {v.webcam.frame_index}")
                v.canvas.close()
        v.tick = timed_tick
    v.run()


if __name__ == "__main__":
    main()
