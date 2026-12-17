"""Scene setup and offscreen rendering with pygfx on wgpu (Metal).

One SimRenderer holds the product, environment and lights, and renders the
webcam image, the label passes (IDs and depth) and the viewer.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pygfx as gfx
from PIL import Image

from .product.builder import ProductModel, Part
from .environment import EnvironmentModel, srgb_to_linear
from .camera_model import CameraModel

# ------------------------------------------------------------------ globals
_SHADOW_MAP_SIZE = [2048]
try:  # float32 targets are used for exact ID / depth ground-truth passes
    import pygfx.renderers.wgpu as _gw
    _gw.enable_wgpu_features("float32-blendable", "float32-filterable")
except Exception as _e:  # pragma: no cover
    print("warning: could not enable float32 features:", _e)


def set_shadow_map_size(n: int):
    """pygfx hard-codes the shadow-map size (1024); patch it for quality levels."""
    from pygfx.renderers.wgpu.engine import renderstate as rs

    _SHADOW_MAP_SIZE[0] = int(n)
    cls = rs.LightRenderState
    if not getattr(cls, "_ah_patched", False):
        orig = cls._setup_light_resources

        def _setup_light_resources(self):
            self.shadow_map_size = (_SHADOW_MAP_SIZE[0], _SHADOW_MAP_SIZE[0])
            return orig(self)

        cls._setup_light_resources = _setup_light_resources
        cls._ah_patched = True


# Semantic class ids used by the segmentation mask
SEMANTIC_IDS = {
    "background": 0, "environment": 1, "table": 2, "product": 3, "side_net": 4,
    "launcher": 5, "ball": 6, "clutter": 7, "occluder": 8, "mechanism": 9,
    "backboard_red": 10, "rim_red": 11, "net_red": 12, "hoop_other_red": 13,
    "backboard_blue": 20, "rim_blue": 21, "net_blue": 22, "hoop_other_blue": 23,
    "aruco_marker": 30, "aruco_quiet": 31, "aruco_board": 32, "aruco_court": 33,
}


class KCamera(gfx.PerspectiveCamera):
    """Perspective camera with an explicit (off-axis) projection matrix."""

    def __init__(self):
        super().__init__(50, 16 / 9)
        self._P = np.eye(4)

    def set_projection(self, P):
        self._P = np.asarray(P, float)
        self.flag_update()

    def _update_projection_matrix(self):
        m = self._P.copy()
        m.flags.writeable = False
        return m


def camera_world_matrix(cam: CameraModel):
    """pygfx (OpenGL-style: -z forward, +y up) world matrix of a CV camera."""
    R = cam.R_wc
    M = np.eye(4)
    M[:3, 0] = R[:, 0]
    M[:3, 1] = -R[:, 1]
    M[:3, 2] = -R[:, 2]
    M[:3, 3] = cam.position
    return M


def _to_texture(img: Image.Image, srgb=True):
    a = np.asarray(img.convert("RGBA"))
    a = np.ascontiguousarray(np.flipud(a))  # our UV convention: v up (OpenGL); pygfx samples row 0 at v=0
    return gfx.Texture(a, dim=2, colorspace="srgb" if srgb else "physical", generate_mipmaps=True)


class SimRenderer:
    def __init__(self, product: ProductModel, env: EnvironmentModel, quality: dict | None = None):
        self.quality = quality or {}
        set_shadow_map_size(self.quality.get("shadow_map_size", 2048))
        self.scene = gfx.Scene()
        self.product = product
        self.env = env
        self.nodes: dict[str, gfx.WorldObject] = {}
        self.parts: dict[str, Part] = {}
        self._textures: dict[str, gfx.Texture] = {}
        self._materials: dict[str, gfx.Material] = {}
        self._targets = {}
        self._env_map = None
        self.env_root = None
        self.product_root = None
        self.light_nodes = []
        self._build_env_map()
        self._build_product()
        self._build_environment(env)
        self._id_materials = {}

    # ------------------------------------------------------------ materials
    def _texture(self, key, path_or_img, srgb=True):
        if key not in self._textures:
            img = path_or_img if isinstance(path_or_img, Image.Image) else Image.open(path_or_img)
            self._textures[key] = _to_texture(img, srgb)
        return self._textures[key]

    def _make_material(self, key, spec, texture_lookup):
        kw = dict(color=spec.get("color", "#FFFFFF"), roughness=float(spec.get("roughness", 0.5)),
                  metalness=float(spec.get("metalness", 0.0)))
        if spec.get("map"):
            kw["map"] = texture_lookup(spec["map"])
        if spec.get("emissive"):
            kw["emissive"] = spec["emissive"]
        if spec.get("emissive_map"):
            kw["emissive_map"] = texture_lookup(spec["emissive_map"])
            kw["emissive"] = "#FFFFFF"
        if "emissive_intensity" in spec:
            kw["emissive_intensity"] = float(spec["emissive_intensity"])
        m = gfx.MeshStandardMaterial(**kw)
        m.side = "both"
        if self._env_map is not None:
            m.env_map = self._env_map
            m.env_map_intensity = float(spec.get("env_map_intensity", 1.0)) * self.env.env_params.get("intensity", 0.6)
        return m

    def material(self, key):
        return self._materials[key]

    # ---------------------------------------------------------------- build
    def _add_parts(self, parts, root_parent, mat_lookup):
        for p in parts:
            if p.mesh is None:
                obj = gfx.Group()
            else:
                m = p.mesh
                geo = gfx.Geometry(positions=m.positions, normals=m.normals, texcoords=m.uvs, indices=m.faces)
                obj = gfx.Mesh(geo, mat_lookup(p.material))
                obj.cast_shadow = p.cast_shadow
                obj.receive_shadow = p.receive_shadow
            obj.local.matrix = p.matrix
            obj.name = p.name
            parent = self.nodes.get(p.parent) if p.parent else root_parent
            (parent or root_parent).add(obj)
            self.nodes[p.name] = obj
            self.parts[p.name] = p

    def _build_product(self):
        P = self.product.params
        tex = self.product.textures

        def tl(name):
            return self._texture("product/" + name, tex[name])

        mats = P["materials"]

        def ml(key):
            k = "product/" + key
            if k not in self._materials:
                self._materials[k] = self._make_material(k, mats[key], tl)
            return self._materials[k]

        self.product_root = gfx.Group()
        self.product_root.name = "product_root"
        self.scene.add(self.product_root)
        self._add_parts(self.product.parts, self.product_root, ml)
        self._hoop_origin = {side: h.carriage_origin.copy() for side, h in self.product.hoops.items()}

    def _build_environment(self, env: EnvironmentModel):
        if self.env_root is not None:
            self.scene.remove(self.env_root)
            for n in [k for k, p in self.parts.items() if p.semantic in ("environment", "table", "clutter", "occluder")]:
                self.nodes.pop(n, None)
                self.parts.pop(n, None)
        for ln in self.light_nodes:
            self.scene.remove(ln)
        self.light_nodes = []
        self.env = env
        self.env_root = gfx.Group()
        self.env_root.name = "environment_root"
        self.scene.add(self.env_root)
        gen = id(env)

        def tl(name):
            return self._texture(f"env{gen}/{name}", env.textures[name])

        def ml(key):
            k = f"env{gen}/{key}"
            if k not in self._materials:
                spec = env.materials[key]
                if spec.get("unlit_color"):
                    self._materials[k] = gfx.MeshBasicMaterial(color=spec.get("emissive", "#FFFFFF"))
                else:
                    self._materials[k] = self._make_material(k, spec, tl)
            return self._materials[k]

        self._add_parts(env.parts, self.env_root, ml)
        for L in env.lights:
            col = tuple(np.clip(L.color, 0, 1))
            if L.kind == "ambient":
                n = gfx.AmbientLight(col, L.intensity)
            elif L.kind == "directional":
                n = gfx.DirectionalLight(col, L.intensity, cast_shadow=L.cast_shadow)
                n.local.position = tuple(L.position)
                n.target.local.position = tuple(L.target)
                n.shadow.camera.width = L.shadow_extent
                n.shadow.camera.height = L.shadow_extent
                n.shadow.camera.depth_range = (-5, 5)
                n.shadow.bias = 0.0008
            elif L.kind == "spot":
                n = gfx.SpotLight(col, L.intensity, angle=np.radians(L.angle_deg) / 2, penumbra=L.penumbra,
                                  cast_shadow=L.cast_shadow, decay=2.0, distance=0)
                n.local.position = tuple(L.position)
                n.look_at(tuple(L.target))
                n.shadow.bias = 0.0002
            else:
                n = gfx.PointLight(col, L.intensity, cast_shadow=L.cast_shadow, decay=2.0)
                n.local.position = tuple(L.position)
            n.name = L.name
            self.scene.add(n)
            self.light_nodes.append(n)
        self._id_materials = {}

    def set_environment(self, env: EnvironmentModel):
        old_keys = [k for k in self._materials if k.startswith("env")]
        for k in old_keys:
            self._materials.pop(k, None)
        for k in [k for k in self._textures if k.startswith("env")]:
            self._textures.pop(k, None)
        self._build_environment(env)
        if self._env_map_params_changed(env):
            self._build_env_map()
            for m in self._materials.values():
                if isinstance(m, gfx.MeshStandardMaterial):
                    m.env_map = self._env_map

    def _env_map_params_changed(self, env):
        return True

    # ------------------------------------------------------------- env map
    def _build_env_map(self, size=128):
        """Analytic indoor environment cube map (walls, ceiling panel, window, floor)."""
        ep = self.env.env_params
        faces = []
        # Cube face directions (WebGPU/D3D convention): +X, -X, +Y, -Y, +Z, -Z, in a Y-up cube space.
        a = (np.arange(size) + 0.5) / size * 2 - 1
        U, V = np.meshgrid(a, a)
        dirs = [
            (np.ones_like(U), -V, -U), (-np.ones_like(U), -V, U),
            (U, np.ones_like(U), V), (U, -np.ones_like(U), -V),
            (U, -V, np.ones_like(U)), (-U, -V, -np.ones_like(U)),
        ]
        wall = srgb_to_linear(ep["wall"])
        floor = srgb_to_linear(ep["floor"])
        ceil = srgb_to_linear(ep["ceiling"])
        for (x, y, z) in dirs:
            d = np.stack([x, y, z], -1)
            d /= np.linalg.norm(d, axis=-1, keepdims=True)
            # cube space (Y up) -> world (Z up): world = (x, -z, y)
            wx, wy, wz = d[..., 0], -d[..., 2], d[..., 1]
            up = np.clip(wz, -1, 1)
            col = np.where(up[..., None] > 0.0, wall * (0.75 + 0.25 * up[..., None]), floor * (0.6 + 0.4 * (1 + up[..., None])))
            col = np.where(up[..., None] > 0.82, ceil, col)
            # ceiling lamp
            lamp = np.exp(-((1 - up) / 0.02))[..., None] * 6.0 * ep["lamp_color"]
            col = col + lamp
            if ep.get("window_dir") is not None:
                wd = np.asarray(ep["window_dir"], float)
                wd /= np.linalg.norm(wd)
                dot = wx * wd[0] + wy * wd[1] + wz * wd[2]
                col = col + (np.clip((dot - 0.88) / 0.04, 0, 1) ** 2)[..., None] * 3.0 * ep["window_color"]
            faces.append(np.concatenate([col, np.ones_like(col[..., :1])], -1).astype(np.float32))
        data = np.stack(faces, 0)
        self._env_map = gfx.Texture(data, dim=2, size=(size, size, 6), generate_mipmaps=True, colorspace="physical")

    # ------------------------------------------------------------- dynamic
    def set_ball_position(self, position):
        ball = self.nodes["ball_00"]
        ball.visible = position is not None
        if ball.visible:
            ball.local.position = position

    def set_hoop_offset(self, side: str, s: float):
        o = self._hoop_origin[side]
        self.nodes[f"hoop_{side}"].local.position = (o[0], o[1] + s, o[2])

    def set_launcher_yaw(self, side: str, yaw_deg: float):
        from .product.geometry import Rz
        self.nodes[f"launcher_turntable_{side}"].local.matrix = Rz(np.radians(yaw_deg))

    def set_launcher_pose(self, side, yaw_deg, lever_rad):
        from .product.geometry import Ry
        self.set_launcher_yaw(side, yaw_deg)
        name = f"launcher_lever_{side}"
        self.nodes[name].local.matrix = self.product.part(name).matrix @ Ry(lever_rad)

    def set_launcher_state(self, side: str, st):
        """Pose the lever and, where fitted, the servo mechanism (st: simulation.mechanism.LauncherState)."""
        from .product.geometry import T, Ry
        self.set_launcher_pose(side, st.yaw_deg, np.radians(st.lever_deg))
        if f"mech_cam_{side}" in self.nodes:    # cam and nose turn about -y (positive = past the release)
            from .mechanism import shift
            m = self.product.mechanism
            nom = m["adjust"]["nominal"]
            for g in ("static", "yaw"):          # adjuster positions: slots and spacers on the printed mount
                for adj in {p["adjuster"] for p in m["parts"] if p["group"] == g}:
                    M = T(*(np.array(shift(adj, st.adjust, nom)) / 1000))
                    if adj == "beamspacer" and nom["beam_spacer"]:     # spacers are drawn at the nominal thickness: stretch them
                        k = max(st.adjust["beam_spacer"], 0.02) / nom["beam_spacer"]
                        h = m["adjust"]["bar_h_m"]
                        M = M @ np.diag([1, 1, k, 1]); M[2, 3] = -h * (1 - k)
                    self.nodes[f"mech_{g}_{adj}_{side}"].local.matrix = M
            self.nodes[f"mech_cam_{side}"].local.matrix = T(*m["shaft"]) @ Ry(-np.radians(st.cam_deg))
            self.nodes[f"mech_nose_{side}"].local.matrix = T(*m["pivot"]) @ Ry(-np.radians(st.fold_deg))
            for n in m["cam"]["noses"]:
                self.nodes[f"mech_nose_{n}_{side}"].visible = n == st.nose

    def set_led_text(self, side: str, text: str):
        from .product.textures import led_display_texture
        node = self.nodes.get(f"led_display_{side}")
        if node is None:
            return
        tex = _to_texture(led_display_texture(text))
        node.material.map = tex
        node.material.emissive_map = tex

    def set_visible(self, name, visible):
        if name in self.nodes:
            self.nodes[name].visible = visible

    # ---------------------------------------------------------------- render
    def _target(self, W, H, ssaa, precision):
        key = (W, H, ssaa, precision)
        if key not in self._targets:
            from rendercanvas.offscreen import RenderCanvas

            canvas = RenderCanvas(size=(W, H), pixel_ratio=1)
            r = gfx.renderers.WgpuRenderer(canvas, pixel_ratio=ssaa, color_precision=precision, ppaa="none" if ssaa > 1 else self.quality.get("ppaa", "fxaa"))
            cam = KCamera()
            self._targets[key] = (canvas, r, cam)
        return self._targets[key]

    def _configure_cam(self, kc: KCamera, cam: CameraModel, W, H, K):
        kc.set_projection(cam.opengl_projection(W, H, K))
        kc.local.matrix = camera_world_matrix(cam)

    def render_linear(self, cam: CameraModel, W, H, K, ssaa=1):
        """Linear-light HDR RGB (H, W, 3) float32 rendered with intrinsics K at W x H."""
        canvas, r, kc = self._target(W, H, ssaa, "float16")
        self._configure_cam(kc, cam, W, H, K)
        r.render(self.scene, kc)
        img = r.snapshot()[..., :3].astype(np.float32)
        if img.shape[0] != H or img.shape[1] != W:
            import cv2
            img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
        return img

    def render_srgb8(self, cam: CameraModel, W, H, K, ssaa=1):
        canvas, r, kc = self._target(W, H, ssaa, "uint8")
        self._configure_cam(kc, cam, W, H, K)
        canvas.request_draw(lambda: r.render(self.scene, kc))
        img = np.asarray(canvas.draw())[..., :3]
        return img.copy()

    # --------------------------------------------------------- ground truth
    def _id_color(self, obj_name):
        p = self.parts.get(obj_name)
        sem = p.semantic if p else "product"
        if sem in ("backboard", "rim", "net", "hoop_other", "hoop"):
            side = "red" if obj_name.endswith("_red") else "blue"
            sem = f"{sem}_{side}"
        sid = SEMANTIC_IDS.get(sem, SEMANTIC_IDS["product"])
        return sid

    def _id_depth_target(self, W, H):
        key = ("iddepth", W, H)
        if key not in self._targets:
            from rendercanvas.offscreen import RenderCanvas
            from pygfx.renderers.wgpu.engine.effectpasses import EffectPass

            class IdDepthPass(EffectPass):
                """Pack (id colour, raw depth) into one float32 target: one render, one readback."""
                USES_DEPTH = True
                wgsl = """
                    @fragment
                    fn fs_main(varyings: Varyings) -> @location(0) vec4<f32> {
                        let texIndex = vec2i(varyings.position.xy);
                        let depth = textureLoad(depthTex, texIndex, 0);
                        let color = textureLoad(colorTex, texIndex, 0);
                        return vec4f(color.r, depth, 0.0, 1.0);
                    }
                """
            canvas = RenderCanvas(size=(W, H), pixel_ratio=1)
            r = gfx.renderers.WgpuRenderer(canvas, pixel_ratio=1, color_precision="float32", ppaa="none")
            r.effect_passes = [IdDepthPass()]
            self._targets[key] = (canvas, r, KCamera())
        return self._targets[key]

    @staticmethod
    def _decode_ids(val):
        # colours are linear in float32 targets; our ids were specified as sRGB -> invert
        val = val.astype(np.float64)
        val = np.where(val <= 0.0031308, 12.92 * val, 1.055 * np.power(np.clip(val, 0, None), 1 / 2.4) - 0.055)
        return np.clip(np.rint(val * 255), 0, 255).astype(np.uint8)

    def _swap_id_materials(self, only):
        swapped, hidden = [], []
        for name, obj in self.nodes.items():
            if isinstance(obj, gfx.Mesh):
                sid = self._id_color(name)
                if only is not None and sid not in only:
                    if obj.visible:
                        hidden.append(obj)
                        obj.visible = False
                    continue
                if sid not in self._id_materials:
                    v = sid / 255.0
                    self._id_materials[sid] = gfx.MeshBasicMaterial(color=(v, v, v, 1.0), side="both")
                swapped.append((obj, obj.material))
                obj.material = self._id_materials[sid]
        return swapped, hidden

    @staticmethod
    def _restore(swapped, hidden):
        for obj, m in swapped:
            obj.material = m
        for obj in hidden:
            obj.visible = True

    def render_ids_depth(self, cam: CameraModel, W, H, K, only: set | None = None):
        """One pass -> (semantic ids (H,W) uint8, metric depth Z_c (H,W) float32, +inf = background)."""
        canvas, r, kc = self._id_depth_target(W, H)
        self._configure_cam(kc, cam, W, H, K)
        swapped, hidden = self._swap_id_materials(only)
        try:
            r.render(self.scene, kc)
            snap = r.snapshot()
        finally:
            self._restore(swapped, hidden)
        ids = self._decode_ids(snap[..., 0])
        d = snap[..., 1].astype(np.float64)
        n, f = cam.near, cam.far
        z = n * f / (f - d * (f - n))
        z[d >= 0.999999] = np.inf
        return ids, z.astype(np.float32)

    def render_ids_roi(self, cam: CameraModel, K, roi, only: set | None = None):
        """ID mask of the sub-window roi=(x0, y0, w, h) of an image with intrinsics K (pixel-exact crop)."""
        x0, y0, w, h = map(int, roi)
        Wt, Ht = int(np.ceil(w / 32) * 32), int(np.ceil(h / 32) * 32)
        Kr = np.array(K, float).copy()
        Kr[0, 2] -= x0
        Kr[1, 2] -= y0
        ids = self.render_ids(cam, Wt, Ht, Kr, only)
        return ids[:h, :w]

    def render_ids(self, cam: CameraModel, W, H, K, only: set | None = None):
        """Semantic-ID mask (H, W) uint8 (see SEMANTIC_IDS). Hard edges, no AA."""
        canvas, r, kc = self._target(W, H, 1, "float32")
        r.ppaa = "none"
        self._configure_cam(kc, cam, W, H, K)
        swapped = []
        bg_visible = []
        for name, obj in self.nodes.items():
            if isinstance(obj, gfx.Mesh):
                sid = self._id_color(name)
                if only is not None and sid not in only:
                    bg_visible.append((obj, obj.visible))
                    obj.visible = False
                    continue
                key = sid
                if key not in self._id_materials:
                    v = sid / 255.0
                    self._id_materials[key] = gfx.MeshBasicMaterial(color=(v, v, v, 1.0), side="both")
                    self._id_materials[key].color_is_transparent = False
                swapped.append((obj, obj.material))
                obj.material = self._id_materials[key]
        lights_vis = [(ln, ln.visible) for ln in self.light_nodes]
        try:
            r.render(self.scene, kc)
            snap = r.snapshot()
        finally:
            for obj, m in swapped:
                obj.material = m
            for obj, v in bg_visible:
                obj.visible = v
        # colours are linear in float32 targets; our ids were specified as sRGB -> invert
        val = snap[..., 0].astype(np.float64)
        val = np.where(val <= 0.0031308, 12.92 * val, 1.055 * np.power(np.clip(val, 0, None), 1 / 2.4) - 0.055)
        return np.clip(np.rint(val * 255), 0, 255).astype(np.uint8)

    def render_depth(self, cam: CameraModel, W, H, K):
        """Metric depth along the optical axis (Z_c, metres); +inf for background."""
        key = ("depth", W, H)
        if key not in self._targets:
            from rendercanvas.offscreen import RenderCanvas
            from pygfx.renderers.wgpu.engine.effectpasses import DepthPass

            canvas = RenderCanvas(size=(W, H), pixel_ratio=1)
            r = gfx.renderers.WgpuRenderer(canvas, pixel_ratio=1, color_precision="float32", ppaa="none")
            r.effect_passes = [DepthPass()]
            self._targets[key] = (canvas, r, KCamera())
        canvas, r, kc = self._targets[key]
        self._configure_cam(kc, cam, W, H, K)
        r.render(self.scene, kc)
        d = r.snapshot()[..., 0].astype(np.float64)
        n, f = cam.near, cam.far
        z = n * f / (f - d * (f - n))
        z[d >= 0.999999] = np.inf
        return z.astype(np.float32)
