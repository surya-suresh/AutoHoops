"""Builds the product model from configs/product.yaml.

Product frame: +Z up, origin on the table at the tower centre, +X toward the
red launcher, +Y the red player's right. Each lane has its own frame (red:
identity, blue: rotated 180 deg about Z) in which +x points toward that
player and the hoop carriage slides along +y.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import numpy as np
import yaml

from . import geometry as G
from .geometry import MeshData, T, Rx, Ry, Rz
from .mechanism import add_mechanism, add_risers, load_mechanism


@dataclass
class Part:
    name: str
    parent: str | None
    matrix: np.ndarray
    mesh: MeshData | None = None
    material: str | None = None
    cast_shadow: bool = True
    receive_shadow: bool = True
    semantic: str = "product"  # semantic class used for segmentation masks


@dataclass
class HoopInfo:
    side: str
    group: str                      # carriage group node name
    lane_matrix: np.ndarray         # lane frame -> world (includes the mechanism's lift)
    carriage_origin: np.ndarray     # carriage origin in lane frame at s=0
    rim_center_c: np.ndarray        # rim centre (top plane) in carriage frame
    rim_inner_radius: float
    rim_outer_radius: float
    rim_band_height: float
    board_outline_c: np.ndarray     # (N,3) front-face outline in carriage frame
    board_box_c: tuple              # (min xyz, max xyz) of the board body in carriage frame
    net_height: float
    net_bottom_radius: float


@dataclass
class ProductModel:
    params: dict
    parts: list[Part] = field(default_factory=list)
    hoops: dict[str, HoopInfo] = field(default_factory=dict)
    cup_centers: dict[str, np.ndarray] = field(default_factory=dict)
    textures: dict[str, Path] = field(default_factory=dict)
    markers: dict[str, dict] = field(default_factory=dict)  # scene node -> printed square
    mechanism: dict | None = None   # loaded mechanism.json when the servos are fitted

    def add(self, *a, **k):
        p = Part(*a, **k)
        self.parts.append(p)
        return p

    def part(self, name):
        for p in self.parts:
            if p.name == name:
                return p
        raise KeyError(name)


def load_params(path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


# =============================================================================
def build_product(params: dict, texture_dir: Path | None = None) -> ProductModel:
    P = params
    M = ProductModel(params=P)
    L = P["overall"]["length"]
    W = P["overall"]["width"]
    tw = P["tower"]
    th = tw["depth"] / 2.0
    x_face = th
    x_end = L / 2

    mech = P.get("mechanism") or {}
    mech = load_mechanism() if mech.get("enabled") else None
    if mech:
        # The exported cam tables describe one specific deck and tab profile.
        # Keep the measured court and rim, and use the matching contact surfaces.
        game = mech["game"]
        P["base"]["rim_height"] = game["deck_z"]
        P["launcher"]["pod_top_z"] = game["pod_top_z"]
        arm = P["launcher"]["arm"]
        arm.update(start_z=game["arm_start_z"], tip_z=game["arm_tip_z"],
                   tab_top_z=game["tab_top_z"], tab_lip_z=game["tab_lip_z"])
    lift = T(0, 0, mech["raise_m"]) if mech else np.eye(4)
    M.mechanism = mech
    M.add("product", None, lift)
    _build_tower(M, P, x_face)
    for side, rot in (("red", 0.0), ("blue", np.pi)):
        lane = f"lane_{side}"
        M.add(lane, "product", Rz(rot), semantic="product")
        _build_lane(M, P, side, lane, x_face, x_end, W)
        _build_side_nets(M, P, side, lane, x_face, x_end, W)
        _build_hoop(M, P, side, lane, x_face, lift @ Rz(rot))
        _build_launcher(M, P, side, lane, x_end)
        if mech and side in P["mechanism"]["sides"]:
            add_mechanism(M, mech, side)
    if mech:
        add_risers(M, mech, P)
    _build_balls(M, P, x_face, x_end)

    if texture_dir is not None:
        from .textures import save_all
        hp = P["hoop"]
        outline_uv = _board_outline_2d(hp)
        outline_uv = (outline_uv - [-hp["board_width"] / 2, 0]) / [hp["board_width"], hp["board_height"]]
        M.textures = save_all(texture_dir, P, outline_uv, _display_frame_uv(hp))
    return M


# -----------------------------------------------------------------------------
def _build_tower(M, P, x_face):
    tw = P["tower"]
    base = P["base"]
    width, depth, h = tw["width"], tw["depth"], tw["height"]
    body = G.extrude(G.rounded_rect(depth, width, tw["corner_radius"]), h)
    M.add("tower", "product", np.eye(4), None)
    M.add("tower_body", "tower", np.eye(4), body, "tower_plastic")

    # IMG_1022 shows a straight shoulder above a thicker lower housing.
    court_z, z_top, reach = base["court"]["z_at_tower"], tw["apron_top_z"], tw["apron_reach"]
    n_arc = 2
    prof_x = np.array([x_face + reach, x_face])
    prof_z = np.array([max(court_z, base["rail_top_at_tower"]), z_top])
    # keep the apron just inside the side nets
    sn = P["side_nets"]
    apron_w = width - 2 * (sn["frame_thickness"] - sn.get("offset_from_tower_side", 0.0)) - 0.001
    for side, rot in (("red", 0.0), ("blue", np.pi)):
        # solid apron: polygon in XZ, extruded across Y
        poly = np.vstack([np.c_[prof_x, prof_z], [x_face - 0.001, z_top], [x_face - 0.001, 0],
                          [x_face + reach, 0]])
        solid = G.extrude(poly, apron_w, z0=-apron_w / 2)  # XY polygon extruded along Z
        # map polygon-plane (x,y)->(x,z), extrusion z->y
        Mx = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1.0]])
        solid = solid.transformed(Mx)
        M.add(f"tower_apron_{side}", "tower", Rz(rot), solid, "tower_plastic")
        # Logo on the shoulder.
        pos, uv, faces = [], [], []
        arc = np.r_[0, np.cumsum(np.hypot(np.diff(prof_x), np.diff(prof_z)))]
        arc /= arc[-1]
        off = 0.0004
        for i in range(n_arc):
            nx, nz = z_top - prof_z[0], reach
            nx, nz = np.array([nx, nz]) / np.hypot(nx, nz)
            for j, y in enumerate((-apron_w / 2 + 0.003, apron_w / 2 - 0.003)):
                pos.append((prof_x[i] + nx * off, y, prof_z[i] + nz * off))
                uv.append(((y + apron_w / 2) / apron_w, arc[i]))
        for i in range(n_arc - 1):
            a, b, c, d = 2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2
            faces += [[a, b, c], [a, c, d]]
        skin = MeshData(np.array(pos), np.array(faces), None, np.array(uv))
        # fix orientation: normal should point toward +x/+z (into the lane)
        f0 = skin.faces[0]
        p0, p1, p2 = skin.positions[f0]
        if np.cross(p1 - p0, p2 - p0)[0] < 0:
            skin = MeshData(skin.positions, skin.faces[:, ::-1], None, skin.uvs)
        M.add(f"tower_apron_logo_{side}", "tower", Rz(rot), skin, "apron", cast_shadow=False)
        # horizontal carriage slot (dark recess decal on the face)
        slot = G.planar_quad(tw["slot_length"], tw["slot_height"])
        slot = slot.transformed(T(x_face + 0.0004, 0, tw["slot_z"]) @ Ry(np.pi / 2) @ Rz(np.pi / 2))
        M.add(f"tower_slot_{side}", "tower", Rz(rot), slot, "slot_dark", cast_shadow=False)

    # Buttons (red side edge of the top surface)
    b = tw["buttons"]
    r = b["diameter"] / 2
    prof = [(1e-6, b["height"]), (r * 0.55, b["height"] * 0.97), (r * 0.9, b["height"] * 0.8), (r, b["height"] * 0.55), (r, 0)]
    dome = G.lathe(prof[::-1], 32)
    for i, y in enumerate(b["y_positions"][: b["count"]]):
        M.add(f"tower_button_{i}", "tower", T(x_face + b["x_from_red_face"], y, tw["height"]), dome, "button_red")
    # button bezel rings
    ring = G.lathe([(r * 1.55, 0.0), (r * 1.45, 0.0008), (r * 1.05, 0.0008)], 32)
    for i, y in enumerate(b["y_positions"][: b["count"]]):
        M.add(f"tower_button_bezel_{i}", "tower", T(x_face + b["x_from_red_face"], y, tw["height"]), ring, "black_plastic")


# -----------------------------------------------------------------------------
def _lane_plan(P, x_face, pod_x, W):
    """Plan outline (lane frame) of one base half: straight taper, then the rounded launcher end."""
    from scipy.interpolate import CubicSpline
    half = np.array(P["base"]["end_outline"], float)
    full = np.vstack([half, (half[:-1] * [1, -1])[::-1]])
    t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(full, axis=0), axis=1))]
    end = CubicSpline(t, full)(np.linspace(0, t[-1], 61)) + [pod_x, 0]
    return np.vstack([[x_face - 0.001, W / 2], end, [x_face - 0.001, -W / 2]])[::-1]


def _taper(P, x_face, pod_x, W):
    """(x where the straight taper ends, slope dy/dx of the +y side)."""
    x1, y1 = P["base"]["end_outline"][0]
    return pod_x + x1, (y1 - W / 2) / (pod_x + x1 - x_face)


def _build_lane(M, P, side, lane, x_face, x_end, W):
    from shapely.geometry import Polygon, box
    b = P["base"]
    c = b["court"]
    rim_h = b["rim_height"]
    wt = b["wall_thickness"]
    hw = W / 2
    lc = P["launcher"]
    pod_x = x_end - lc["center_from_end"]
    plan = _lane_plan(P, x_face, pod_x, W)
    x_taper, slope = _taper(P, x_face, pod_x, W)

    # --- deck slab with holes for the court and the launcher cup -------------
    x_c0 = x_face
    x_c1 = pod_x - c["end_from_launcher"]
    w0, w1 = c["width_at_tower"], c["width_at_end"]
    hole = [(x_c0 - 0.0005, -w0 / 2), (x_c1, -w1 / 2), (x_c1, w1 / 2), (x_c0 - 0.0005, w0 / 2)]
    deck_z0 = rim_h - b["deck_thickness"]
    cup = G.arc_pts(pod_x, 0, lc["pod_inner_radius"], 0, 360, 72)[:-1]
    deck = G.extrude(plan, b["deck_thickness"], holes=[hole, cup], z0=deck_z0)
    M.add(f"base_deck_{side}", lane, np.eye(4), deck, "black_plastic")

    # Tapered rails rise independently of the printed court and swivel deck.
    height = b["rail_top_at_tower"] - rim_h
    for sgn in (-1, 1):
        rise = np.eye(4)
        rise[1, 0], rise[1, 3] = sgn * slope, -sgn * slope * x_face
        y0, y1 = sorted([sgn * hw, sgn * (hw - 0.010)])
        rail = _xz_prism([(x_face, rim_h), (x_taper, rim_h), (x_face, rim_h + height)], y0, y1)
        M.add(f"base_rail_{side}_{sgn}", lane, rise, rail, "black_plastic")

    # --- side walls with foot arch cut-outs, sheared to follow the taper -------
    fa = b["foot_arch"]
    xa, xb = x_face + fa["start_from_tower"], x_face + fa["end_from_tower"]
    xs0, xs1 = x_face - 0.001, x_taper + 0.001
    elev = [(xs0, 0), (xa, 0), (xa + fa["ramp"], fa["height"]), (xb - fa["ramp"], fa["height"]), (xb, 0), (xs1, 0),
            (xs1, deck_z0 + 0.001), (xs0, deck_z0 + 0.001)]
    wall = G.extrude(np.array(elev), wt)
    to_xz = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1.0]])  # (x,y,z)->(x,z,y)
    for sgn in (-1, 1):
        shear = np.eye(4)
        shear[1, 0], shear[1, 3] = sgn * slope, -sgn * slope * x_face
        w = wall.transformed(shear @ T(0, sgn * hw - (wt if sgn > 0 else 0), 0) @ to_xz)
        M.add(f"base_wall_{side}_{'right' if sgn > 0 else 'left'}", lane, np.eye(4), w, "black_plastic")
    # full-height skirt around the launcher end
    poly = Polygon(plan)
    ring = poly.difference(poly.buffer(-wt)).intersection(box(x_taper, -1, 1, 1))
    endwall = G.extrude(np.array(ring.exterior.coords)[:-1], deck_z0 + 0.001)
    M.add(f"base_endwall_{side}", lane, np.eye(4), endwall, "black_plastic")
    # tower-end skirt (the base meets the tower skirt)
    skirt = G.box(0.012, W - 0.004, deck_z0 + 0.001, center=(x_face + 0.006, 0, (deck_z0 + 0.001) / 2))
    M.add(f"base_towerskirt_{side}", lane, np.eye(4), skirt, "black_plastic")

    # --- court insert (tapered, textured) --------------------------------------
    z0, z1 = c["z_at_tower"], c["z_at_end"]
    # the texture is a full rectangle; a fine grid keeps its mapping straight on the trapezoid
    nx, ny = 24, 9
    pos, uv, faces = [], [], []
    for x in np.linspace(x_c0, x_c1, nx):
        f = (x - x_c0) / (x_c1 - x_c0)
        for v in np.linspace(0, 1, ny):
            pos.append((x, (v - 0.5) * (w0 + (w1 - w0) * f), z0 + (z1 - z0) * f))
            # u: player's left -> right = lane +y; v: 1 at the tower. Cropped, not squeezed, by the taper.
            uv.append((0.5 + pos[-1][1] / w0, 1 - f))
    for i in range(nx - 1):
        for j in range(ny - 1):
            a, d = i * ny + j, (i + 1) * ny + j
            faces += [[a, d, d + 1], [a, d + 1, a + 1]]
    court = MeshData(np.array(pos), np.array(faces), np.tile([0, 0, 1.0], (len(pos), 1)), np.array(uv))
    M.add(f"court_{side}", lane, np.eye(4), court, "court", cast_shadow=False)
    # court support slab (so the insert has thickness)
    slab = G.extrude(hole, 0.003, z0=-0.0032)
    incline = np.eye(4)
    incline[2, 0] = (z1 - z0) / (x_c1 - x_c0)
    incline[2, 3] = z0 - incline[2, 0] * x_c0
    M.add(f"court_support_{side}", lane, np.eye(4), slab.transformed(incline), "black_plastic")


# -----------------------------------------------------------------------------
def _side_net_outline(sn, rim_h):
    """Panel outline in panel coords (a: along lane from tower edge, b: height above table)."""
    Lp, top = sn["length"], sn["top_z"]
    e = sn["shape_exponent"]
    t = np.linspace(0, np.pi / 2, 40)
    a = Lp * np.sign(np.cos(t)) * np.abs(np.cos(t)) ** (2 / e)
    bb = rim_h + (top - rim_h) * np.abs(np.sin(t)) ** (2 / e)
    arc = np.stack([a, bb], 1)  # from (Lp, rim) to (0, top)
    return np.vstack([[[0.0, rim_h]], arc])  # closed polygon: (0,rim) -> (Lp,rim) -> arc -> (0,top)


def _build_side_nets(M, P, side, lane, x_face, x_end, W):
    sn = P["side_nets"]
    rim_h = P["base"]["rim_height"]
    outline = _side_net_outline(sn, rim_h)
    fw, ft = sn["frame_width"], sn["frame_thickness"]
    bw, bt = sn["lattice_bar_width"], sn["lattice_bar_thickness"]
    # Frame (closed sweep along outline, inset by half the frame width)
    from shapely.geometry import Polygon, LineString
    poly = Polygon(outline)
    frame_path = np.array(poly.buffer(-fw / 2, join_style=1).exterior.coords)
    frame_path = _resample(frame_path, 0.004)
    path3 = np.c_[frame_path[:, 0], np.zeros(len(frame_path)), frame_path[:, 1]]
    frame = G.sweep(path3[:-1], G.rect_section(fw, ft, r=0.0012, n=2), closed_path=True, up=(0, 1, 0))
    meshes = [frame]
    # Diamond lattice bars at +-45 deg clipped to the inner polygon
    inner = poly.buffer(-fw * 0.9)
    cw_, ch_ = sn["lattice_cell_width"], sn["lattice_cell_height"]
    slope = ch_ / cw_
    span = sn["length"] * slope + sn["top_z"] + ch_
    for direction in (1, -1):
        for k in np.arange(-span, span, ch_):
            # line: b = direction*slope*a + k  (panel coords; diamonds cw_ wide, ch_ tall)
            a0, a1 = -0.05, sn["length"] + 0.05
            line = LineString([(a0, direction * slope * a0 + k), (a1, direction * slope * a1 + k)])
            seg = line.intersection(inner)
            if seg.is_empty:
                continue
            geoms = getattr(seg, "geoms", [seg])
            for g in geoms:
                c = np.array(g.coords)
                if len(c) < 2 or np.linalg.norm(c[-1] - c[0]) < 0.004:
                    continue
                d = (c[-1] - c[0]) / np.linalg.norm(c[-1] - c[0])
                c0, c1 = c[0] - d * fw * 0.4, c[-1] + d * fw * 0.4
                pth = np.array([[c0[0], 0, c0[1]], [c1[0], 0, c1[1]]])
                meshes.append(G.flat(G.sweep(pth, G.rect_section(bw, bt), caps=True, up=(0, 1, 0))))
    # mounting tabs at the base
    for a in (0.012, sn["length"] * 0.55):
        meshes.append(G.box(0.010, ft * 1.6, 0.010, center=(a, 0, rim_h + 0.003)))
    # clips holding the frame's straight edge to the tower face (they sink 1 mm into it)
    for z in sn.get("tower_clip_z", []):
        meshes.append(G.box(0.008, ft * 1.7, 0.006, center=(0.003, 0, z)))
    panel = G.merge(meshes)
    # Vertical panel with its outer face flush with the tower's side wall. The straight
    # edge (a = 0) sits against the tower face over its full height.
    tw = P["tower"]["width"]
    hw = tw / 2 - ft / 2 + sn.get("offset_from_tower_side", 0.0)
    splay = np.radians(sn.get("splay_deg", 0.0))
    slope = _taper(P, x_face, x_end - P["launcher"]["center_from_end"], W)[1]
    for sgn, nm in ((-1, "left"), (1, "right")):
        # the panel's foot follows the tapered edge of the base; optional outward lean, pivoting about the bottom edge (z = rim_h)
        Mx = T(x_face, sgn * hw, rim_h) @ Rz(sgn * np.arctan(slope)) @ Rx(sgn * -splay) @ T(0, 0, -rim_h)
        M.add(f"side_net_{side}_{nm}", lane, Mx, panel, "net_plastic", semantic="side_net")


def _resample(pts, step):
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    n = max(8, int(d[-1] / step))
    s = np.linspace(0, d[-1], n)
    return np.stack([np.interp(s, d, pts[:, i]) for i in range(pts.shape[1])], 1)


# -----------------------------------------------------------------------------
def _board_outline_2d(hp):
    """Front outline (y, z-from-bottom) of the backboard: straight sides, arched top
    edge (sagitta ``board_arch_sagitta``) and rounded top corners."""
    from shapely.geometry import Polygon

    w, h = hp["board_width"], hp["board_height"]
    sag, r = hp["board_arch_sagitta"], hp["board_corner_radius"]
    half = w / 2
    Rarc = (half ** 2 + sag ** 2) / (2 * sag)
    cz = h - Rarc
    ys = np.linspace(-half, half, 41)
    top = np.stack([ys, cz + np.sqrt(Rarc ** 2 - ys ** 2)], 1)
    raw = Polygon(np.vstack([[[-half, 0.0], [half, 0.0]], top[::-1]]))
    # round only the upper corners: erode/dilate with r, then restore the straight bottom edge
    rounded = raw.buffer(-r, join_style=1).buffer(r, join_style=1, quad_segs=8)
    poly = rounded.union(Polygon([(-half, 0), (half, 0), (half, h * 0.5), (-half, h * 0.5)]))
    pts = np.array(poly.exterior.coords)[:-1]
    # orient CCW
    if np.sum((pts[1:, 0] - pts[:-1, 0]) * (pts[1:, 1] + pts[:-1, 1])) > 0:
        pts = pts[::-1]
    return pts


def _display_frame_uv(hp):
    d = hp["display"]
    w, h = hp["board_width"], hp["board_height"]
    m = d["frame_margin"]
    u0 = 0.5 - (d["width"] / 2 + m) / w
    u1 = 0.5 + (d["width"] / 2 + m) / w
    v0 = (d["center_from_bottom"] - d["height"] / 2 - m) / h
    v1 = (d["center_from_bottom"] + d["height"] / 2 + m) / h
    return (u0, v0, u1, v1)


def _build_hoop(M, P, side, lane, x_face, lane_matrix):
    hp = P["hoop"]
    rp = hp["rim"]
    npar = hp["net"]
    group = f"hoop_{side}"
    origin = np.array([x_face + hp["board_gap"], 0.0, 0.0])
    M.add(group, lane, T(*origin), None, semantic="hoop")  # carriage; runtime adds lateral offset

    thick = hp["board_thickness"]
    z_b = hp["board_bottom_z"]
    outline = _board_outline_2d(hp)  # (y, z)
    # board body: extrude outline (in YZ) along +X
    body = G.extrude(outline, thick)  # poly XY -> extrude Z; map (x,y,z)->(y? )
    # polygon coords (y,z) were in XY, extrusion along Z -> want: X_c = extrusion, Y_c = poly x, Z_c = poly y
    Mbody = np.array([[0, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, z_b], [0, 0, 0, 1.0]])
    M.add(f"backboard_{side}", group, np.eye(4), body.transformed(Mbody), "board_body", semantic="backboard")
    # front face decal with graphics
    face = G.planar_polygon(outline, uv_from_bounds=(-hp["board_width"] / 2, 0, hp["board_width"] / 2, hp["board_height"]))
    # face lies in XY with normal +Z ; map to carriage: normal +X, poly x->Y, poly y->Z
    Mface = np.array([[0, 0, 1, thick + 0.0003], [1, 0, 0, 0], [0, 1, 0, z_b], [0, 0, 0, 1.0]])
    M.add(f"backboard_face_{side}", group, np.eye(4), face.transformed(Mface), "board_white", cast_shadow=False, semantic="backboard")
    # LED display window
    d = hp["display"]
    led = G.planar_quad(d["width"], d["height"])
    Mled = np.array([[0, 0, 1, thick + 0.0006], [1, 0, 0, 0], [0, 1, 0, z_b + d["center_from_bottom"]], [0, 0, 0, 1.0]])
    M.add(f"led_display_{side}", group, np.eye(4), led.transformed(Mled), f"led_{side}", cast_shadow=False, semantic="backboard")
    # back face (the white back is visible over the tower from the other side)
    # (body already closed)

    # --- rim -----------------------------------------------------------------
    R_out = rp["outer_diameter"] / 2
    R_in = R_out - rp["radial_width"]
    bh = rp["band_height"]
    rim_x = thick + rp["clearance_to_board"] + R_out
    rim_top = rp["top_z"]
    rr = 0.0009
    prof = [(R_in, -bh + rr), (R_in + rr * 0.3, -bh), (R_out - rr * 0.3, -bh), (R_out, -bh + rr),
            (R_out, -rr), (R_out - rr * 0.3, 0), (R_in + rr * 0.3, 0), (R_in, -rr), (R_in, -bh + rr)]
    rim = G.lathe(prof, 96)
    rim = G.from_trimesh(rim.to_trimesh(), 50)
    color = P["graphics"]["side_colors"][side]
    M.add(f"rim_{side}", group, T(rim_x, 0, rim_top), rim, color, semantic="rim")
    # bracket: horizontal plate from board to rim + vertical plate on board
    bw = hp["bracket_width"]
    plate = G.box(rp["clearance_to_board"] + rp["radial_width"] + 0.004, bw, 0.0028,
                  center=(thick + (rp["clearance_to_board"] + 0.004) / 2, 0, rim_top - 0.0014))
    vplate = G.box(0.0028, bw, 0.020, center=(thick + 0.0014, 0, rim_top - 0.010))
    gusset_pts = np.array([[0, 0], [0.012, 0], [0, -0.016]])
    gusset = G.extrude(gusset_pts, 0.0025, z0=-0.00125)
    gusset = gusset.transformed(T(thick + 0.0028, 0, rim_top - 0.0028) @ np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1.0]]))
    M.add(f"rim_bracket_{side}", group, np.eye(4), G.merge([plate, vplate, gusset]), color, semantic="hoop_other")

    # --- moulded net -----------------------------------------------------------
    Hn = npar["height"]
    Rb = npar["bottom_diameter"] / 2
    ncol, nrow = npar["columns"], npar["rows"]
    bar = npar["bar_width"]
    Rt = R_in + 0.0006

    def cone_pt(theta, s):  # s: 0 top -> 1 bottom
        r = Rt + (Rb - Rt) * s
        return np.array([r * np.cos(theta), r * np.sin(theta), -bh * 0.6 - (Hn - bh * 0.6) * s])

    bars = []
    dth = np.pi / ncol
    band = npar["bottom_band"]
    s_end = 1 - band / Hn
    for k in range(ncol):
        th0 = 2 * np.pi * k / ncol
        for sgn in (1, -1):
            ss = np.linspace(0, s_end, 12)
            pts = np.array([cone_pt(th0 + sgn * dth * nrow * s / s_end, s) for s in ss])
            bars.append(G.sweep(pts, G.circle_section(bar / 2, 6), caps=True))
    # bottom band ring
    zb = -Hn
    band_prof = [(Rb - 0.0007, zb), (Rb + 0.0007, zb), (Rb + 0.0007, zb + band), (Rb - 0.0007, zb + band), (Rb - 0.0007, zb)]
    bars.append(G.flat(G.lathe(band_prof, 64)) if False else G.lathe(band_prof, 64))
    # mid ring for rigidity (seen in photos as the diamond intersections)
    net = G.merge(bars)
    M.add(f"net_{side}", group, T(rim_x, 0, rim_top), net, color, semantic="net")

    # --- black stub under the board ---------------------------------------------
    st = hp["stub"]
    stub = G.cylinder(st["diameter"] / 2, st["length"], 32, center=(thick * 0.45, st["y_offset"], z_b - st["length"] / 2))
    M.add(f"carriage_stub_{side}", group, np.eye(4), stub, "black_plastic", semantic="hoop_other")
    # carriage arm through the slot (hidden mostly behind the board)
    arm = G.box(hp["board_gap"] + 0.006, 0.020, P["tower"]["slot_height"] * 0.8,
                center=(-hp["board_gap"] / 2, 0, P["tower"]["slot_z"]))
    M.add(f"carriage_arm_{side}", group, np.eye(4), arm, "black_plastic", semantic="hoop_other")

    board_outline_c = np.c_[np.full(len(outline), thick), outline[:, 0], outline[:, 1] + z_b]
    M.hoops[side] = HoopInfo(
        side=side, group=group, lane_matrix=lane_matrix, carriage_origin=origin,
        rim_center_c=np.array([rim_x, 0.0, rim_top]), rim_inner_radius=R_in, rim_outer_radius=R_out,
        rim_band_height=bh, board_outline_c=board_outline_c,
        board_box_c=(np.array([0, -hp["board_width"] / 2, z_b]), np.array([thick, hp["board_width"] / 2, z_b + hp["board_height"]])),
        net_height=Hn, net_bottom_radius=Rb,
    )


# -----------------------------------------------------------------------------
def _xz_prism(profile, y0, y1):
    """Extrude a closed x-z profile from y0 to y1."""
    to_xz = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1.0]])
    return G.extrude(np.array(profile, float), y1 - y0).transformed(T(0, y0, 0) @ to_xz)


def _sector(r0, r1, mid_deg, half_deg, z0, z1):
    """Ring sector between radii r0 and r1, z0 to z1."""
    o = G.arc_pts(0, 0, r1, mid_deg - half_deg, mid_deg + half_deg, 24)
    i = G.arc_pts(0, 0, r0, mid_deg - half_deg, mid_deg + half_deg, 24)
    return G.extrude(np.vstack([o, i[::-1]]), z1 - z0, z0=z0)


def _build_launcher(M, P, side, lane, x_end):
    """Launcher as photographed: pod ring, turntable with two snap hooks, hinge at the tower side and a
    lever with the ball cup and finger tab at the player's end. Group frames: launcher_<side> sits on the
    yaw axis at table height, launcher_turntable_<side> yaws, launcher_lever_<side> turns about the hinge pin."""
    lc, hk, hg, ar = (P["launcher"][k] if k else P["launcher"] for k in (None, "hooks", "hinge", "arm"))
    color = P["graphics"]["side_colors"][side]
    g = f"launcher_{side}"
    M.add(g, lane, T(x_end - lc["center_from_end"], 0, 0), None, semantic="launcher")
    ro, ri, zt, zf = lc["pod_outer_radius"], lc["pod_inner_radius"], lc["pod_top_z"], lc["cup_floor_z"]
    z_deck = P["base"]["rim_height"]
    prof = [(ri, zf), (ri, zt - 0.003), (ri + 0.003, zt), (ro - 0.005, zt), (ro - 0.0015, zt - 0.0015), (ro, zt - 0.005), (ro, z_deck - 0.001),
            (ro - 0.002, z_deck - 0.001), (ro - 0.002, zt - 0.005), (ro - 0.0055, zt - 0.002), (ri + 0.0035, zt - 0.002), (ri + 0.0012, zt - 0.004),
            (ri + 0.0012, zf), (ri, zf)]
    pod = G.from_trimesh(G.lathe(prof[::-1], 72).to_trimesh(), 40)
    M.add(f"launcher_pod_{side}", g, np.eye(4), pod, "black_plastic", semantic="launcher")
    # cup floor with the two curved slots the hooks run in
    from shapely.geometry import Polygon
    floor = Polygon(G.arc_pts(0, 0, ri, 0, 360, 73)[:-1])
    for mid in (90, -90):
        o = G.arc_pts(0, 0, ri - 0.0015, mid - hk["slot_half_angle_deg"], mid + hk["slot_half_angle_deg"], 32)
        i = G.arc_pts(0, 0, hk["inner_r"] - 0.0012, mid - hk["slot_half_angle_deg"], mid + hk["slot_half_angle_deg"], 32)
        floor = floor.difference(Polygon(np.vstack([o, i[::-1]])))
    floor = G.extrude(np.array(floor.exterior.coords)[:-1], 0.0018, holes=[np.array(h.coords)[:-1] for h in floor.interiors], z0=zf)
    M.add(f"launcher_pod_floor_{side}", g, np.eye(4), floor, "black_plastic", semantic="launcher")

    # turntable (swivels with yaw)
    tg = f"launcher_turntable_{side}"
    M.add(tg, g, Rz(np.radians(lc.get("yaw_deg", 0.0))), None, semantic="launcher")
    rt, ze = lc["turntable_radius"], z_deck + lc["turntable_edge_z"]
    zc = ze + lc["turntable_crown"]
    tprof = [(1e-6, zc), (rt - 0.010, zc), (rt - 0.0012, ze), (rt, ze - 0.0012), (rt, zf + 0.0025), (1e-6, zf + 0.0025)]
    meshes = [G.from_trimesh(G.lathe(tprof[::-1], 64).to_trimesh(), 40)]
    for mid in (90, -90):
        meshes.append(_sector(hk["inner_r"], rt, mid, hk["half_angle_deg"], zf - 0.0002, zf + 0.004))
        meshes.append(_sector(hk["inner_r"], hk["outer_r"], mid, hk["half_angle_deg"], zf - hk["protrusion"], zf - 0.0001))
    M.add(f"launcher_disc_{side}", tg, np.eye(4), G.merge(meshes), color, semantic="launcher")
    # hinge brackets
    hx, hz, hr, rear, low = hg["x"], hg["z"], hg["radius"], hg["bracket_rear_x"], hg["bracket_bottom_z"]
    edge = lc["turntable_edge_z"]
    bp = [(rear, low), (rear, hz + 0.002), (hx - 0.002, hz + hr), (hx + 0.002, hz + hr), (hx + hr, hz), (-0.017, edge + 0.001),
          (-0.026, edge - 0.002), (-0.026, low)]
    bi, bo = hg["bracket_inner"], hg["bracket_half_width"]
    hinge = G.merge([_xz_prism(bp, *sorted((s * bi, s * bo))).transformed(T(0, 0, z_deck)) for s in (-1, 1)])
    M.add(f"launcher_hinge_{side}", tg, np.eye(4), hinge, color, semantic="launcher")

    # lever; modelled at rest in the turntable frame, then moved to the hinge-pin frame
    lg = f"launcher_lever_{side}"
    H = T(hx, 0, z_deck + hz)
    M.add(lg, tg, H, None, semantic="launcher")
    x0, z0, x1, z1, t, w = ar["start_x"], ar["start_z"], ar["tip_x"], ar["tip_z"], ar["thickness"], ar["half_width"]
    m = (z1 - z0) / (x1 - x0)
    shear = np.eye(4)                      # plan view lifted onto the sloping top face
    shear[2, 0], shear[2, 3] = m, z0 - m * x0
    tip = x1 - w
    outline = np.vstack([[[x0, w], [x0, -w]], G.arc_pts(tip, 0, w, -90, 90, 32)])
    cx, cr, cd = ar["cup_x"], ar["cup_radius"], ar["cup_depth"]
    plate = G.extrude(outline, t, holes=[G.arc_pts(cx, 0, cr, 0, 360, 49)[:-1]], z0=-t).transformed(shear)
    a = np.linspace(0, np.pi / 2, 14)
    bowl = [(max(cr * np.sin(q), 1e-6), -cd * np.cos(q)) for q in a]
    bowl += [(cr + 0.0012, 0.0)] + [(max((cr + 0.0012) * np.sin(q), 1e-6), -(cd + 0.0012) * np.cos(q)) for q in a[::-1][1:]]
    bowl = G.lathe(bowl + bowl[:1], 48).transformed(T(cx, 0, z0 + m * (cx - x0)))
    te, tt, tl, th = ar["tab_end_x"], ar["tab_top_z"], ar["tab_lip_z"], ar["tab_half_width"]
    tab = _xz_prism([(x1 - 0.001, tt - 0.001), (x1 - 0.001, tt - 0.0052), (te - 0.003, tl), (te, tl), (te - 0.001, tt - 0.0007), (te - 0.0018, tt)], -th, th)
    px = ar["post_x"]
    zp = z0 + m * (px - x0)
    boss = G.box(0.009, 0.006, 0.012, center=(px - 0.002, 0, zp - t - 0.003))
    post = G.box(0.006, 0.0024, zp - edge, center=(px, 0, (zp + edge) / 2 - 0.004))
    roll = G.cylinder(hr - 0.0001, 2 * bi - 0.0008, 32).transformed(T(hx, 0, hz) @ Rx(np.pi / 2))
    root = _xz_prism([(hx, hz - 0.001), (x0 + 0.003, z0 - 0.005), (x0 + 0.003, z0 - 0.0005), (hx, hz + hr - 0.0002)], -bi + 0.0004, bi - 0.0004)
    arm = G.merge([plate, bowl, tab, boss, post, roll, root])
    M.add(f"launcher_arm_{side}", lg, T(-hx, 0, -hz), arm, color, semantic="launcher")
    # The arm mesh and cup are deck-relative. H already adds the deck height.
    r = P["balls"]["diameter"] / 2
    seat = np.sqrt(r * r - cr * cr) if cr < r else r - cd
    ball = np.array([cx - hx, 0, z0 + m * (cx - x0) + seat - hz, 1])
    pose = M.part(lane).matrix @ M.part(g).matrix @ M.part(tg).matrix @ H
    M.cup_centers[side] = (pose @ ball)[:3]
    if side in (P["balls"].get("in_cup") or []):
        M.add(f"ball_cup_{side}", lg, T(*ball[:3]), G.uv_sphere(r, 40, 20), "ball", semantic="ball")
    # torsion spring coil beside the hinge (its wire legs are not modelled)
    q = np.linspace(0, 7 * 2 * np.pi, 360)
    helix = np.stack([0.0029 * np.cos(q), np.linspace(-0.006, 0.006, len(q)), 0.0029 * np.sin(q)], 1)
    spring = G.sweep(helix, G.circle_section(0.0006, 6), caps=True)
    M.add(f"launcher_spring_{side}", tg, T(-0.0245, 0, z_deck + 0.0195), spring, "spring_metal", semantic="launcher")


def _build_balls(M, P, x_face, x_end):
    bp = P["balls"]
    r = bp["diameter"] / 2
    ball = G.uv_sphere(r, 40, 20)
    c = P["base"]["court"]
    M.add("balls", "product", np.eye(4), None, semantic="ball")
    rng = np.random.default_rng(11)
    x_court_end = x_end - P["launcher"]["center_from_end"] - c["end_from_launcher"]
    placed = []
    # Keep the spare balls along both rails, clear of the loaded cup in the webcam.
    for side, n, sgn in (("red", bp["placed_on_court"], 1), ("blue", bp["placed_on_court_blue"], -1)):
        x_g = x_court_end - r - 0.006
        for i in range(n):
            y = 0 if i == 0 else (-1)**i * (c["width_at_end"] / 2 - r - 0.003)
            x = x_g - max(0, (i - 1) // 2) * (2 * r + 0.003)
            slope = (c["z_at_tower"] - c["z_at_end"]) / (x_court_end - x_face)
            z = c["z_at_end"] + r + slope * (x_court_end - x)
            placed.append((sgn * x, sgn * y, z))
    for i, (x, y, z) in enumerate(placed[: bp["count"]]):
        M.add(f"ball_{i:02d}", "balls", T(x, y, z) @ Rz(rng.uniform(0, 6.28)) @ Rx(rng.uniform(0, 6.28)), ball, "ball", semantic="ball")
