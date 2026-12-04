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
    lane_matrix: np.ndarray         # lane frame -> product frame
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
    textures: dict[str, Path] = field(default_factory=dict)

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

    M.add("product", None, np.eye(4))
    _build_tower(M, P, x_face)
    for side, rot in (("red", 0.0), ("blue", np.pi)):
        lane = f"lane_{side}"
        M.add(lane, "product", Rz(rot), semantic="product")
        _build_lane(M, P, side, lane, x_face, x_end, W)
        _build_side_nets(M, P, side, lane, x_face, W)
        _build_hoop(M, P, side, lane, x_face, Rz(rot))
        _build_launcher(M, P, side, lane, x_end)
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

    # Sloped / concave apron on both faces carrying the logo panel.
    court_z = base["court"]["z_at_tower"]
    z_top = tw["apron_top_z"]
    reach = tw["apron_reach"]
    n_arc = 24
    # Concave flare (quarter ellipse centred at (face+reach, top)):
    #   x = face + reach*(1-sin(theta)), z = court + (top-court)*(1-cos(theta)), theta 0..pi/2
    th_ = np.linspace(0, np.pi / 2, n_arc)
    prof_x = x_face + reach * (1 - np.sin(th_))
    prof_z = court_z + (z_top - court_z) * (1 - np.cos(th_))
    # th_=0 -> (face+reach, court)   th_=pi/2 -> (face, top): circle centred at (face+reach, top) -> concave
    # keep the apron just inside the side nets
    sn = P["side_nets"]
    apron_w = width - 2 * (sn["frame_thickness"] - sn.get("offset_from_tower_side", 0.0)) - 0.001
    for side, rot in (("red", 0.0), ("blue", np.pi)):
        # solid apron: polygon in XZ, extruded across Y
        poly = np.vstack([np.c_[prof_x, prof_z], [x_face - 0.001, z_top], [x_face - 0.001, court_z - 0.004],
                          [x_face + reach, court_z - 0.004]])
        solid = G.extrude(poly, apron_w, z0=-apron_w / 2)  # XY polygon extruded along Z
        # map polygon-plane (x,y)->(x,z), extrusion z->y
        Mx = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1.0]])
        solid = solid.transformed(Mx)
        M.add(f"tower_apron_{side}", "tower", Rz(rot), solid, "tower_plastic")
        # textured skin on the curved surface (u across width, v along arc from bottom to top)
        nu = 2
        pos, uv, faces = [], [], []
        arc = np.r_[0, np.cumsum(np.hypot(np.diff(prof_x), np.diff(prof_z)))]
        arc /= arc[-1]
        off = 0.0004
        for i in range(n_arc):
            # outward normal of profile (perpendicular, pointing away from circle centre)
            cx, cz = x_face + reach, z_top
            nx, nz = prof_x[i] - cx, prof_z[i] - cz
            nn = np.hypot(nx, nz)
            nx, nz = -nx / nn, -nz / nn  # concave surface faces away from centre? centre is outside -> invert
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
def _lane_plan(x_face, x_end, W, R):
    """Plan outline (lane frame) of one base half: straight sides, rounded end."""
    hw = W / 2
    pts = [(x_face - 0.001, -hw), (x_end - R, -hw)]
    pts += list(G.arc_pts(x_end - R, -hw + R, R, -90, 0, 14))
    pts += list(G.arc_pts(x_end - R, hw - R, R, 0, 90, 14))
    pts += [(x_end - R, hw), (x_face - 0.001, hw)]
    return np.array(pts)


def _build_lane(M, P, side, lane, x_face, x_end, W):
    b = P["base"]
    c = b["court"]
    rim_h = b["rim_height"]
    R = b["end_corner_radius"]
    wt = b["wall_thickness"]
    hw = W / 2
    plan = _lane_plan(x_face, x_end, W, R)

    # --- deck slab with a recess for the court + ball gully ------------------
    lc = P["launcher"]
    pod_x = x_end - lc["center_from_end"]
    cw = c["width"]
    x_c0 = x_face + c["start_from_tower"]
    x_c1 = x_face + c["length"]
    gully_x1 = pod_x - lc["pod_outer_radius"] * 0.55
    hole = [(x_c0 - 0.002, -cw / 2), (gully_x1, -cw / 2), (gully_x1, cw / 2), (x_c0 - 0.002, cw / 2)]
    deck_z0 = rim_h - b["deck_thickness"]
    deck = G.extrude(plan, b["deck_thickness"], holes=[hole], z0=deck_z0)
    M.add(f"base_deck_{side}", lane, np.eye(4), deck, "black_plastic")

    # --- side walls with foot arch cut-outs -----------------------------------
    fa = b["foot_arch"]
    xa, xb = x_face + fa["start_from_tower"], x_face + fa["end_from_tower"]
    xs0, xs1 = x_face - 0.001, x_end - R
    elev = [(xs0, 0), (xa, 0), (xa + fa["ramp"], fa["height"]), (xb - fa["ramp"], fa["height"]), (xb, 0), (xs1, 0),
            (xs1, deck_z0 + 0.001), (xs0, deck_z0 + 0.001)]
    wall = G.extrude(np.array(elev), wt)
    to_xz = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1.0]])  # (x,y,z)->(x,z,y)
    for sgn in (-1, 1):
        w = wall.transformed(T(0, sgn * hw - (wt if sgn > 0 else 0), 0) @ to_xz)
        M.add(f"base_wall_{side}_{'right' if sgn > 0 else 'left'}", lane, np.eye(4), w, "black_plastic")
    # rounded end wall (no cut-out)
    arc_out = np.vstack([G.arc_pts(x_end - R, -hw + R, R, -90, 0, 14), G.arc_pts(x_end - R, hw - R, R, 0, 90, 14)])
    arc_in = np.vstack([G.arc_pts(x_end - R, -hw + R, R - wt, -90, 0, 14), G.arc_pts(x_end - R, hw - R, R - wt, 0, 90, 14)])
    ring = np.vstack([arc_out, arc_in[::-1]])
    endwall = G.extrude(ring, deck_z0 + 0.001)
    M.add(f"base_endwall_{side}", lane, np.eye(4), endwall, "black_plastic")
    # tower-end skirt (the base meets the tower skirt)
    skirt = G.box(0.012, W - 0.002, deck_z0 + 0.001, center=(x_face + 0.006, 0, (deck_z0 + 0.001) / 2))
    M.add(f"base_towerskirt_{side}", lane, np.eye(4), skirt, "black_plastic")

    # --- court insert (sloped, textured) --------------------------------------
    z0, z1 = c["z_at_tower"], c["z_at_end"]
    nx = 8
    xs = np.linspace(x_c0, x_c1, nx)
    pos, uv, faces = [], [], []
    for i, x in enumerate(xs):
        z = z0 + (z1 - z0) * (x - x_c0) / (x_c1 - x_c0)
        for j, y in enumerate((-cw / 2, cw / 2)):
            pos.append((x, y, z))
            # image x: player's left->right => lane +y is player's right: u = (y + cw/2)/cw
            # image y top = tower: v = 1 at tower
            uv.append(((y + cw / 2) / cw, 1 - (x - x_c0) / (x_c1 - x_c0)))
    for i in range(nx - 1):
        a, bq, cq, d = 2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2
        faces += [[a, bq, cq], [a, cq, d]]
    court = MeshData(np.array(pos), np.array(faces), np.tile([0, 0, 1.0], (2 * nx, 1)), np.array(uv))
    if np.cross(court.positions[1] - court.positions[0], court.positions[3] - court.positions[0])[2] < 0:
        court = MeshData(court.positions, court.faces[:, ::-1], court.normals, court.uvs)
    M.add(f"court_{side}", lane, np.eye(4), court, "court", cast_shadow=False)
    # court support slab (so the insert has thickness)
    slab = G.box(x_c1 - x_c0, cw, 0.004, center=((x_c0 + x_c1) / 2, 0, min(z0, z1) - 0.0022))
    M.add(f"court_support_{side}", lane, np.eye(4), slab, "black_plastic")
    # gully floor (black) between court end and launcher pod
    gz = b["gully_floor_z"]
    gully = G.box(gully_x1 - x_c1 + 0.004, cw, 0.003, center=((x_c1 + gully_x1) / 2, 0, gz - 0.0015))
    M.add(f"gully_{side}", lane, np.eye(4), gully, "black_plastic")
    # ramp joining court end and gully
    ramp = G.box(0.012, cw, 0.002, center=(x_c1 + 0.004, 0, (z1 + gz) / 2 - 0.001))
    M.add(f"gully_ramp_{side}", lane, Ry(0.0) @ np.eye(4), ramp, "black_plastic")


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


def _build_side_nets(M, P, side, lane, x_face, W):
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
    for sgn, nm in ((-1, "left"), (1, "right")):
        # optional outward lean, pivoting about the bottom edge (z = rim_h)
        Mx = T(x_face, sgn * hw, rim_h) @ Rx(sgn * -splay) @ T(0, 0, -rim_h)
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
def _build_launcher(M, P, side, lane, x_end):
    lc = P["launcher"]
    b = P["base"]
    color = P["graphics"]["side_colors"][side]
    pod_x = x_end - lc["center_from_end"]
    g = f"launcher_{side}"
    M.add(g, lane, T(pod_x, 0, 0), None, semantic="launcher")
    ro, ri = lc["pod_outer_radius"], lc["pod_inner_radius"]
    zt = lc["pod_top_z"]
    z_deck = b["rim_height"]
    prof = [(ri, z_deck - 0.004), (ri, zt - 0.002), (ri + 0.002, zt), (ro - 0.003, zt), (ro, zt - 0.003), (ro + 0.002, z_deck), (ro + 0.0021, z_deck - 0.002)]
    pod = G.from_trimesh(G.lathe(prof[::-1], 72).to_trimesh(), 40)
    M.add(f"launcher_pod_{side}", g, np.eye(4), pod, "black_plastic", semantic="launcher")
    # pod floor
    floor = G.cylinder(ri, 0.002, 48, center=(0, 0, z_deck - 0.003))
    M.add(f"launcher_pod_floor_{side}", g, np.eye(4), floor, "black_plastic", semantic="launcher")
    # turntable (swivels with yaw)
    yaw = np.radians(lc.get("yaw_deg", 0.0))
    tg = f"launcher_turntable_{side}"
    M.add(tg, g, Rz(yaw), None, semantic="launcher")
    rt = lc["turntable_radius"]
    ztt = lc["turntable_top_z"]
    tprof = [(1e-6, ztt), (rt - 0.002, ztt), (rt, ztt - 0.002), (rt, z_deck - 0.002), (1e-6, z_deck - 0.002)]
    tt = G.from_trimesh(G.lathe(tprof[::-1], 64).to_trimesh(), 40)
    M.add(f"launcher_disc_{side}", tg, np.eye(4), tt, color, semantic="launcher")
    # hinge block on the tower side of the disc; lever extends toward the player (+x)
    hx = -rt * 0.55
    post_h = lc.get("arm_post_height", 0.016)
    hinge = G.merge([G.box(0.010, lc["arm_width"] * 0.9, post_h, center=(hx, 0, ztt + post_h / 2)),
                     G.cylinder(0.003, post_h, 16, center=(hx + 0.030, 0, ztt + post_h / 2))])
    M.add(f"launcher_hinge_{side}", tg, np.eye(4), hinge, color, semantic="launcher")
    La, wa = lc["arm_length"], lc["arm_width"]
    pitch = np.radians(lc["arm_pitch_deg"])
    # plate outline in arm frame: x from 0 (hinge) to La (thumb-tab end), rounded cup end
    cup_x = La - lc["cup_radius"] - 0.010
    plate_outline = np.array([[-0.004, -wa * 0.30], [0.012, -wa / 2]] +
                             list(G.arc_pts(cup_x, 0, wa / 2, -90, 90, 18)) +
                             [[0.012, wa / 2], [-0.004, wa * 0.30]])
    plate = G.extrude(plate_outline, 0.0040)
    # thumb tab beyond the cup
    tab = G.extrude(G.rounded_rect(0.022, wa * 0.55, 0.004), 0.0035).transformed(T(La + 0.002, 0, 0.0005))
    rails = [G.box(cup_x - 0.016, 0.0025, 0.006, center=((cup_x - 0.016) / 2 + 0.004, sg * (wa / 2 - 0.00125), 0.003)) for sg in (-1, 1)]
    cup = G.lathe([(1e-6, -0.0012), (lc["cup_radius"] * 0.6, -0.0009), (lc["cup_radius"], 0.0040), (lc["cup_radius"] + 0.0015, 0.0048)][::-1], 40)
    cup = cup.transformed(T(cup_x, 0, 0.0035))
    arm = G.merge([plate, tab, cup] + rails)
    # pitch: end toward the player raised (rotation about -y lifts +x)
    M.add(f"launcher_arm_{side}", tg, T(hx, 0, ztt + post_h) @ Ry(-pitch), arm, color, semantic="launcher")
    # spring (helix) between disc and lever, near the hinge
    t = np.linspace(0, 7 * 2 * np.pi, 360)
    rs = 0.0040
    helix = np.stack([rs * np.cos(t), rs * np.sin(t), np.linspace(0, 0.011, len(t))], 1)
    spring = G.sweep(helix, G.circle_section(0.00065, 6), caps=True)
    M.add(f"launcher_spring_{side}", tg, T(hx + 0.012, 0, ztt) @ G.S(1, 1, post_h / 0.011), spring, "spring_metal", semantic="launcher")


def _build_balls(M, P, x_face, x_end):
    bp = P["balls"]
    r = bp["diameter"] / 2
    ball = G.uv_sphere(r, 40, 20)
    c = P["base"]["court"]
    lc = P["launcher"]
    M.add("balls", "product", np.eye(4), None, semantic="ball")
    rng = np.random.default_rng(11)
    gully_z = P["base"]["gully_floor_z"]
    placed = []
    # red lane: in the gully / lower court, blue lane fewer
    for side, n, sgn in (("red", bp["placed_on_court"], 1), ("blue", bp["placed_on_court_blue"], -1)):
        x_g = x_face + c["length"] + 0.012
        for i in range(n):
            y = -c["width"] / 2 + r + 0.002 + i * (2 * r + 0.0015)
            if y > c["width"] / 2 - r:
                y = rng.uniform(-0.05, 0.05)
            x = x_g + rng.uniform(-0.004, 0.006)
            z = gully_z + r
            placed.append((sgn * x, sgn * y, z))
    for i, (x, y, z) in enumerate(placed[: bp["count"]]):
        M.add(f"ball_{i:02d}", "balls", T(x, y, z) @ Rz(rng.uniform(0, 6.28)) @ Rx(rng.uniform(0, 6.28)), ball, "ball", semantic="ball")
