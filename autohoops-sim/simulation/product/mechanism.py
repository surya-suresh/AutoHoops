"""Adds the printed servo mechanism (../fabrication) to the product model.

Meshes and kinematic tables come from assets/mechanism, written by
fabrication/cad/export_sim.py. Node tree for a fitted side:

    launcher_<side>                      table-fixed, on the yaw axis
      mech_static_<side>
        mech_static_<adjuster>_<side>    portals, beams, stops, yaw servo ... (moved by the yaw-servo adjusters)
      launcher_turntable_<side>          yaws
        mech_yaw_<side>
          mech_yaw_<adjuster>_<side>     rails, gantry, cradle + firing servo ... (moved by fx / fy / fz)
            mech_cam_<side>              under mech_yaw_cradle: horn, cam carrier, spring keeper, pivot screw
              mech_nose_<side>           the swappable nose, one node per variant (only the chosen one shows)
          mech_marker_<side>             the paper ArUco marker on the marker deck (under mech_yaw_gantry)
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import trimesh

from . import geometry as G
from .geometry import MeshData, T, Rz

ASSETS = Path(__file__).resolve().parents[2] / "assets" / "mechanism"


def load_mechanism(path: Path = ASSETS) -> dict:
    f = path / "mechanism.json"
    if not f.exists():
        raise FileNotFoundError(f"{f} is missing; run fabrication/cad/export_sim.py")
    info = json.loads(f.read_text())
    with np.load(path / "meshes.npz") as z:
        info["meshes"] = {k[:-2]: (z[k], z[k[:-2] + "_f"]) for k in z.files if k.endswith("_v")}
    with np.load(path / "cam_tables.npz") as z:
        info["tables"] = {k: z[k] for k in z.files}
    return info


def part_mesh(mech, name) -> MeshData:
    v, f = mech["meshes"][name]
    return G.from_trimesh(trimesh.Trimesh(v, f, process=False), 35.0)


def _material(M, color) -> str:
    h = "#" + "".join(f"{int(round(255 * c)):02X}" for c in color)
    key = "mech_" + h[1:]
    metal = min(color) > 0.7
    M.params["materials"].setdefault(key, {"color": h, "roughness": 0.35 if metal else 0.55, "metalness": 0.8 if metal else 0.0})
    return key


def adjuster_node(group, adj, side):
    return f"mech_{group}_{adj}_{side}"


def add_mechanism(M, mech, side):
    roots = {"static": (f"mech_static_{side}", f"launcher_{side}"), "yaw": (f"mech_yaw_{side}", f"launcher_turntable_{side}")}
    for name, parent in roots.values():
        M.add(name, parent, np.eye(4), None, semantic="mechanism")
    made = set()
    for p in mech["parts"]:
        g, adj = p["group"], p["adjuster"]
        if g in ("static", "yaw") and (g, adj) not in made:
            M.add(adjuster_node(g, adj, side), roots[g][0], np.eye(4), None, semantic="mechanism")
            made.add((g, adj))
    cam, nose = f"mech_cam_{side}", f"mech_nose_{side}"
    M.add(cam, adjuster_node("yaw", "cradle", side), T(*mech["shaft"]), None, semantic="mechanism")
    M.add(nose, cam, T(*mech["pivot"]), None, semantic="mechanism")
    for p in mech["parts"]:
        g = p["group"]
        if g == "nose":
            continue        # the variants are added below
        parent = {"cam": cam}.get(g) or (adjuster_node(g, p["adjuster"], side) if g in roots else None)
        if parent:
            M.add(f"mech_{p['name']}_{side}", parent, np.eye(4), part_mesh(mech, p["name"]), _material(M, p["color"]), semantic="mechanism")
    add_marker(M, mech, side)
    red = next(p["color"] for p in mech["parts"] if p["group"] == "nose")
    for n in mech["cam"]["noses"]:
        M.add(f"mech_nose_{n}_{side}", nose, np.eye(4), part_mesh(mech, f"nose_{n}"), _material(M, red), semantic="mechanism")


def marker_bits(dictionary: str, marker_id: int) -> np.ndarray:
    """(n+2) x (n+2) cells, 1 = black, including the black border (rows top to bottom as printed)"""
    import cv2
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary))
    n = d.markerSize + 2
    img = cv2.aruco.generateImageMarker(d, int(marker_id), n * 10)
    return (img[5::10, 5::10] < 128).astype(np.uint8)


def marker_frame(mk) -> np.ndarray:
    """4x4: marker centre, x = image right (v), y = image up (u), z = face normal; yaw-group frame, metres"""
    F = np.eye(4)
    F[:3, 0], F[:3, 1], F[:3, 2], F[:3, 3] = mk["v_right"], mk["u_up"], mk["normal"], mk["center"]
    return F


def add_marker(M, mech, side):
    mk = mech.get("marker")
    if not mk:
        return
    _paper(M, mk, f"mech_marker_{side}", adjuster_node("yaw", mk["adjuster"], side),
           marker_frame(mk), "aruco_marker")
    refs = M.params["mechanism"].get("reference_markers")
    if not refs or side != "red":
        return
    court, board = refs["court"], refs["backboard"]
    if len({mk["id"], court["id"], board["id"]}) != 3:
        raise ValueError("Court, backboard and launcher need distinct ArUco IDs")

    # Same axes as the printed squares: right, up the page, out of the paper.
    # Fit the paper to the inclined court rather than placing it on a level plane.
    p = M.params
    c = p["base"]["court"]
    x0 = p["tower"]["depth"] / 2
    x1 = p["overall"]["length"] / 2 - p["launcher"]["center_from_end"] - c["end_from_launcher"]
    slope = (c["z_at_tower"] - c["z_at_end"]) / (x1 - x0)
    z = c["z_at_end"] + slope * (x1 - court["x"])
    frame = T(court["x"], court["y"], z + .0001) @ G.Ry(np.arctan(slope)) @ Rz(np.pi / 2)
    frame = frame @ Rz(-np.radians(court.get("rotation_cw_deg", 0)))
    _paper(M, {**mk, **court}, "court_marker_red", "court_red", frame, "aruco_court")

    # The backboard overlay sits just in front of the LED and travels with the rim.
    face = T(p["hoop"]["board_thickness"] + .0008, board["y"], board["z"])
    face[:3, :3] = [[0, 0, 1], [1, 0, 0], [0, 1, 0]]
    face = face @ Rz(-np.radians(board.get("rotation_cw_deg", 0)))
    _paper(M, {**mk, **board}, "board_marker_red", "hoop_red", face, "aruco_board")


def _paper(M, mk, name, parent, frame, semantic):
    M.markers[name] = {key: mk[key] for key in ("dictionary", "id", "size_m", "quiet_m")}
    M.params["materials"].setdefault("aruco_white", {"color": "#F2F2EE", "roughness": 0.95, "metalness": 0.0})
    M.params["materials"].setdefault("aruco_black", {"color": "#141414", "roughness": 0.95, "metalness": 0.0})
    M.add(name, parent, frame, None, semantic="mechanism")
    s, q = mk["size_m"], mk["quiet_m"]
    quiet = G.merge([G.planar_quad(s + 2 * q, q).transformed(T(0, sy * (s + q) / 2, 4e-5)) for sy in (-1, 1)]
                    + [G.planar_quad(q, s).transformed(T(sx * (s + q) / 2, 0, 4e-5)) for sx in (-1, 1)])
    M.add(f"{name}_quiet", name, np.eye(4), quiet, "aruco_white", semantic="aruco_quiet")
    M.add(f"{name}_white", name, np.eye(4), G.planar_quad(s, s).transformed(T(0, 0, 4e-5)), "aruco_white", semantic=semantic)
    bits = marker_bits(mk["dictionary"], mk["id"]); n = len(bits); c = s / n
    cells = [G.planar_quad(c, c).transformed(T(-s / 2 + (j + .5) * c, s / 2 - (i + .5) * c, 1.2e-4))
             for i in range(n) for j in range(n) if bits[i, j]]
    M.add(f"{name}_black", name, np.eye(4), G.merge(cells), "aruco_black", semantic=semantic)


def add_risers(M, mech, P):
    """Blocks that lift the rest of the game by the same amount: under the tower and any unfitted end."""
    p = next(q for q in mech["parts"] if q["name"] == "riser_block")
    mesh, mat = part_mesh(mech, "riser_block"), _material(M, p["color"])
    (x1, y1), lc = P["base"]["end_outline"][0], P["launcher"]
    pod = P["overall"]["length"] / 2 - lc["center_from_end"]
    wt = P["base"]["wall_thickness"] / 2
    x_face = P["tower"]["depth"] / 2
    slope = (y1 - P["overall"]["width"] / 2) / (pod + x1 - x_face)
    spots = [(0.0, P["overall"]["width"] / 2 - wt, 0.0)]
    for side, rot in (("red", 0.0), ("blue", np.pi)):
        if side not in P["mechanism"]["sides"]:
            spots.append((pod - 0.030, 0.0722, rot))
    for i, (x, y, rot) in enumerate(spots):
        for s in (-1, 1):
            a = 0.0 if i == 0 else s * np.arctan(slope)
            M.add(f"mech_riser_{i}_{'r' if s > 0 else 'l'}", "product", Rz(rot) @ T(x, s * y, -mech["raise_m"]) @ Rz(a), mesh, mat, semantic="mechanism")
