"""Adds the printed servo launcher to the model of the game.

The meshes and tables in assets/mechanism were exported from the CAD of the parts.
Parts that move together share a node, so moving that node moves them all:

    launcher_<side>                       fixed to the table
      mech_static_<side>
        mech_static_<adjuster>_<side>     frame and yaw servo
      launcher_turntable_<side>           turns to aim
        mech_yaw_<side>
          mech_yaw_<adjuster>_<side>      rails, gantry and firing servo
            mech_cam_<side>               cam on the firing servo
              mech_nose_<side>            all the noses; only the chosen one is visible
                mech_nose_X22T_elbow_<side>   lower half of the two-joint nose
          mech_marker_<side>              ArUco marker on top of the gantry

<adjuster> names the group of parts that moves with one of the adjustments
(see simulation/mechanism.py).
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
    """Read the part list, the meshes and the cam tables."""
    f = path / "mechanism.json"
    if not f.exists():
        raise FileNotFoundError(f"{f} is missing")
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
    """Name of a material with this colour, adding it if needed. Very light colours are taken to be metal."""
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
            continue  # added below
        parent = {"cam": cam}.get(g) or (adjuster_node(g, p["adjuster"], side) if g in roots else None)
        if parent:
            M.add(f"mech_{p['name']}_{side}", parent, np.eye(4), part_mesh(mech, p["name"]), _material(M, p["color"]), semantic="mechanism")
    add_marker(M, mech, side)
    red = next(p["color"] for p in mech["parts"] if p["group"] == "nose")
    for n in mech["cam"]["noses"]:
        M.add(f"mech_nose_{n}_{side}", nose, np.eye(4), part_mesh(mech, f"nose_{n}"), _material(M, red), semantic="mechanism")
        e = mech["cam"].get("elbow", {}).get(n)
        if e:  # the two-joint nose has a second part
            M.add(f"mech_nose_{n}_elbow_{side}", f"mech_nose_{n}_{side}", T(*e["axis_from_pivot"]), part_mesh(mech, e["mesh"]),
                  _material(M, [min(1.0, c * 0.8 + 0.2) for c in red]), semantic="mechanism")


def marker_bits(dictionary: str, marker_id: int) -> np.ndarray:
    """Cells of an ArUco marker including its border. 1 is black, and the first row is the top."""
    import cv2
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary))
    n = d.markerSize + 2
    img = cv2.aruco.generateImageMarker(d, int(marker_id), n * 10)
    return (img[5::10, 5::10] < 128).astype(np.uint8)


def marker_frame(mk) -> np.ndarray:
    """Pose of the marker on the launcher: x to its right, y to its top, z out of the paper."""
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

    # the columns are the marker's right, its top and out of the paper
    # the court slopes, so tilt the marker with it
    p = M.params
    c = p["base"]["court"]
    x0 = p["tower"]["depth"] / 2
    x1 = p["overall"]["length"] / 2 - p["launcher"]["center_from_end"] - c["end_from_launcher"]
    slope = (c["z_at_tower"] - c["z_at_end"]) / (x1 - x0)
    z = c["z_at_end"] + slope * (x1 - court["x"])
    frame = T(court["x"], court["y"], z + .0001) @ G.Ry(np.arctan(slope)) @ Rz(np.pi / 2)
    frame = frame @ Rz(-np.radians(court.get("rotation_cw_deg", 0)))
    _paper(M, {**mk, **court}, "court_marker_red", "court_red", frame, "aruco_court")

    # this one is just in front of the LED display and slides with the hoop
    face = T(p["hoop"]["board_thickness"] + .0008, board["y"], board["z"])
    face[:3, :3] = [[0, 0, 1], [1, 0, 0], [0, 1, 0]]
    face = face @ Rz(-np.radians(board.get("rotation_cw_deg", 0)))
    _paper(M, {**mk, **board}, "board_marker_red", "hoop_red", face, "aruco_board")


def _paper(M, mk, name, parent, frame, semantic):
    M.markers[name] = {key: mk[key] for key in ("dictionary", "id", "size_m", "quiet_m")}
    M.params["materials"].setdefault("aruco_white", {"color": "#F2F2EE", "roughness": 0.95, "metalness": 0.0})
    M.params["materials"].setdefault("aruco_black", {"color": "#141414", "roughness": 0.95, "metalness": 0.0})
    M.add(name, parent, frame, None, semantic="mechanism")
    # The black cells sit on a white square, with a white margin around it.
    s, q = mk["size_m"], mk["quiet_m"]
    quiet = G.merge([G.planar_quad(s + 2 * q, q).transformed(T(0, sy * (s + q) / 2, 4e-5)) for sy in (-1, 1)]
                    + [G.planar_quad(q, s).transformed(T(sx * (s + q) / 2, 0, 4e-5)) for sx in (-1, 1)])
    M.add(f"{name}_quiet", name, np.eye(4), quiet, "aruco_white", semantic="aruco_quiet")
    M.add(f"{name}_white", name, np.eye(4), G.planar_quad(s, s).transformed(T(0, 0, 4e-5)), "aruco_white", semantic=semantic)
    bits = marker_bits(mk["dictionary"], mk["id"])
    n = len(bits)
    c = s / n
    cells = [G.planar_quad(c, c).transformed(T(-s / 2 + (j + 0.5) * c, s / 2 - (i + 0.5) * c, 1.2e-4))
             for i in range(n) for j in range(n) if bits[i, j]]
    M.add(f"{name}_black", name, np.eye(4), G.merge(cells), "aruco_black", semantic=semantic)


def add_risers(M, mech, P):
    """Blocks under the tower, and under any end without servos, so the whole game sits at one height."""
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
