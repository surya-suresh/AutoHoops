"""Interference check of the servo mechanism against the SIMULATOR's launcher and base.

    .venv/bin/python scripts/check_mechanism.py [--render DIR]

Walks the real scene graph (same transforms the viewer draws) through yaw, firing and return poses and
measures exact overlap volumes between rigid bodies. Geometry only: no forces, flex or print tolerance.
The same check on the CAD solids is fabrication/cad/validate.py.
"""
from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import trimesh
import manifold3d as m3

from simulation.sim import Simulation

# bodies that touch or are fastened on purpose; the sim models these joints as simple overlaps
TOUCH = [("rail_", "launcher_disc"), ("portal", "base_"), ("skirt_stop", "base_"), ("screw_H", "base_"), ("launcher_hinge", "launcher_arm"), ("launcher_disc", "launcher_hinge"),
         ("launcher_disc", "launcher_arm"), ("launcher_disc", "launcher_pod"), ("launcher_disc", "launcher_spring"),
         ]


def solids(mesh):
    """MeshData -> (one manifold per closed component, number of components that aren't closed)."""
    best = None
    for digits in (5, 6, 7):    # weld tolerance: 10, 1, 0.1 um
        tm = trimesh.Trimesh(mesh.positions.astype(float), mesh.faces, process=False)
        tm.merge_vertices(merge_tex=True, merge_norm=True, digits_vertex=digits)
        q = np.sort(tm.faces, axis=1)
        tm.update_faces((q[:, 0] != q[:, 1]) & (q[:, 1] != q[:, 2]))
        out, open_ = [], 0
        for c in tm.split(only_watertight=False, repair=False):
            # a coarse weld can collapse a component. Only the signed volume
            # is needed here, so avoid a centroid division on zero volume.
            if c.is_watertight and np.sum(c.triangles[:, 0, 0] * c.triangles_cross[:, 0]) < 0:
                c.invert()
            m = m3.Manifold(m3.Mesh(vert_properties=np.asarray(c.vertices * 1000, np.float32), tri_verts=np.asarray(c.faces, np.uint32)))
            if c.is_watertight and m.status() == m3.Error.NoError and m.volume() > 0:
                out.append(m)
            else:
                open_ += 1
        if best is None or open_ < best[1]:
            best = out, open_
        if not open_:
            break
    return best


class Checker:
    def __init__(self, side="red"):
        self.side = side
        self.sim = Simulation(overrides={"product": {"mechanism": {"enabled": True, "sides": [side]}}})
        parts = {p.name: p for p in self.sim.product.parts if p.mesh is not None and p.name.endswith("_" + side)
                 or p.mesh is not None and p.name.startswith((f"base_wall_{side}_", f"base_rail_{side}_"))}
        self.game, self.mech, self.skipped = {}, {}, []
        for n, p in parts.items():
            if not n.startswith(("launcher_", "base_", "mech_")):
                continue
            s, bad = solids(p.mesh)
            if bad:
                self.skipped.append((n, bad, len(s)))
            (self.mech if n.startswith("mech_") else self.game)[n] = s
        self.pairs = [(a, b) for a, b in itertools.product(self.mech, self.game)
                      if not any(x in a and b.startswith(y) for x, y in TOUCH)]

    def overlaps(self, yaw, cam, returning=False, adjust=None, nose=None):
        """[(mechanism body, game body, mm^3)] at this pose."""
        sim = self.sim
        m = sim.launchers[self.side]
        if adjust is not None or nose is not None:
            m.set_adjust({**m.nominal, **(adjust or {})}, nose)
        m.pose(yaw=yaw, cam=cam, returning=returning)
        sim.apply()
        world, bounds = {}, {}
        for n in {*self.mech, *self.game}:
            M = np.array(sim.renderer.nodes[n].world.matrix)[:3].astype(float)
            M[:, 3] *= 1000
            world[n] = [m.transform(M) for m in (self.mech.get(n) or self.game.get(n))]
            bounds[n] = [p.bounding_box() for p in world[n]]
        out = []
        for a, b in self.pairs:
            if not sim.renderer.nodes[a].visible:     # nose variants that are not fitted
                continue
            # skip exact solid intersections only when the bounding boxes
            # are disjoint. Check every potentially touching component pair.
            v = sum((p ^ q).volume() for p, x in zip(world[a], bounds[a])
                    for q, y in zip(world[b], bounds[b])
                    if x[3] >= y[0] and y[3] >= x[0] and x[4] >= y[1] and y[4] >= x[1]
                    and x[5] >= y[2] and y[5] >= x[2])
            if v > 0.25:      # same limit as fabrication/cad/validate.py: below it is mesh and 1-degree table noise
                out.append((a, b, round(v, 2)))
        return out

    def cases(self, adjust=None, nose=None):
        m = self.sim.launchers[self.side]
        m.set_adjust({**m.nominal, **(adjust or {})}, nose or m.mech["cam"]["default_nose"])
        for yaw in (0.0, m.yaw_limit, -m.yaw_limit):
            for cam in np.linspace(m.park, m.end, 15):
                yield yaw, float(cam), False
            for cam in np.linspace(m.end, m.park, 15):
                yield yaw, float(cam), True

    def settings(self):
        """nominal, each nose, and each adjuster at both ends of its range on its own"""
        m = self.sim.launchers[self.side]
        cfg = self.sim.product_cfg["mechanism"]
        yield "configured", cfg["adjust"], cfg["nose"]
        yield "nominal", {}, None
        for n in m.mech["cam"]["noses"]:
            yield f"nose {n}", {}, n
        for k, (lo, hi) in m.ranges.items():
            for v in (lo, hi):
                yield f"{k} {v:+g}", {k: v}, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--render", default=None, help="also save pictures of the mechanism to this folder")
    a = ap.parse_args()
    ck = Checker()
    m = ck.sim.launchers[ck.side]
    print(f"{len(ck.mech)} mechanism bodies x {len(ck.game)} game bodies; not closed, so only partly checked: {ck.skipped or 'none'}")
    fails = 0
    for label, adj, nose in ck.settings():
        n, bad = 0, {}
        for yaw, cam, ret in ck.cases(adj, nose):
            n += 1
            for x, y, v in ck.overlaps(yaw, cam, ret):
                if v > bad.get((x, y), (0,))[0]:
                    bad[(x, y)] = (v, yaw, round(cam, 1), "return" if ret else "press")
        usable = m.usable
        verdict = "PASS" if not bad and usable else ("NOT USABLE on this lever" if not usable else "FAIL")
        fails += verdict == "FAIL"
        print(f"{verdict:24s} {label:18s} {n} poses  press {m.peak_m * 1000:4.1f} mm  release {m.release:+.0f} deg")
        for k, v in bad.items():
            print("    OVERLAP", *k, f"{v[0]} mm^3 at yaw {v[1]:g} cam {v[2]} ({v[3]})")
    m.set_adjust(dict(m.nominal), m.mech["cam"]["default_nose"])
    print("PASS" if not fails else "FAIL")
    if a.render:
        render(ck.sim, Path(a.render))
    return 1 if fails else 0


def render(sim, out):
    import cv2
    import pygfx as gfx
    from rendercanvas.offscreen import RenderCanvas
    out.mkdir(parents=True, exist_ok=True)
    canvas = RenderCanvas(size=(1500, 950), pixel_ratio=1)
    r = gfx.WgpuRenderer(canvas)
    cam = gfx.PerspectiveCamera(32, 1500 / 950, depth_range=(0.01, 30))
    cam.world.reference_up = (0, 0, 1)
    m = sim.launchers["red"]
    shots = {"sim_rest": (0, m.park, False, (0.62, -0.36, 0.30), (0.335, 0, 0.065), False),
             "sim_full_press": (0, m.release - 0.5, False, (0.33, -0.48, 0.15), (0.33, 0, 0.07), False),
             "sim_return_fold": (0, -25, True, (0.36, -0.36, 0.13), (0.36, 0, 0.085), False),
             "sim_yaw_right": (-30, m.park, False, (0.80, 0.0, 0.42), (0.32, 0, 0.06), False),
             "sim_yaw_left": (30, m.park, False, (0.80, 0.0, 0.42), (0.32, 0, 0.06), False),
             "sim_from_below": (20, m.park, False, (0.52, -0.26, -0.22), (0.31, 0, 0.03), True)}
    for name, (yaw, c, ret, pos, tgt, below) in shots.items():
        m.pose(yaw=yaw, cam=c, returning=ret)
        sim.apply()
        sim.renderer.env_root.visible = not below
        light = gfx.PointLight("#ffffff", 0.6)
        light.local.position = pos
        sim.renderer.scene.add(light)
        cam.local.position = pos
        cam.show_pos(tgt, up=(0, 0, 1))
        canvas.request_draw(lambda: r.render(sim.renderer.scene, cam))
        img = np.asarray(canvas.draw())
        sim.renderer.scene.remove(light)
        cv2.imwrite(str(out / f"{name}.png"), cv2.cvtColor(img, cv2.COLOR_RGBA2BGR))
        print("saved", out / f"{name}.png")
    sim.renderer.env_root.visible = True


if __name__ == "__main__":
    sys.exit(main())
