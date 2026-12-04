"""Export the model as GLB files (plus textures and a parts manifest) to
assets/. The simulator doesn't need these; it builds the model from
configs/product.yaml at start-up. They're for viewing in other tools.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import trimesh
from PIL import Image

from simulation.config import load_yaml
from simulation.product.builder import build_product
from simulation.environment import build_environment


def _hex(c):
    c = c.lstrip("#")
    return [int(c[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]


def _material(spec, tex_lookup):
    from trimesh.visual.material import PBRMaterial
    base = _hex(spec.get("color", "#FFFFFF")) + [1.0]
    kw = dict(baseColorFactor=base, metallicFactor=float(spec.get("metalness", 0.0)),
              roughnessFactor=float(spec.get("roughness", 0.5)), doubleSided=True)
    if spec.get("map"):
        kw["baseColorTexture"] = tex_lookup(spec["map"])
    if spec.get("emissive_map"):
        kw["emissiveTexture"] = tex_lookup(spec["emissive_map"])
        kw["emissiveFactor"] = [min(1.0, float(spec.get("emissive_intensity", 1.0)))] * 3
    elif spec.get("emissive"):
        kw["emissiveFactor"] = _hex(spec["emissive"])
    return PBRMaterial(**kw)


def export_parts(parts, materials, tex_lookup, path, y_up=False, root_name="root"):
    scene = trimesh.Scene(base_frame=root_name)
    mats = {}
    manifest = []
    root_M = np.eye(4)
    if y_up:  # glTF convention: +Y up. Our Z-up world -> rotate -90 deg about X.
        root_M = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1.0]])
    names = {p.name for p in parts}
    for p in parts:
        parent = p.parent if p.parent in names else root_name
        M = p.matrix if parent != root_name else root_M @ p.matrix
        if p.mesh is None:
            scene.graph.update(frame_from=parent, frame_to=p.name, matrix=M)
            manifest.append({"name": p.name, "parent": parent, "type": "group", "semantic": p.semantic})
            continue
        if p.material not in mats:
            mats[p.material] = _material(materials[p.material], tex_lookup)
        m = p.mesh
        uv = m.uvs.copy().astype(np.float64)
        # internal UVs are v-up (OpenGL); trimesh's glTF exporter flips v itself -> pass as-is
        vis = trimesh.visual.TextureVisuals(uv=uv, material=mats[p.material])
        tm = trimesh.Trimesh(vertices=m.positions, faces=m.faces, vertex_normals=m.normals, visual=vis, process=False)
        scene.add_geometry(tm, node_name=p.name, geom_name=p.name, parent_node_name=parent, transform=M)
        lo, hi = m.positions.min(0), m.positions.max(0)
        manifest.append({"name": p.name, "parent": parent, "type": "mesh", "material": p.material, "semantic": p.semantic,
                         "vertices": int(len(m.positions)), "triangles": int(len(m.faces)),
                         "local_bbox_m": [lo.round(5).tolist(), hi.round(5).tolist()]})
    path.parent.mkdir(parents=True, exist_ok=True)
    scene.export(str(path))
    return manifest


def main():
    out = ROOT / "assets" / "models"
    P = load_yaml("configs/product.yaml")
    model = build_product(P, texture_dir=ROOT / "assets" / "textures")
    tex_cache = {}

    def tl(name):
        if name not in tex_cache:
            tex_cache[name] = Image.open(model.textures[name]).convert("RGBA")
        return tex_cache[name]
    man = export_parts(model.parts, P["materials"], tl, out / "movin_hoops.glb", root_name="movin_hoops")
    export_parts(model.parts, P["materials"], tl, out / "movin_hoops_yup.glb", y_up=True, root_name="movin_hoops")

    env = build_environment(load_yaml("configs/environment.yaml"))

    def etl(name):
        return env.textures[name].convert("RGBA")
    env_mats = {k: {kk: vv for kk, vv in v.items() if kk != "unlit_color"} for k, v in env.materials.items()}
    export_parts(env.parts, env_mats, etl, out / "environment_default.glb", root_name="environment")

    tri = sum(m.get("triangles", 0) for m in man)
    info = {"units": "metres", "up_axis": "+Z (movin_hoops.glb) / +Y (movin_hoops_yup.glb)",
            "origin": "table surface at the centre of the tower footprint", "x_axis": "toward the red launcher",
            "source": "configs/product.yaml + simulation/product/*.py (parametric)", "total_triangles": tri,
            "hoop_moving_nodes": {s: h.group for s, h in model.hoops.items()},
            "hoop_motion_axis": "translate each hoop_<side> node along its parent lane's +Y", "parts": man}
    with open(out / "manifest.json", "w") as f:
        json.dump(info, f, indent=1)
    # verify by reloading
    sc = trimesh.load(str(out / "movin_hoops.glb"))
    ext = sc.bounds[1] - sc.bounds[0]
    print(f"movin_hoops.glb: {len(sc.geometry)} meshes, {tri} triangles, extents {np.round(ext, 4).tolist()} m")
    print("wrote", ", ".join(p.name for p in sorted(out.glob('*'))))


if __name__ == "__main__":
    main()
