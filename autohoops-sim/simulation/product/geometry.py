"""Mesh helpers (numpy / trimesh, metres). Functions return MeshData
(positions, normals, uvs, faces).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
import trimesh


@dataclass
class MeshData:
    positions: np.ndarray  # (N,3) float32
    faces: np.ndarray  # (M,3) int32
    normals: np.ndarray | None = None  # (N,3)
    uvs: np.ndarray | None = None  # (N,2)

    def __post_init__(self):
        self.positions = np.asarray(self.positions, np.float32).reshape(-1, 3)
        self.faces = np.asarray(self.faces, np.int32).reshape(-1, 3)
        if self.normals is None:
            self.normals = _vertex_normals(self.positions, self.faces)
        self.normals = np.asarray(self.normals, np.float32).reshape(-1, 3)
        if self.uvs is None:
            self.uvs = np.zeros((len(self.positions), 2), np.float32)
        self.uvs = np.asarray(self.uvs, np.float32).reshape(-1, 2)

    # ------------------------------------------------------------------
    def transformed(self, M: np.ndarray) -> "MeshData":
        M = np.asarray(M, float)
        p = self.positions @ M[:3, :3].T + M[:3, 3]
        nM = np.linalg.inv(M[:3, :3]).T
        n = self.normals @ nM.T
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        faces = self.faces
        if np.linalg.det(M[:3, :3]) < 0:  # mirrored -> flip winding
            faces = faces[:, ::-1]
        return MeshData(p, faces, n, self.uvs.copy())

    def to_trimesh(self) -> trimesh.Trimesh:
        return trimesh.Trimesh(self.positions, self.faces, process=False)

    @property
    def bounds(self):
        return self.positions.min(0), self.positions.max(0)


def merge(meshes: list[MeshData]) -> MeshData:
    meshes = [m for m in meshes if m is not None and len(m.faces)]
    pos, fac, nor, uv = [], [], [], []
    off = 0
    for m in meshes:
        pos.append(m.positions)
        fac.append(m.faces + off)
        nor.append(m.normals)
        uv.append(m.uvs)
        off += len(m.positions)
    return MeshData(np.concatenate(pos), np.concatenate(fac), np.concatenate(nor), np.concatenate(uv))


def _vertex_normals(p, f):
    n = np.zeros_like(p, dtype=np.float64)
    if len(f) == 0:
        return n.astype(np.float32)
    v0, v1, v2 = p[f[:, 0]], p[f[:, 1]], p[f[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    for k in range(3):
        np.add.at(n, f[:, k], fn)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    return n.astype(np.float32)


def from_trimesh(tm: trimesh.Trimesh, crease_deg: float | None = 35.0) -> MeshData:
    """Convert a trimesh, splitting vertices at creases sharper than ``crease_deg``."""
    if crease_deg is not None and len(tm.faces):
        tm = trimesh.graph.smooth_shade(tm, angle=np.radians(crease_deg))
    return MeshData(tm.vertices, tm.faces, tm.vertex_normals)


def flat(m: MeshData) -> MeshData:
    """Unshare all vertices (faceted shading)."""
    p = m.positions[m.faces.reshape(-1)]
    uv = m.uvs[m.faces.reshape(-1)]
    f = np.arange(len(p)).reshape(-1, 3)
    v0, v1, v2 = p[f[:, 0]], p[f[:, 1]], p[f[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12
    return MeshData(p, f, np.repeat(fn, 3, axis=0), uv)


# ----------------------------------------------------------------------------
# Transforms
# ----------------------------------------------------------------------------

def T(x=0.0, y=0.0, z=0.0):
    M = np.eye(4)
    M[:3, 3] = (x, y, z)
    return M


def Rx(a):
    c, s = np.cos(a), np.sin(a)
    M = np.eye(4)
    M[1:3, 1:3] = [[c, -s], [s, c]]
    return M


def Ry(a):
    c, s = np.cos(a), np.sin(a)
    M = np.eye(4)
    M[0, 0], M[0, 2], M[2, 0], M[2, 2] = c, s, -s, c
    return M


def Rz(a):
    c, s = np.cos(a), np.sin(a)
    M = np.eye(4)
    M[:2, :2] = [[c, -s], [s, c]]
    return M


def S(x, y=None, z=None):
    y = x if y is None else y
    z = x if z is None else z
    return np.diag([x, y, z, 1.0])


# ----------------------------------------------------------------------------
# 2D outlines
# ----------------------------------------------------------------------------

def rounded_rect(w, h, r, n=8, cx=0.0, cy=0.0):
    r = min(r, w / 2 - 1e-6, h / 2 - 1e-6)
    pts = []
    for (ox, oy, a0) in [(w / 2 - r, h / 2 - r, 0), (-w / 2 + r, h / 2 - r, 90),
                         (-w / 2 + r, -h / 2 + r, 180), (w / 2 - r, -h / 2 + r, 270)]:
        for t in np.linspace(0, 90, n):
            a = np.radians(a0 + t)
            pts.append((cx + ox + r * np.cos(a), cy + oy + r * np.sin(a)))
    return np.array(pts)


def arc_pts(cx, cy, r, a0, a1, n):
    a = np.radians(np.linspace(a0, a1, n))
    return np.stack([cx + r * np.cos(a), cy + r * np.sin(a)], 1)


def extrude(outline, height, holes=(), crease_deg=35.0, z0=0.0):
    """Extrude a 2D polygon (XY) along +Z from z0 to z0+height."""
    from shapely.geometry import Polygon

    poly = Polygon(outline, holes=[h for h in holes])
    if not poly.is_valid:
        poly = poly.buffer(0)
    tm = trimesh.creation.extrude_polygon(poly, height)
    tm.apply_translation((0, 0, z0))
    return from_trimesh(tm, crease_deg)


def planar_quad(w, h, uv_rect=(0, 0, 1, 1)):
    """Quad in XY plane, centred at origin, normal +Z, with UVs (u right, v up)."""
    p = np.array([[-w / 2, -h / 2, 0], [w / 2, -h / 2, 0], [w / 2, h / 2, 0], [-w / 2, h / 2, 0]])
    u0, v0, u1, v1 = uv_rect
    uv = np.array([[u0, v0], [u1, v0], [u1, v1], [u0, v1]])
    f = np.array([[0, 1, 2], [0, 2, 3]])
    n = np.tile([0, 0, 1.0], (4, 1))
    return MeshData(p, f, n, uv)


def planar_polygon(outline, uv_from_bounds=None):
    """Flat triangulated polygon in the XY plane (normal +Z) with planar UVs.

    uv_from_bounds: (xmin, ymin, xmax, ymax) mapped to (0..1, 0..1).
    """
    from shapely.geometry import Polygon

    v, f = trimesh.creation.triangulate_polygon(Polygon(outline))
    p = np.c_[v, np.zeros(len(v))]
    if uv_from_bounds is None:
        mn, mx = v.min(0), v.max(0)
    else:
        mn, mx = np.array(uv_from_bounds[:2]), np.array(uv_from_bounds[2:])
    uv = (v - mn) / (mx - mn)
    # ensure CCW (normal +Z)
    a = p[f[:, 1]] - p[f[:, 0]]
    b = p[f[:, 2]] - p[f[:, 0]]
    if np.cross(a, b)[:, 2].mean() < 0:
        f = f[:, ::-1]
    return MeshData(p, f, np.tile([0, 0, 1.0], (len(p), 1)), uv)


# ----------------------------------------------------------------------------
# Revolved / swept shapes
# ----------------------------------------------------------------------------

def lathe(profile_rz, segments=64, a0=0.0, a1=2 * np.pi, smooth=True):
    """Revolve a (r, z) profile polyline about the Z axis."""
    prof = np.asarray(profile_rz, float)
    full = abs((a1 - a0) - 2 * np.pi) < 1e-9
    na = segments if full else segments + 1
    ang = a0 + (a1 - a0) * np.arange(na) / segments
    P = len(prof)
    pos = np.zeros((na, P, 3))
    pos[:, :, 0] = np.cos(ang)[:, None] * prof[None, :, 0]
    pos[:, :, 1] = np.sin(ang)[:, None] * prof[None, :, 0]
    pos[:, :, 2] = prof[None, :, 1]
    faces = []
    for i in range(segments):
        i2 = (i + 1) % na
        for j in range(P - 1):
            a, b, c, d = i * P + j, i2 * P + j, i2 * P + j + 1, i * P + j + 1
            faces += [[a, b, c], [a, c, d]]
    uv = np.stack(np.meshgrid(np.linspace(0, 1, P), np.arange(na) / segments), -1)
    m = MeshData(pos.reshape(-1, 3), np.array(faces), None, uv.reshape(-1, 2))
    return m if smooth else flat(m)


def torus(R, r, seg_major=96, seg_minor=24):
    t = np.linspace(0, 2 * np.pi, seg_minor + 1)
    prof = np.stack([R + r * np.cos(t), r * np.sin(t)], 1)
    return lathe(prof, seg_major)


def _frames(path):
    path = np.asarray(path, float)
    tang = np.gradient(path, axis=0)
    tang /= np.linalg.norm(tang, axis=1, keepdims=True) + 1e-12
    # parallel transport frames
    ref = np.array([0, 0, 1.0]) if abs(tang[0, 2]) < 0.9 else np.array([1.0, 0, 0])
    n0 = np.cross(tang[0], ref)
    n0 /= np.linalg.norm(n0)
    N = [n0]
    for i in range(1, len(path)):
        n = N[-1] - np.dot(N[-1], tang[i]) * tang[i]
        n /= np.linalg.norm(n) + 1e-12
        N.append(n)
    N = np.array(N)
    B = np.cross(tang, N)
    return tang, N, B


def sweep(path, section_xy, closed_path=False, caps=True, smooth=True, up=None):
    """Sweep a closed 2D cross-section (in the local N/B plane) along a 3D path.

    If ``up`` is given, frames use N = normalize(up x T) style fixed orientation
    (good for planar lattices where the bar cross-section must stay aligned).
    """
    path = np.asarray(path, float)
    sec = np.asarray(section_xy, float)
    if up is not None:
        tang = np.gradient(path, axis=0)
        tang /= np.linalg.norm(tang, axis=1, keepdims=True) + 1e-12
        up = np.asarray(up, float)
        N = np.cross(up, tang)
        N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
        B = np.cross(tang, N)
    else:
        tang, N, B = _frames(path)
    P, S_ = len(path), len(sec)
    pos = path[:, None, :] + sec[None, :, 0, None] * N[:, None, :] + sec[None, :, 1, None] * B[:, None, :]
    faces = []
    nseg = P if closed_path else P - 1
    for i in range(nseg):
        i2 = (i + 1) % P
        for j in range(S_):
            j2 = (j + 1) % S_
            a, b, c, d = i * S_ + j, i2 * S_ + j, i2 * S_ + j2, i * S_ + j2
            faces += [[a, b, c], [a, c, d]]
    pos = pos.reshape(-1, 3)
    faces = np.array(faces)
    m = MeshData(pos, faces)
    if caps and not closed_path:
        cap_meshes = []
        for idx, sign in ((0, -1), (P - 1, 1)):
            ring = pos[idx * S_:(idx + 1) * S_]
            c = ring.mean(0)
            p2 = np.vstack([ring, c])
            f2 = np.array([[j, (j + 1) % S_, S_] for j in range(S_)])
            if sign < 0:
                f2 = f2[:, ::-1]
            cm = MeshData(p2, f2)
            # orient by tangent
            fn = np.cross(p2[f2[0, 1]] - p2[f2[0, 0]], p2[f2[0, 2]] - p2[f2[0, 0]])
            if np.dot(fn, tang[idx] * sign) < 0:
                cm = MeshData(p2, f2[:, ::-1])
            cap_meshes.append(flat(cm))
        # ensure tube orientation outward
        m = _orient_outward(m, path)
        m = merge([m] + cap_meshes)
    else:
        m = _orient_outward(m, path)
    return m if smooth else flat(m)


def _orient_outward(m: MeshData, path):
    p = m.positions
    f = m.faces
    fn = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
    cen = p[f].mean(1)
    # nearest path point
    d = cen[:, None, :] - np.asarray(path)[None, ::max(1, len(path) // 64), :]
    nearest = np.asarray(path)[::max(1, len(path) // 64)][np.argmin((d ** 2).sum(-1), 1)]
    if (np.einsum("ij,ij->i", fn, cen - nearest) < 0).mean() > 0.5:
        f = f[:, ::-1]
    return MeshData(p, f)


def circle_section(r, n=8):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.stack([r * np.cos(a), r * np.sin(a)], 1)


def rect_section(w, h, r=0.0, n=3):
    if r <= 0:
        return np.array([[w / 2, h / 2], [-w / 2, h / 2], [-w / 2, -h / 2], [w / 2, -h / 2]])
    return rounded_rect(w, h, r, n)[::-1]


def box(sx, sy, sz, center=(0, 0, 0)):
    tm = trimesh.creation.box((sx, sy, sz))
    tm.apply_translation(center)
    return from_trimesh(tm, 30)


def rounded_box(sx, sy, sz, r, center=(0, 0, 0), n=6):
    """Box whose vertical edges are rounded (rounded-rect extrusion along Z)."""
    m = extrude(rounded_rect(sx, sy, r, n), sz, z0=-sz / 2)
    return m.transformed(T(*center))


def cylinder(r, h, seg=48, center=(0, 0, 0)):
    tm = trimesh.creation.cylinder(radius=r, height=h, sections=seg)
    tm.apply_translation(center)
    return from_trimesh(tm, 40)


def sphere(r, sub=3, center=(0, 0, 0)):
    tm = trimesh.creation.icosphere(subdivisions=sub, radius=r)
    tm.apply_translation(center)
    m = MeshData(tm.vertices, tm.faces, tm.vertex_normals)
    # spherical uv (u around z, v from bottom to top)
    v = tm.vertices
    u = 0.5 + np.arctan2(v[:, 1], v[:, 0]) / (2 * np.pi)
    vv = 0.5 + np.arcsin(np.clip(v[:, 2] / r, -1, 1)) / np.pi
    m.uvs = np.stack([u, vv], 1).astype(np.float32)
    return m


def uv_sphere(r, nu=48, nv=24, center=(0, 0, 0)):
    th = np.linspace(-np.pi / 2, np.pi / 2, nv + 1)
    prof = np.stack([r * np.cos(th), r * np.sin(th)], 1)
    prof[0, 0] = prof[-1, 0] = 1e-7
    m = lathe(prof, nu, a1=2 * np.pi - 1e-7)  # open revolve -> duplicated seam for clean UVs
    m.uvs = np.stack([m.uvs[:, 1], m.uvs[:, 0]], 1)  # u around, v pole-to-pole
    m.normals = (m.positions / (np.linalg.norm(m.positions, axis=1, keepdims=True) + 1e-12)).astype(np.float32)
    return m.transformed(T(*center))
