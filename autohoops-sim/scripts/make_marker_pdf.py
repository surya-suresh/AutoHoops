"""Printable ArUco marker for the launcher's marker deck, as a plain vector PDF at true size (no scaling anywhere).

    .venv/bin/python scripts/make_marker_pdf.py          # -> ../fabrication/marker/aruco_<dict>_id<id>_<size>mm.pdf

Uses the fabrication parameters when available, otherwise the bundled mechanism export.  The page has two copies
(one spare), each with its white quiet zone and a thin grey cut line at the edge of the deck face, plus a 100 mm
scale bar: print at 100 % / "actual size", then measure the bar and the black square before gluing.
Opens in any PDF viewer; no fonts other than the standard Helvetica."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import cv2

ROOT = Path(__file__).resolve().parents[2]
PT = 72 / 25.4                                    # points per mm
A4 = (210.0, 297.0)


def bits(dictionary, marker_id):
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary)); n = d.markerSize + 2
    img = cv2.aruco.generateImageMarker(d, int(marker_id), n * 10)
    return (img[5::10, 5::10] < 128).astype(np.uint8)


def pdf(path, ops, w=A4[0], h=A4[1]):
    """minimal single-page PDF; ops = content stream text (units mm via the cm matrix)"""
    content = f"{PT:.6f} 0 0 {PT:.6f} 0 0 cm\n" + ops
    objs = ["<< /Type /Catalog /Pages 2 0 R >>",
            "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {w*PT:.2f} {h*PT:.2f}] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
            f"<< /Length {len(content.encode())} >>\nstream\n{content}\nendstream",
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    out = b"%PDF-1.4\n"; offs = []
    for i, o in enumerate(objs, 1):
        offs.append(len(out)); out += f"{i} 0 obj\n{o}\nendobj\n".encode()
    x = len(out)
    out += f"xref\n0 {len(objs)+1}\n0000000000 65535 f \n".encode() + "".join(f"{o:010d} 00000 n \n" for o in offs).encode()
    out += f"trailer\n<< /Size {len(objs)+1} /Root 1 0 R >>\nstartxref\n{x}\n%%EOF\n".encode()
    path.write_bytes(out)


def text(x, y, s, size=3.2):
    s = s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    return f"BT /F1 {size} Tf {x:.3f} {y:.3f} Td ({s}) Tj ET\n"


def marker_ops(x0, y0, B, size, quiet):
    """x0, y0: lower-left of the cut square (size + 2 quiet), in mm from the page's lower-left"""
    n = len(B); c = size / n; full = size + 2 * quiet; o = []
    o.append("0.6 0.6 0.6 RG 0.15 w [1.5 1.5] 0 d\n" + f"{x0:.3f} {y0:.3f} {full:.3f} {full:.3f} re S\n[] 0 d\n")   # cut line = deck face edge
    o.append("0 0 0 rg\n")
    for i in range(n):
        for j in range(n):
            if B[i, j]:                                           # row i counts from the top of the marker
                o.append(f"{x0 + quiet + j*c:.4f} {y0 + quiet + size - (i+1)*c:.4f} {c:.4f} {c:.4f} re f\n")
    # small tick at the top edge: "this side up the slope" (toward the gantry), outside the quiet zone
    o.append(f"0.6 0.6 0.6 rg {x0 + full/2 - 1:.3f} {y0 + full + 1.2:.3f} m {x0 + full/2 + 1:.3f} {y0 + full + 1.2:.3f} l {x0 + full/2:.3f} {y0 + full + 3:.3f} l f\n")
    return "".join(o)


def main():
    source = ROOT / "fabrication" / "parameters.json"
    if source.is_file():
        P = json.loads(source.read_text())["marker"]
        v = {k: d["value"] for k, d in P.items() if not k.startswith("_")}
    else:
        source = ROOT / "autohoops-sim" / "assets" / "mechanism" / "mechanism.json"
        marker = json.loads(source.read_text())["marker"]
        v = dict(marker, size=marker["size_m"] * 1000, quiet=marker["quiet_m"] * 1000)
    B = bits(v["dictionary"], v["id"]); size, quiet = float(v["size"]), float(v["quiet"]); full = size + 2 * quiet
    ops = []
    ops.append("0 0 0 rg\n" + text(20, 275, f"AutoHoops launcher marker - ArUco {v['dictionary']}, id {v['id']}", 5))
    ops.append(text(20, 268, f"Black square {size:g} x {size:g} mm, white margin {quiet:g} mm, cut on the grey line ({full:g} x {full:g} mm = the deck face).", 3.4))
    ops.append(text(20, 263, "Print at 100 % / Actual size (no 'fit to page'), matte paper. Check the 100 mm bar, then glue flat with the arrow up the slope.", 3.4))
    gap = 20; xa = (A4[0] - 2 * full - gap) / 2
    for k in range(2):
        ops.append(marker_ops(xa + k * (full + gap), 170, B, size, quiet))
        ops.append("0 0 0 rg\n" + text(xa + k * (full + gap), 164, "spare" if k else "use this one", 3))
    # 100 mm scale bar with 10 mm ticks
    y = 120; ops.append("0 0 0 RG 0.3 w\n" + f"55 {y} m 155 {y} l S\n" + "".join(f"{55 + 10*i} {y} m {55 + 10*i} {y + (4 if i % 5 == 0 else 2.5)} l S\n" for i in range(11)))
    ops.append(text(55, y - 6, "100 mm - measure this: if it is not 100 mm, the printer scaled the page", 3.2))
    ops.append(text(20, 30, f"Marker frame: x right, y up the slope, z out of the face; corners in the order top-left, top-right, bottom-right, bottom-left.", 3))
    ops.append(text(20, 25, f"Generated from {source.relative_to(ROOT)} (marker group).", 3))
    out = ROOT / "fabrication" / "marker"; out.mkdir(parents=True, exist_ok=True)
    f = out / f"aruco_{v['dictionary']}_id{v['id']}_{size:g}mm.pdf"; pdf(f, "".join(ops))
    cv2.imwrite(str(out / f"aruco_{v['dictionary']}_id{v['id']}_preview.png"), cv2.copyMakeBorder(cv2.resize((1 - B) * 255, (480, 480), interpolation=cv2.INTER_NEAREST).astype(np.uint8), 84, 84, 84, 84, cv2.BORDER_CONSTANT, value=255))
    print("wrote", f)


if __name__ == "__main__":
    main()
