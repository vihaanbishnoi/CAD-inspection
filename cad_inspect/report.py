"""Visual + machine-readable outputs."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np

COLORS = {  # BGR
    "present": (60, 200, 60),
    "absent": (40, 40, 235),
    "too_small": (160, 160, 160),
    "not_visible": (160, 160, 160),
    "out_of_view": (160, 160, 160),
    "unknown": (0, 200, 255),
}


def _contours(mask):
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return cs


def _draw(img, cs, color, fill_alpha=0.35, thick=3):
    over = img.copy()
    cv2.drawContours(over, cs, -1, color, -1)
    img[:] = cv2.addWeighted(over, fill_alpha, img, 1 - fill_alpha, 0)
    cv2.drawContours(img, cs, -1, color, thick, cv2.LINE_AA)


def _label(img, text, org, color, scale):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), max(2, int(5 * scale)), cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, max(1, int(2 * scale)), cv2.LINE_AA)


def render(cad, real, result, out_path, max_side=1600):
    parts, H = result["parts"], result["H"]
    s_c = max_side / max(cad.shape[:2]); s_r = max_side / max(real.shape[:2])
    A = cv2.resize(cad, None, fx=s_c, fy=s_c, interpolation=cv2.INTER_AREA)
    B = cv2.resize(real, None, fx=s_r, fy=s_r, interpolation=cv2.INTER_AREA)
    fs = max(A.shape[:2]) / 1600
    order = sorted([p for p in parts if p.mask is not None], key=lambda p: -p.area)  # big first, small on top
    big = 0.05 * cad.shape[0] * cad.shape[1]
    numbered = []
    for p in order:
        col = COLORS.get(p.status, COLORS["unknown"])
        if p.area > big:
            col_draw, alpha, th = col, 0.0, 2      # structural parts: outline only
        else:
            col_draw, alpha, th = col, 0.35, 3
        if p.status in ("too_small", "not_visible"):
            alpha, th = 0.0, 1
        cs = _contours(p.mask)
        # CAD side
        cs_c = [(c.astype(np.float32) * s_c).astype(np.int32) for c in cs]
        _draw(A, cs_c, col_draw, alpha, th)
        # photo side: CAD contour + local offset, through the homography
        dx, dy = p.evidence.get("dx", 0), p.evidence.get("dy", 0)
        cs_r = []
        for c in cs:
            q = cv2.perspectiveTransform(c.astype(np.float32).reshape(-1, 1, 2) + np.float32([dx, dy]), H)
            cs_r.append((q * s_r).astype(np.int32))
        _draw(B, cs_r, col_draw, alpha, th)
        if p.status in ("present", "absent") and p.area <= big:
            numbered.append((p, cs_c, cs_r))
    # numbered tags so the list can be read against the picture
    placed = {id(A): [], id(B): []}
    lh_tag = int(28 * (0.7 * fs + 0.2))
    for idx, (p, cs_c, cs_r) in enumerate(sorted(numbered, key=lambda t: t[0].value)):
        p.evidence["tag"] = idx + 1
        col = COLORS[p.status]
        for img, cs in ((A, cs_c), (B, cs_r)):
            x, y, w, h = cv2.boundingRect(np.vstack(cs))
            ox, oy = x + w + 4, y + h // 2
            while any(abs(ox - a) < 2.5 * lh_tag and abs(oy - b) < lh_tag for a, b in placed[id(img)]):
                oy += lh_tag                       # stack tags of overlapping parts (bolt on washer)
            placed[id(img)].append((ox, oy))
            _label(img, str(idx + 1), (ox, oy), col, 0.7 * fs + 0.2)
    h = max(A.shape[0], B.shape[0])
    pad = lambda im: cv2.copyMakeBorder(im, 0, h - im.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(30, 30, 30))
    top = np.hstack([pad(A), np.full((h, 12, 3), 255, np.uint8), pad(B)])
    _label(top, "CAD render", (20, int(50 * fs) + 10), (255, 255, 255), 1.1 * fs)
    _label(top, "Real photo (CAD parts projected)", (A.shape[1] + 32, int(50 * fs) + 10), (255, 255, 255), 1.1 * fs)

    # summary panel
    lines = []
    pres = [p for p in parts if p.status == "present"]
    absn = [p for p in parts if p.status == "absent"]
    other = [p for p in parts if p.status not in ("present", "absent")]
    lines.append((f"PRESENT in CAD and photo: {len(pres)}    ABSENT from photo: {len(absn)}    "
                  f"not verifiable in this view: {len(other)}", (255, 255, 255)))
    for p in sorted(absn, key=lambda p: p.value):
        rv = "  [verify manually]" if p.evidence.get("review") else ""
        lines.append((f"  [{p.evidence.get('tag', '-')}] ABSENT  {p.name}   (confidence {p.confidence:.2f}){rv}", COLORS["absent"]))
    for p in sorted(pres, key=lambda p: p.value):
        note = p.evidence.get("note", "")
        rv = "  [verify]" if p.evidence.get("review") else ""
        lines.append((f"  [{p.evidence.get('tag', '-')}] present {p.name}   (confidence {p.confidence:.2f}) {note}{rv}", COLORS["present"]))
    if other:
        txt, cur = [f"{p.name} ({p.status})" for p in other], "  not verifiable in this view: "
        for t in txt:
            if len(cur) + len(t) > 170:
                lines.append((cur, (180, 180, 180))); cur = "      "
            cur += t + ", "
        lines.append((cur.rstrip(", "), (180, 180, 180)))
    lh = int(34 * max(fs, 0.6))
    panel = np.full((lh * (len(lines) + 1), top.shape[1], 3), 30, np.uint8)
    for i, (t, c) in enumerate(lines):
        _label(panel, t[:180], (20, lh * (i + 1)), c, 0.75 * max(fs, 0.6))
    canvas = np.vstack([top, panel])
    cv2.imwrite(str(out_path), canvas)
    return canvas


def write_reports(result, out_dir: Path, stem: str):
    rows = []
    for p in result["parts"]:
        e = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in p.evidence.items()}
        rows.append(dict(value=p.value, name=p.name, status=p.status, confidence=p.confidence,
                         visible_px=p.area, evidence=e))
    rep = dict(registration=result["registration"], homography_cad_to_photo=np.asarray(result["H"]).round(6).tolist(),
               summary=dict(present=[r["name"] for r in rows if r["status"] == "present"],
                            absent=[r["name"] for r in rows if r["status"] == "absent"],
                            not_verifiable=[(r["name"], r["status"]) for r in rows
                                            if r["status"] not in ("present", "absent")]),
               parts=rows)
    (out_dir / f"{stem}_report.json").write_text(json.dumps(rep, indent=2, default=str))
    with open(out_dir / f"{stem}_report.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stencil_value", "part", "status", "confidence", "visible_px", "dx_px", "dy_px", "rotation_deg", "note"])
        for r in rows:
            e = r["evidence"]
            w.writerow([r["value"], r["name"], r["status"], r["confidence"], r["visible_px"],
                        e.get("dx", ""), e.get("dy", ""), e.get("rotation", ""), e.get("note", e.get("reason", ""))])
    return rep


def rerender(report_json, cad, real, labels, names, out_path):
    """Re-draw an inspection image from a saved report (no model needed)."""
    from .core import extract_parts
    rep = json.loads(Path(report_json).read_text())
    by_val = {r["value"]: r for r in rep["parts"]}
    parts = extract_parts(labels, names)
    for p in parts:
        r = by_val.get(p.value)
        if r:
            p.status, p.confidence, p.evidence = r["status"], r["confidence"], dict(r["evidence"])
    return render(cad, real, dict(parts=parts, H=np.array(rep["homography_cad_to_photo"])), out_path)
