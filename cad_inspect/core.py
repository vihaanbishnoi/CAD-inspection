"""CAD-vs-real part presence inspection.

Pipeline (no training, nothing specific to one image):
  1. load      : CAD render, real photo, stencil mask, part-name JSON (format-tolerant)
  2. parts     : clean each stencil label (drop anti-aliasing strays), measure visible area
  3. register  : global CAD->photo homography (identity / SIFT+RANSAC candidates, refined by
                 masked ECC on gradient images, best candidate chosen by edge agreement)
  4. localise  : per-part shape-based search (gradient template, translation + scale) -> offset
  5. evidence  : per part, from frozen DINOv2 dense features
                   a) CAD margin   : do photo patches at the part look more like the CAD part
                                     than like the CAD surroundings?  (domain gap cancels)
                   b) sibling score: parts that look alike in the CAD must look alike in the photo
  6. decide    : present / absent / not-verifiable, with a confidence
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path

import cv2
import numpy as np


# ----------------------------------------------------------------------------- loading
def read_image(path: str | Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(path)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:  # composite alpha onto black (renders use transparent bg)
        a = img[..., 3:4].astype(np.float32) / 255.0
        img = (img[..., :3].astype(np.float32) * a).astype(np.uint8)
    if img.dtype != np.uint8:
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return img


def read_label_mask(path: str | Path, valid_values: set[int] | None = None) -> np.ndarray:
    """Return a single-channel integer label image.

    Stencil values may be stored in any one channel (BGR files written as R, grey, ...).
    Pick the channel whose values best overlap the JSON's stencil values.
    """
    m = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if m is None:
        raise FileNotFoundError(path)
    if m.ndim == 2:
        return m.astype(np.int32)
    chans = [m[..., c] for c in range(min(m.shape[2], 3))]
    if valid_values:
        def overlap(ch):
            u = set(np.unique(ch).tolist()) - {0}
            return len(u & valid_values) - 0.1 * len(u - valid_values)
        best = max(chans, key=overlap)
    else:
        best = max(chans, key=lambda ch: len(np.unique(ch)))
    return best.astype(np.int32)


def read_part_map(path: str | Path) -> dict[int, str]:
    """Accept the many shapes such a JSON can take:
    {"<any key>": [{"Name":..,"StencilValue":..}, ...]}, a bare list, {"name": value}, {"value": "name"}.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))

    def from_list(lst):
        out = {}
        for d in lst:
            if not isinstance(d, dict):
                continue
            keys = {k.lower(): k for k in d}
            nk = next((keys[k] for k in ("name", "partname", "part", "label") if k in keys), None)
            vk = next((keys[k] for k in ("stencilvalue", "value", "pixelvalue", "pixel", "id") if k in keys), None)
            if nk is not None and vk is not None:
                out[int(d[vk])] = str(d[nk])
        return out

    if isinstance(data, list):
        return from_list(data)
    if isinstance(data, dict):
        lists = [v for v in data.values() if isinstance(v, list)]
        if lists:
            out = {}
            for lst in lists:
                out.update(from_list(lst))
            return out
        out = {}
        for k, v in data.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                out[int(v)] = str(k)
            elif isinstance(v, str) and str(k).lstrip("-").isdigit():
                out[int(k)] = v
        return out
    raise ValueError(f"Unrecognised part map format in {path}")


# ----------------------------------------------------------------------------- parts
@dataclass
class Part:
    value: int
    name: str
    area: int = 0                 # clean visible pixels in the CAD view
    bbox: tuple = (0, 0, 0, 0)    # x, y, w, h in CAD coords
    centroid: tuple = (0.0, 0.0)
    mask: np.ndarray | None = field(default=None, repr=False)
    status: str = "unknown"       # present | absent | not_visible | too_small | unknown
    confidence: float = 0.0
    evidence: dict = field(default_factory=dict)


def extract_parts(labels: np.ndarray, names: dict[int, str]) -> list[Part]:
    H, W = labels.shape
    k = max(3, int(round(min(H, W) / 1000)) * 2 + 1)  # opening kernel scales with resolution
    ker = np.ones((k, k), np.uint8)
    parts = []
    for v, name in sorted(names.items()):
        p = Part(v, name)
        raw = (labels == v).astype(np.uint8)
        if raw.any():
            clean = cv2.morphologyEx(raw, cv2.MORPH_OPEN, ker)
            n, lab, st, _ = cv2.connectedComponentsWithStats(clean)
            if n > 1:
                big = st[1:, cv2.CC_STAT_AREA].max()
                keep = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= 0.15 * big]
                clean = np.isin(lab, keep).astype(np.uint8)
                p.area = int(clean.sum())
                p.bbox = tuple(int(t) for t in cv2.boundingRect(clean))
                ys, xs = np.nonzero(clean)
                p.centroid = (float(xs.mean()), float(ys.mean()))
                p.mask = clean
        parts.append(p)
    return parts


# ----------------------------------------------------------------------------- DINOv2 features
class Dino:
    """Frozen DINOv2 (via HF transformers) dense patch features; CPU friendly."""
    MEAN = np.array([0.485, 0.456, 0.406]); STD = np.array([0.229, 0.224, 0.225])

    def __init__(self, name: str = "facebook/dinov2-base", device: str | None = None):
        import torch
        from transformers import AutoModel
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = AutoModel.from_pretrained(name).eval().to(self.device)

    def dense_batch(self, crops: list[np.ndarray], size: int, bs: int = 8) -> list[np.ndarray]:
        """Same as dense() for many square crops at once (much faster on CPU)."""
        S = max(14, size // 14 * 14)
        out = []
        for i in range(0, len(crops), bs):
            xs = [((cv2.resize(c, (S, S), interpolation=cv2.INTER_AREA)[..., ::-1] / 255.0) - self.MEAN) / self.STD
                  for c in crops[i:i + bs]]
            t = self.torch.tensor(np.stack(xs).transpose(0, 3, 1, 2), dtype=self.torch.float32, device=self.device)
            with self.torch.no_grad():
                o = self.model(pixel_values=t).last_hidden_state[:, 1:]
            f = o.float().cpu().numpy().reshape(len(xs), S // 14, S // 14, -1)
            out.extend(list(f / (np.linalg.norm(f, axis=-1, keepdims=True) + 1e-8)))
        return out

    def dense(self, bgr: np.ndarray, size_wh: tuple[int, int]) -> np.ndarray:
        """L2-normalised features on a (h/14, w/14) grid for the image resized to size_wh."""
        W, H = size_wh
        W, H = max(14, W // 14 * 14), max(14, H // 14 * 14)
        x = cv2.resize(bgr, (W, H), interpolation=cv2.INTER_AREA)[..., ::-1] / 255.0
        x = (x - self.MEAN) / self.STD
        t = self.torch.tensor(x.transpose(2, 0, 1)[None], dtype=self.torch.float32, device=self.device)
        with self.torch.no_grad():
            o = self.model(pixel_values=t).last_hidden_state[0, 1:]
        f = o.float().cpu().numpy().reshape(H // 14, W // 14, -1)
        return f / (np.linalg.norm(f, axis=-1, keepdims=True) + 1e-8)


def dino_pairs(dino: Dino, a: np.ndarray, b: np.ndarray, mask_a: np.ndarray | None, long_side: int = 840):
    """Mutual nearest neighbours between DINOv2 patch grids of images a and b.
    Returns matched patch centres in a's and b's own pixel coordinates."""
    def grid(img):
        h, w = img.shape[:2]; s = long_side / max(h, w)
        return (max(14, int(w * s) // 14 * 14), max(14, int(h * s) // 14 * 14))
    fa, fb = dino.dense(a, grid(a)), dino.dense(b, grid(b))
    ha, wa = fa.shape[:2]; hb, wb = fb.shape[:2]
    if mask_a is not None:
        m = cv2.resize(mask_a.astype(np.float32), (wa, ha), interpolation=cv2.INTER_AREA) > 0.3
        ia = np.flatnonzero(m.ravel())
    else:
        ia = np.arange(ha * wa)
    if len(ia) < 8:
        return None, None
    S = fa.reshape(-1, fa.shape[2])[ia] @ fb.reshape(-1, fb.shape[2]).T
    nab = S.argmax(1); nba = S.argmax(0)
    mutual = nba[nab] == np.arange(len(ia))
    ca, cb = ia[mutual], nab[mutual]
    p1 = np.stack([(ca % wa + 0.5) / wa * a.shape[1], (ca // wa + 0.5) / ha * a.shape[0]], 1).astype(np.float32)
    p2 = np.stack([(cb % wb + 0.5) / wb * b.shape[1], (cb // wb + 0.5) / hb * b.shape[0]], 1).astype(np.float32)
    return p1, p2


# ----------------------------------------------------------------------------- registration
def _grad_mag(gray: np.ndarray, sigma: float) -> np.ndarray:
    g = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), sigma)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1)
    m = np.sqrt(gx * gx + gy * gy)
    return m / (np.percentile(m, 99) + 1e-6)


def _local_norm(gray: np.ndarray, sigma: float) -> np.ndarray:
    g = gray.astype(np.float32)
    mu = cv2.GaussianBlur(g, (0, 0), sigma)
    sd = np.sqrt(cv2.GaussianBlur((g - mu) ** 2, (0, 0), sigma)) + 4.0
    return (g - mu) / sd


def _gm(bgr):
    return _grad_mag(_local_norm(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), 20), 1.5)


def _edge_agreement(cad_g, real_g, H, obj_mask) -> float:
    """Normalised correlation of gradient magnitudes inside the CAD object silhouette,
    computed in the CAD frame (photo pulled back through H)."""
    h, w = cad_g.shape
    rw = cv2.warpPerspective(real_g, H, (w, h), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR)
    valid = cv2.warpPerspective(np.ones_like(real_g), H, (w, h), flags=cv2.WARP_INVERSE_MAP) > 0.5
    m = (obj_mask > 0) & valid
    if m.sum() < 0.5 * (obj_mask > 0).sum():
        return -1.0
    a = cad_g[m] - cad_g[m].mean()
    b = rw[m] - rw[m].mean()
    return float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def _sane_h(H, src_shape, dst_shape) -> bool:
    if H is None or not np.all(np.isfinite(H)):
        return False
    h, w = src_shape[:2]
    pts = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
    q = cv2.perspectiveTransform(pts, H).reshape(-1, 2).astype(np.float32)
    if not np.all(np.isfinite(q)):
        return False
    ratio = cv2.contourArea(q) / float(dst_shape[0] * dst_shape[1])
    return 0.02 < ratio < 50 and cv2.isContourConvex(q.reshape(-1, 1, 2))


def _ecc(template_g, input_g, tmask):
    """Coarse-to-fine ECC (homography) from identity. Returns W with input(W x) ~ template(x)."""
    W = np.eye(3, dtype=np.float32)
    try:
        for lvl in (4, 2, 1):
            a = cv2.resize(template_g, None, fx=1 / lvl, fy=1 / lvl, interpolation=cv2.INTER_AREA)
            b = cv2.resize(input_g, None, fx=1 / lvl, fy=1 / lvl, interpolation=cv2.INTER_AREA)
            m = cv2.resize(tmask, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_NEAREST)
            S = np.diag([1 / lvl, 1 / lvl, 1]).astype(np.float32)
            Wl = S @ W @ np.linalg.inv(S)
            crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-5)
            _, Wl = cv2.findTransformECC(a, b, Wl.astype(np.float32), cv2.MOTION_HOMOGRAPHY, crit, m, 5)
            W = np.linalg.inv(S) @ Wl @ S
        return W.astype(np.float64)
    except cv2.error:
        return None


def register(cad: np.ndarray, real: np.ndarray, obj_mask: np.ndarray, work: int = 1200,
             dino: "Dino | None" = None) -> tuple[np.ndarray, dict]:
    """Homography H mapping CAD pixel coords -> photo pixel coords (full resolution).

    coarse candidates : identity framing, DINOv2 mutual-NN + RANSAC similarity
    fine (each)       : pull photo into CAD frame, re-match DINOv2 on the object crop -> homography
                        correction, then masked ECC on gradient images from (near) identity
    selection         : edge agreement inside the CAD silhouette
    """
    s_c = work / max(cad.shape[:2]); s_r = work / max(real.shape[:2])
    cs = cv2.resize(cad, None, fx=s_c, fy=s_c, interpolation=cv2.INTER_AREA)
    rs = cv2.resize(real, None, fx=s_r, fy=s_r, interpolation=cv2.INTER_AREA)
    om = cv2.resize(obj_mask, (cs.shape[1], cs.shape[0]), interpolation=cv2.INTER_NEAREST)
    om_d = cv2.dilate(om, np.ones((15, 15), np.uint8))
    cg, rg = _gm(cs), _gm(rs)
    hc, wc = cs.shape[:2]

    cands = {"identity": np.diag([rs.shape[1] / wc, rs.shape[0] / hc, 1.0])}
    if dino is not None:
        p1, p2 = dino_pairs(dino, cs, rs, om)
        if p1 is not None and len(p1) >= 8:
            Ha, inl = cv2.estimateAffinePartial2D(p1, p2, method=cv2.RANSAC,
                                                  ransacReprojThreshold=2.0 * max(hc, wc) / 60, maxIters=5000)
            if Ha is not None and inl.sum() >= 6:
                cands["dino"] = np.vstack([Ha, [0, 0, 1]])

    ys, xs = np.nonzero(om)
    bx0, bx1, by0, by1 = xs.min(), xs.max(), ys.min(), ys.max()
    mx, my = int(0.1 * (bx1 - bx0)), int(0.1 * (by1 - by0))
    bx0, by0 = max(bx0 - mx, 0), max(by0 - my, 0); bx1, by1 = min(bx1 + mx, wc), min(by1 + my, hc)

    info, best = {}, (None, None, -2.0)

    def consider(tag, H):
        nonlocal best
        if not _sane_h(H, cs.shape, rs.shape):
            return
        sc = _edge_agreement(cg, rg, H, om)
        info[tag] = round(sc, 4)
        if sc > best[2]:
            best = (tag, H, sc)

    for name, H in cands.items():
        consider(name, H)
        # (1) DINO re-match in CAD frame on the object crop -> homography correction
        if dino is not None and _sane_h(H, cs.shape, rs.shape):
            rw = cv2.warpPerspective(rs, H, (wc, hc), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR)
            a, b = cs[by0:by1, bx0:bx1], rw[by0:by1, bx0:bx1]
            p1, p2 = dino_pairs(dino, a, b, om[by0:by1, bx0:bx1], long_side=700)
            if p1 is not None and len(p1) >= 12:
                keep = np.linalg.norm(p1 - p2, axis=1) < 0.15 * max(a.shape[:2])
                if keep.sum() >= 12:
                    T = np.array([[1, 0, bx0], [0, 1, by0], [0, 0, 1]], np.float64)
                    Hc, inl = cv2.findHomography(p1[keep], p2[keep], cv2.RANSAC, 1.5 * max(a.shape[:2]) / 50)
                    if Hc is not None and inl.sum() >= 10:
                        H = H @ T @ Hc @ np.linalg.inv(T)
                        consider(name + "+dino2", H)
        # (2) ECC in the CAD frame from identity
        if _sane_h(H, cs.shape, rs.shape):
            rwg = cv2.warpPerspective(rg, H, (wc, hc), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR)
            W = _ecc(cg, rwg, om_d)
            if W is not None:
                consider(name + ("+dino2" if name + "+dino2" in info else "") + "+ecc", H @ W)

    tag, Hb, sc = best
    if Hb is None:
        tag, Hb, sc = "identity(fallback)", cands["identity"], -1.0
    # object-presence test: the chosen pose must be a clear peak of edge agreement compared with the
    # same pose displaced by a third of the object size (8 directions). Random texture gives no peak.
    d = max(bx1 - bx0, by1 - by0) / 3.0
    shifted = []
    for a in np.linspace(0, 2 * np.pi, 8, endpoint=False):
        T = np.array([[1, 0, d * np.cos(a)], [0, 1, d * np.sin(a)], [0, 0, 1]])
        Hs = Hb @ T
        shifted.append(_edge_agreement(cg, rg, Hs, om) if _sane_h(Hs, cs.shape, rs.shape) else -1.0)
    shifted = np.array([s for s in shifted if s > -1])
    if len(shifted) >= 3:
        info["peak_z"] = round(float((sc - shifted.mean()) / max(shifted.std(ddof=1), 0.02)), 2)
    H_full = np.diag([1 / s_r, 1 / s_r, 1.0]) @ Hb @ np.diag([s_c, s_c, 1.0])
    info.update(chosen=tag, score=round(sc, 4))
    return H_full, info


# ----------------------------------------------------------------------------- per-part evidence
def _crop(img, x0, y0, s):
    """Square crop with zero padding outside the image."""
    H, W = img.shape[:2]
    out = np.zeros((s, s) + img.shape[2:], img.dtype)
    xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x0 + s, W), min(y0 + s, H)
    if xb > xa and yb > ya:
        out[ya - y0:yb - y0, xa - x0:xb - x0] = img[ya:yb, xa:xb]
    return out


def localise(part: Part, cad_g: np.ndarray, real_g: np.ndarray, scales=(0.9, 1.0, 1.1)) -> dict:
    """Shape-based local search (gradient-magnitude template, masked NCC) in the CAD frame.
    Returns offset (dx, dy) in CAD px, scale, and the match score."""
    x, y, w, h = part.bbox
    pad = max(4, int(0.15 * max(w, h)))
    r = max(6, int(0.25 * max(w, h)))                # search radius: a quarter of the part size
    sig = 0.15 * max(w, h)                           # prior: global registration is already good
    x0, y0 = x - pad, y - pad
    tpl = _crop(cad_g, x0, y0, max(w, h) + 2 * pad)[: h + 2 * pad, : w + 2 * pad]
    tm = cv2.dilate(_crop(part.mask, x0, y0, max(w, h) + 2 * pad)[: h + 2 * pad, : w + 2 * pad],
                    np.ones((5, 5), np.uint8)).astype(np.float32)
    best = dict(dx=0, dy=0, scale=1.0, ncc=-1.0)
    for s in scales:
        t = cv2.resize(tpl, None, fx=s, fy=s); m = cv2.resize(tm, (t.shape[1], t.shape[0]), interpolation=cv2.INTER_NEAREST)
        cx, cy = x + w / 2, y + h / 2
        sx0, sy0 = int(cx - t.shape[1] / 2 - r), int(cy - t.shape[0] / 2 - r)
        S = max(t.shape) + 2 * r
        win = _crop(real_g, sx0, sy0, S)[: t.shape[0] + 2 * r, : t.shape[1] + 2 * r]
        if m.sum() < 10 or t.std() < 1e-6:
            continue
        res = np.nan_to_num(cv2.matchTemplate(win, t, cv2.TM_CCORR_NORMED, mask=m), nan=-1, posinf=-1, neginf=-1)
        yy, xx = np.mgrid[:res.shape[0], :res.shape[1]]
        d2 = (xx - r) ** 2 + (yy - r) ** 2
        res = res * np.exp(-d2 / (2 * sig ** 2)) ** 0.5   # soft distance prior
        _, mx, _, loc = cv2.minMaxLoc(res)
        if mx > best["ncc"]:
            best = dict(dx=int(sx0 + loc[0] + t.shape[1] / 2 - cx), dy=int(sy0 + loc[1] + t.shape[0] / 2 - cy),
                        scale=s, ncc=float(mx))
    return best


def dino_part_evidence(dino: Dino, part: Part, cad: np.ndarray, real_c: np.ndarray, dx: int, dy: int,
                       ctx: float = 2.0, res: int = 448) -> dict:
    """real_c: photo pulled back into the CAD frame.
    margin  = mean over photo patches at the part of [max sim to CAD patches inside the part
              - max sim to CAD patches around it]   (>0: looks more like the part than its surroundings)
    f_real / f_cad : pooled part descriptors (for sibling consistency)."""
    x, y, w, h = part.bbox
    s = int(max(w, h) * ctx)
    cx, cy = int(x + w / 2), int(y + h / 2)
    x0, y0 = cx - s // 2, cy - s // 2
    fc = dino.dense(_crop(cad, x0, y0, s), (res, res))
    fr = dino.dense(_crop(real_c, x0 + dx, y0 + dy, s), (res, res))
    n = fc.shape[0]
    cov = cv2.resize(_crop(part.mask.astype(np.float32), x0, y0, s), (n, n), interpolation=cv2.INTER_AREA)
    I = cov > 0.5
    if I.sum() < 3:
        I = cov >= np.sort(cov.ravel())[-3]
    O = cov < 0.02
    P = fr[I]
    marg = (P @ fc[I].T).max(1) - (P @ fc[O].T).max(1)
    pool = lambda f: (lambda v: v / (np.linalg.norm(v) + 1e-8))(f[I].mean(0))
    return dict(margin=float(marg.mean()), margin_frac=float((marg > 0).mean()), n_patches=int(I.sum()),
                f_real=pool(fr), f_cad=pool(fc))


# ----------------------------------------------------------------------------- inspection
@dataclass
class Config:
    min_area_frac: float = 3e-4     # parts smaller than this (fraction of image) are 'too_small' to verify
    large_area_frac: float = 0.05   # parts larger than this are structural (box, plate, ...)
    sibling_cad_sim: float = 0.85   # DINOv2 cosine in the CAD render above which two parts are 'the same kind'
    n_null: int = 6                 # null (absent-prototype) samples per part
    rot_step: int = 30              # degrees, rotation-invariant re-matching
    ctx: float = 2.0                # crop = ctx x part size
    res: int = 448                  # DINOv2 input size for part crops
    z_min: float = 3.0              # absolute test: CAD similarity must be a 3-sigma outlier vs bare surface
    null_std_floor: float = 0.02    # floor on the null spread (only 6 samples)
    assembly_peak_z: float = 8.0    # registration peak vs displaced poses; optimisation alone gives ~3-4
                                    # on photos without the assembly, real photos give 16-19


class Inspector:
    def __init__(self, dino: Dino, cfg: Config | None = None):
        self.dino, self.cfg = dino, cfg or Config()

    # -- features -------------------------------------------------------------------------------
    def _raw_crop(self, img, part: Part, dx=0, dy=0, ang=0.0):
        x, y, w, h = part.bbox
        s = max(8, int(max(w, h) * self.cfg.ctx))
        cx, cy = int(x + w / 2), int(y + h / 2)
        c = _crop(img, cx - s // 2 + dx, cy - s // 2 + dy, s)
        if ang:
            M = cv2.getRotationMatrix2D((s / 2, s / 2), ang, 1.0)
            c = cv2.warpAffine(c, M, (s, s), borderMode=cv2.BORDER_REFLECT)
        return c

    def _crop_feats(self, img, part: Part, dx=0, dy=0, ang=0.0):
        x, y, w, h = part.bbox
        s = max(8, int(max(w, h) * self.cfg.ctx))
        cx, cy = int(x + w / 2), int(y + h / 2)
        c = _crop(img, cx - s // 2 + dx, cy - s // 2 + dy, s)
        if ang:
            M = cv2.getRotationMatrix2D((s / 2, s / 2), ang, 1.0)
            c = cv2.warpAffine(c, M, (s, s), borderMode=cv2.BORDER_REFLECT)
        f = self.dino.dense(c, (self.cfg.res, self.cfg.res))
        n = f.shape[0]
        cov = cv2.resize(_crop(part.mask.astype(np.float32), cx - s // 2, cy - s // 2, s), (n, n),
                         interpolation=cv2.INTER_AREA)
        return f, cov

    @staticmethod
    def _pool(f, cov):
        I = cov > 0.5
        if I.sum() < 3:
            I = cov >= np.sort(cov.ravel())[-3]
        v = f[I].mean(0)
        return v / (np.linalg.norm(v) + 1e-8)

    def _null_offsets(self, part: Part, free: np.ndarray, rng) -> list[tuple[int, int]]:
        """Footprint shifts that land on bare surface of large parts (no small part under them)."""
        x, y, w, h = part.bbox
        size = max(w, h)
        ys, xs = np.nonzero(part.mask)
        out, tries = [], 0
        while len(out) < self.cfg.n_null and tries < 400:
            tries += 1
            r = rng.uniform(1.3, 4.0) * size; a = rng.uniform(0, 2 * np.pi)
            dx, dy = int(r * np.cos(a)), int(r * np.sin(a))
            yy, xx = ys + dy, xs + dx
            ok = (yy >= 0) & (yy < free.shape[0]) & (xx >= 0) & (xx < free.shape[1])
            if ok.mean() < 0.99:
                continue
            if free[yy, xx].mean() > 0.95:
                out.append((dx, dy))
        return out

    # -- main -----------------------------------------------------------------------------------
    def run(self, cad: np.ndarray, real: np.ndarray, labels: np.ndarray, names: dict[int, str],
            H: np.ndarray | None = None, log=print) -> dict:
        cfg = self.cfg
        if labels.shape != cad.shape[:2]:
            labels = cv2.resize(labels.astype(np.float32), (cad.shape[1], cad.shape[0]),
                                interpolation=cv2.INTER_NEAREST).astype(np.int32)
        N = labels.size
        parts = extract_parts(labels, names)
        obj = (labels > 0).astype(np.uint8)
        reg = {}
        if H is None:
            H, reg = register(cad, real, obj, dino=self.dino)
        log(f"registration: {reg}")
        if reg.get("peak_z") is not None and reg["peak_z"] < self.cfg.assembly_peak_z:
            for p in parts:
                p.evidence["reason"] = f"assembly not found in the photo (registration peak z={reg['peak_z']})"
                p.status = "absent" if p.area > 0 else "not_visible"
                p.confidence = 0.5
            return dict(parts=parts, H=H, registration=reg, real_in_cad=None, assembly_found=False)
        real_c = cv2.warpPerspective(real, H, (cad.shape[1], cad.shape[0]),
                                     flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR)
        valid_c = cv2.warpPerspective(np.full(real.shape[:2], 255, np.uint8), H, (cad.shape[1], cad.shape[0]),
                                      flags=cv2.WARP_INVERSE_MAP | cv2.INTER_NEAREST) > 0
        cg, rg = _gm(cad), _gm(real_c)
        self._real_c_ref = real_c

        small, large = [], []
        for p in parts:
            if p.area == 0:
                p.status, p.evidence["reason"] = "not_visible", "no coherent region in the CAD mask (occluded in this view; only stray edge pixels if any)"
            elif p.area < cfg.min_area_frac * N:
                p.status, p.evidence["reason"] = "too_small", f"only {p.area} px visible in the CAD view"
            elif valid_c[p.mask > 0].mean() < 0.5:
                p.status, p.evidence["reason"] = "out_of_view", "expected location falls outside the photo"
            elif p.area > cfg.large_area_frac * N:
                large.append(p)
            else:
                small.append(p)

        # free surface for null samples: on the object, on large parts only, away from small parts
        small_union = np.zeros_like(obj)
        for p in parts:
            if p.mask is not None and p.area <= cfg.large_area_frac * N:
                small_union |= p.mask
        free = (obj > 0) & (cv2.dilate(small_union, np.ones((15, 15), np.uint8)) == 0) & valid_c
        rng = np.random.RandomState(0)

        # ---- per-part features
        for p in small:
            L = localise(p, cg, rg)
            fc, cov = self._crop_feats(cad, p)
            best = None
            for (dx, dy) in {(0, 0), (L["dx"], L["dy"])}:
                fr, _ = self._crop_feats(real_c, p, dx, dy)
                I = cov > 0.5
                if I.sum() < 3:
                    I = cov >= np.sort(cov.ravel())[-3]
                O = cov < 0.02
                marg = float(((fr[I] @ fc[I].T).max(1) - (fr[I] @ fc[O].T).max(1)).mean())
                if best is None or marg > best[0]:
                    best = (marg, dx, dy, fr)
            marg, dx, dy, fr = best
            p.evidence.update(dx=dx, dy=dy, scale=L["scale"], shape_ncc=round(L["ncc"], 3), margin=marg)
            p._fc = self._pool(fc, cov)
            p._fr = self._pool(fr, cov)
            p._cov = cov
            crops = [self._raw_crop(real_c, p, ox, oy) for (ox, oy) in self._null_offsets(p, free, rng)]
            nulls = [self._pool(fn, cov) for fn in self.dino.dense_batch(crops, cfg.res)] if crops else []
            p._fnull = np.array(nulls) if nulls else None
            p.evidence["cad_sim"] = float(p._fr @ p._fc)
            if nulls:
                ns = p._fnull @ p._fc
                p.evidence["null_cad_sim"] = float(ns.mean())
                p.evidence["null_cad_std"] = float(max(ns.std(ddof=1) if len(ns) > 1 else 0.0, cfg.null_std_floor))
            else:
                p.evidence["null_cad_sim"], p.evidence["null_cad_std"] = None, None
            p.evidence["z"] = self._z(p.evidence, p.evidence["cad_sim"])

        # ---- sibling groups (same kind of part according to the CAD render)
        n = len(small)
        parent = list(range(n))
        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]; i = parent[i]
            return i
        for i in range(n):
            for j in range(i + 1, n):
                a, b = small[i], small[j]
                if float(a._fc @ b._fc) >= cfg.sibling_cad_sim and 0.5 <= a.area / b.area <= 2.0:
                    parent[find(i)] = find(j)
        groups: dict[int, list[Part]] = {}
        for i in range(n):
            groups.setdefault(find(i), []).append(small[i])

        # ---- decide
        present_cad_levels = []   # (cad_sim - null) of confirmed present parts, image-wide domain-gap estimate
        pending_singletons = []
        for gi, G in enumerate(groups.values()):
            for p in G:
                p.evidence["group"] = gi
            if len(G) == 1:
                pending_singletons.append(G[0]); continue
            self._decide_group(G, log)
            for p in G:
                if p.status == "present" and p.evidence.get("null_cad_sim") is not None:
                    present_cad_levels.append(p.evidence["cad_sim"])
        ref = float(np.median(present_cad_levels)) if present_cad_levels else None
        for p in pending_singletons:
            self._decide_single(p, ref)

        for p in large:
            self._decide_large(p, cad, real_c, reg)

        for p in parts:
            if p.status in ("present", "absent") and p.confidence < 0.25:
                p.evidence["review"] = "low confidence - verify manually"
        return dict(parts=parts, H=H, registration=reg, real_in_cad=real_c, assembly_found=True)

    @staticmethod
    def _z(e, cad_sim):
        if e.get("null_cad_sim") is None:
            return None
        return float((cad_sim - e["null_cad_sim"]) / e["null_cad_std"])

    # -- decisions --------------------------------------------------------------------------------
    def _rot_best(self, p: Part, targets: np.ndarray, real_c) -> tuple[float, int]:
        """Best mean similarity to `targets` over in-plane rotations of the photo crop."""
        best = (float((targets @ p._fr).mean()), 0)
        angs = list(range(self.cfg.rot_step, 360, self.cfg.rot_step))
        crops = [self._raw_crop(real_c, p, p.evidence["dx"], p.evidence["dy"], a) for a in angs]
        p._frot = {}
        for ang, f in zip(angs, self.dino.dense_batch(crops, self.cfg.res)):
            v = self._pool(f, p._cov); p._frot[ang] = v
            s = float((targets @ v).mean())
            if s > best[0]:
                best = (s, ang)
        return best

    def _decide_group(self, G: list[Part], log):
        k = len(G)
        F = np.array([p._fr for p in G])
        S = F @ F.T
        nulls = [p._fnull for p in G if p._fnull is not None]
        b_sib = float(np.mean([(nl @ F.T).mean() for nl in nulls])) if nulls else 0.0
        top = float(np.max(S[~np.eye(k, dtype=bool)]))
        T = 0.5 * (b_sib + top)          # self-calibrated: halfway between 'unrelated surface' and 'best twin'
        # complete-linkage agglomerative clustering at threshold T
        clusters = [[i] for i in range(k)]
        merged = True
        while merged and len(clusters) > 1:
            merged = False; best = None
            for a in range(len(clusters)):
                for b in range(a + 1, len(clusters)):
                    link = min(S[i, j] for i in clusters[a] for j in clusters[b])
                    if link >= T and (best is None or link > best[0]):
                        best = (link, a, b)
            if best:
                _, a, b = best
                clusters[a] += clusters[b]; del clusters[b]; merged = True

        def cad_gain(idx):  # how much more the photo looks like the CAD part than like bare surface
            vals = [G[i].evidence["cad_sim"] - (G[i].evidence["null_cad_sim"] or 0) for i in idx]
            return float(np.mean(vals))
        clusters.sort(key=lambda c: (cad_gain(c), len(c)), reverse=True)
        P = clusters[0]
        # Is the reference cluster itself present?  It must look more like the CAD part than bare surface does,
        # and its parts must stand out from their surroundings (positive CAD margin).
        zP = [G[i].evidence["z"] for i in P if G[i].evidence.get("z") is not None]
        P_ok = (np.median(zP) >= self.cfg.z_min if zP else cad_gain(P) > 0) and             np.mean([G[i].evidence["margin"] for i in P]) > 0
        wP = float(np.mean([S[i, j] for i in P for j in P if i != j])) if len(P) > 1 else top
        FP = F[P]
        cadP = float(np.mean([G[i].evidence["cad_sim"] for i in P]))
        for i, p in enumerate(G):
            e = p.evidence
            e["group_size"] = k; e["sib_threshold"] = round(T, 3); e["null_sib_sim"] = round(b_sib, 3)
            if not P_ok:
                p.status, p.confidence = "absent", round(min(1.0, 0.5 + abs(cad_gain(P)) * 3), 2)
                e["reason"] = "no instance of this part kind is distinguishable from bare surface (z < z_min)"
                continue
            if i in P and len(P) > 1:
                others = F[[j for j in P if j != i]]
                sib = float((others @ p._fr).mean()); ang = 0
            elif i in P:
                sib, ang = wP, 0
            else:
                sib, ang = self._rot_best(p, FP, self._real_c_ref)
            null_cad = e["null_cad_sim"] if e["null_cad_sim"] is not None else 0.0
            cad_sim = e["cad_sim"]
            if ang:  # also re-measure CAD similarity under the found rotation
                cad_sim = max(cad_sim, float(p._frot[ang] @ p._fc))
                if e.get("z") is not None:
                    e["z"] = max(e["z"], self._z(e, cad_sim))
            s_sib = (sib - b_sib) / max(wP - b_sib, 1e-3)
            s_cad = (cad_sim - null_cad) / max(cadP - null_cad, 1e-3) if i not in P or len(P) > 1 else 1.0
            score = 0.5 * (np.clip(s_sib, -1, 2) + np.clip(s_cad, -1, 2))
            e.update(sib_sim=round(sib, 3), sib_ref=round(wP, 3), s_sib=round(float(s_sib), 3),
                     s_cad=round(float(s_cad), 3), rotation=ang, score=round(float(score), 3),
                     cluster=next(ci for ci, c in enumerate(clusters) if i in c))
        # shared fate: members of one non-reference cluster look alike in the photo, so their individual
        # (noisy) scores are estimates of the same state -> pool them before deciding
        for c in clusters[1:]:
            c = [i for i in c if "score" in G[i].evidence]
            if len(c) > 1:
                pooled = float(np.mean([G[i].evidence["score"] for i in c]))
                for i in c:
                    G[i].evidence["score_individual"] = G[i].evidence["score"]
                    G[i].evidence["score"] = round(pooled, 3)
        for i, p in enumerate(G):
            e = p.evidence
            if "score" not in e:
                continue
            score, ang = e["score"], e.get("rotation", 0)
            z_ok = e.get("z") is None or e["z"] >= self.cfg.z_min
            p.status = "present" if (score >= 0.5 and z_ok) else "absent"
            if score >= 0.5 and not z_ok:
                e["reason"] = f"looks like its siblings but not distinguishable from bare surface (z={e['z']:.1f})"
            p.confidence = round(float(min(1.0, abs(score - 0.5) * 2)), 2)
            if p.status == "present" and ang:
                e["note"] = f"present but rotated ~{ang if ang <= 180 else ang - 360} deg vs. its siblings"

    def _decide_single(self, p: Part, ref: float | None):
        e = p.evidence
        null_cad = e["null_cad_sim"] if e["null_cad_sim"] is not None else 0.0
        if ref is not None and ref > null_cad:
            s_cad = (e["cad_sim"] - null_cad) / (ref - null_cad)
            score = 0.5 * (np.clip(s_cad, -1, 2) + (1.0 if e["margin"] > 0 else 0.0))
        else:
            score = 0.5 + 5 * e["margin"]
        e.update(score=round(float(score), 3), basis="single (no CAD siblings)")
        z_ok = e.get("z") is None or e["z"] >= self.cfg.z_min
        p.status = "present" if (score >= 0.5 and z_ok) else "absent"
        p.confidence = round(float(min(1.0, abs(score - 0.5) * 2)) * 0.7, 2)  # less certain without siblings

    def _decide_large(self, p: Part, cad, real_c, reg):
        """Structural part: compare a downscaled view of the whole part, CAD vs photo, against the
        same comparison with the photo shifted by half the part size (bare background)."""
        x, y, w, h = p.bbox
        s = int(max(w, h) * 1.2); cx, cy = x + w // 2, y + h // 2
        fc = self.dino.dense(_crop(cad, cx - s // 2, cy - s // 2, s), (448, 448))
        fr = self.dino.dense(_crop(real_c, cx - s // 2, cy - s // 2, s), (448, 448))
        n = fc.shape[0]
        cov = cv2.resize(_crop(p.mask.astype(np.float32), cx - s // 2, cy - s // 2, s), (n, n), interpolation=cv2.INTER_AREA)
        I = cov > 0.5; O = cov < 0.02
        if I.sum() < 3 or O.sum() < 3:
            p.status, p.confidence = "unknown", 0.0
            return
        marg = float(((fr[I] @ fc[I].T).max(1) - (fr[I] @ fc[O].T).max(1)).mean())
        p.evidence.update(margin=marg, registration_score=reg.get("score"))
        p.status = "present" if marg > 0 else "absent"
        p.confidence = round(float(min(1.0, abs(marg) * 10)), 2)
