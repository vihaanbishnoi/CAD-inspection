"""Held-out stress tests (synthetic), none of which were used while designing the method.

Each case derives a new photo/mask/json from the sample data and states what MUST come out.
Expectations are about the physical truth of the generated image, not about what the method
happens to output.
"""
import json, sys, time, os, tempfile
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cad_inspect.core import Dino, Inspector, read_image, read_label_mask, read_part_map, extract_parts

D = ROOT / "AI_sample_CAD"
TMP = Path(os.environ.get("EDGE_TMP", tempfile.mkdtemp()))
H_CACHE = os.environ.get("H_CACHE")


def load(sub=""):
    d = D / sub
    names = read_part_map(d / "0000.json")
    return read_image(d / "FG_00.png"), read_label_mask(d / "Mask_00_00.bmp", set(names)), names


def photo_mask(labels, values, H, shape, dilate=0.15):
    """Where the listed parts lie in the photo (via a known-good homography), slightly dilated."""
    names = {v: str(v) for v in np.unique(labels) if v}
    clean = {p.value: p.mask for p in extract_parts(labels, names) if p.mask is not None}
    out = np.zeros(shape[:2], np.uint8)
    for v in values:  # each part dilated by its own size, stray anti-aliasing pixels excluded
        m = cv2.warpPerspective(clean[v] * 255, H, (shape[1], shape[0]), flags=cv2.INTER_NEAREST)
        ys, xs = np.nonzero(m)
        k = int(dilate * max(np.ptp(xs), np.ptp(ys))) | 1
        out |= cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    return out


def remove_parts(img, labels, values, H, dilate=0.5):
    """Simulate a physically removed part: cover its footprint with bare surface of the same assembly
    taken from the nearest free area (seamless clone), like the hand-edited test images do."""
    names = {v: str(v) for v in np.unique(labels) if v}
    parts = extract_parts(labels, names)
    N = labels.size
    small = np.zeros(labels.shape, np.uint8)
    for q in parts:
        if q.mask is not None and q.area <= 0.05 * N:
            small |= q.mask
    free_c = ((labels > 0) & (cv2.dilate(small, np.ones((25, 25), np.uint8)) == 0)).astype(np.uint8) * 255
    free = cv2.warpPerspective(free_c, H, (img.shape[1], img.shape[0]), flags=cv2.INTER_NEAREST)
    free = cv2.erode(free, np.ones((9, 9), np.uint8))
    out = img.copy()
    fp = photo_mask(labels, values, H, img.shape, dilate)
    n, lab, st, _ = cv2.connectedComponentsWithStats(fp)
    for i in range(1, n):
        comp = (lab == i).astype(np.uint8) * 255
        ys, xs = np.nonzero(comp); size = max(np.ptp(xs), np.ptp(ys))
        best = None
        for r in np.linspace(1.1, 5, 30) * size:
            for a in np.linspace(0, 2 * np.pi, 24, endpoint=False):
                dx, dy = int(r * np.cos(a)), int(r * np.sin(a))
                yy, xx = ys + dy, xs + dx
                if yy.min() < 0 or xx.min() < 0 or yy.max() >= img.shape[0] or xx.max() >= img.shape[1]:
                    continue
                if (free[yy, xx] > 0).mean() > 0.995:
                    best = (dx, dy); break
            if best: break
        if best is None:
            raise RuntimeError("no free surface to fill removed part")
        dx, dy = best
        shifted = cv2.warpAffine(img, np.float32([[1, 0, -dx], [0, 1, -dy]]), (img.shape[1], img.shape[0]),
                                 borderMode=cv2.BORDER_REFLECT)
        a = cv2.GaussianBlur(comp.astype(np.float32) / 255, (0, 0), max(2, size * 0.03))
        a = np.clip(a * 1.5, 0, 1)[..., None]           # opaque inside, feathered rim
        out = (out * (1 - a) + shifted * a).astype(np.uint8)
    return out


def rotate_part(img, labels, value, H, ang):
    m = photo_mask(labels, [value], H, img.shape, dilate=0.35)
    ys, xs = np.nonzero(m); cx, cy = xs.mean(), ys.mean()
    R = cv2.getRotationMatrix2D((cx, cy), ang, 1.0)
    rot = cv2.warpAffine(img, R, (img.shape[1], img.shape[0]))
    disk = np.zeros(m.shape, np.uint8); r = int(0.5 * max(np.ptp(xs), np.ptp(ys)))
    cv2.circle(disk, (int(cx), int(cy)), r, 255, -1)
    out = img.copy(); out[disk > 0] = rot[disk > 0]
    return out


def warp_photo(img, sc=0.85, rot=7, tx=120, ty=-60, persp=2e-5, alpha=0.75, beta=30, blur=1.2, jpeg=60):
    h, w = img.shape[:2]
    A = cv2.getRotationMatrix2D((w / 2, h / 2), rot, sc); T = np.vstack([A, [0, 0, 1]]); T[0, 2] += tx; T[1, 2] += ty
    T[2, 0] = persp
    out = cv2.warpPerspective(img, T, (w, h), borderMode=cv2.BORDER_REFLECT)
    out = cv2.convertScaleAbs(out, alpha=alpha, beta=beta)
    out = cv2.GaussianBlur(out, (0, 0), blur)
    ok, enc = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, jpeg])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)


def main():
    dino = Dino(); insp = Inspector(dino)
    results = []

    skip = set(os.environ.get("SKIP_CASES", "").split(","))

    def run(name, cad, real, labels, names, expect_absent, expect_present, H=None, allow_skip=()):
        if name.split()[0] in skip:
            print("[SKIP]", name); return None
        t = time.time()
        out = insp.run(cad, real, labels, names, H=H, log=lambda *a: None)
        st = {p.value: p for p in out["parts"]}
        bad = []
        for v in expect_absent:
            if st[v].status != "absent":
                bad.append(f"{v}:{st[v].name} expected absent got {st[v].status}")
        for v in expect_present:
            if st[v].status != "present":
                bad.append(f"{v}:{st[v].name} expected present got {st[v].status}")
        print(f"[{'PASS' if not bad else 'FAIL'}] {name} ({time.time()-t:.0f}s) reg={out['registration'].get('chosen')}"
              f"  absent={sorted(v for v, p in st.items() if p.status == 'absent')}")
        for b in bad:
            print("     ", b)
        for v, p in sorted(st.items()):
            if v in set(expect_absent) | set(expect_present):
                e = p.evidence
                print(f"       {v:3d} {p.status:8s} score={e.get('score', float('nan')):+.2f} s_sib={e.get('s_sib', float('nan')):+.2f} "
                      f"s_cad={e.get('s_cad', float('nan')):+.2f} rot={e.get('rotation', 0)}")
        results.append((name, not bad))
        return out

    cad1, lab1, names1 = load(); cad2, lab2, names2 = load("TestCase2")
    real1 = read_image(D / "BG_00.png"); real2 = read_image(D / "TestCase2" / "BG_00.png")
    # reference homographies (computed once by the pipeline itself on the untouched photos)
    H1 = np.load(Path(H_CACHE) / "H_BG.npy") if H_CACHE else insp.run(cad1, real1, lab1, names1, log=lambda *a: None)["H"]
    H2 = np.load(Path(H_CACHE) / "H_C2.npy") if H_CACHE else insp.run(cad2, real2, lab2, names2, log=lambda *a: None)["H"]
    bolts1 = [22, 23, 24, 25, 26]; washers1 = [6, 7, 8, 9, 10]

    # 1. full registration under viewpoint + photometric + blur + JPEG change, with T1's real removals
    t1 = read_image(D / "BG_00_TestImage.png")
    run("T1 under warp/lighting/blur/jpeg (registration from scratch)", cad1, warp_photo(t1), lab1, names1,
        expect_absent=[10, 24], expect_present=[22, 23, 25, 26, 7, 8, 9])

    # 2. a different removal tool (inpainting) on a different bolt: centre bolt + its washer
    run("inpaint-removed centre bolt 23 + washer 9", cad1, remove_parts(real1, lab1, [23, 9], H1), lab1, names1,
        expect_absent=[23, 9], expect_present=[22, 24, 25, 26, 6, 7, 8, 10], H=H1)

    # 3. MAJORITY of a sibling group removed (3 of 4 plate bolts) -> cluster vote must not flip
    run("TestCase2: 3 of 4 plate bolts gone", cad2, remove_parts(real2, lab2, [28], H2), lab2, names2,
        expect_absent=[28, 30, 31], expect_present=[29], H=H2)

    # 4. ALL members of a sibling group gone -> no in-image 'present' reference exists
    run("TestCase2: all 4 plate bolts gone", cad2, remove_parts(real2, lab2, [28, 29], H2), lab2, names2,
        expect_absent=[28, 29, 30, 31], expect_present=[], H=H2)

    # 5. all five bolt heads of case 1 removed (keep washers)
    run("case1: all bolt heads (and washers under them) gone", cad1, remove_parts(real1, lab1, bolts1, H1), lab1, names1,
        expect_absent=bolts1, expect_present=[], H=H1)

    # 6. a present part rotated in place -> must stay present
    run("case1: bolt 22 rotated 60 deg in place", cad1, rotate_part(real1, lab1, 22, H1, 60), lab1, names1,
        expect_absent=[], expect_present=bolts1 + [8, 9, 10], H=H1)

    # 7. negative control: photo of the background only (no assembly at all)
    bg = real1[2300:3024, 0:1000]
    bg = cv2.resize(bg, (real1.shape[1], real1.shape[0]), interpolation=cv2.INTER_CUBIC)
    run("negative control: background only, no object", cad1, bg, lab1, names1,
        expect_absent=bolts1 + washers1, expect_present=[])

    # 7b. second negative control: a wall from TestCase2's photo
    wall = real2[0:600, 0:900]
    wall = cv2.resize(wall, (real2.shape[1], real2.shape[0]), interpolation=cv2.INTER_CUBIC)
    run("negative control 2: wall only (TestCase2 CAD)", cad2, wall, lab2, names2,
        expect_absent=[28, 29, 30, 31, 15, 19], expect_present=[])

    # 8. input-format robustness: dict-style json, single-channel mask at half resolution
    names_dict = {v: n for v, n in names2.items()}
    (TMP / "alt.json").write_text(json.dumps({n: v for v, n in names_dict.items()}))
    cv2.imwrite(str(TMP / "alt_mask.png"), cv2.resize(lab2.astype(np.uint8), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_NEAREST))
    n_alt = read_part_map(TMP / "alt.json"); l_alt = read_label_mask(TMP / "alt_mask.png", set(n_alt))
    assert n_alt == names2, "dict-style json parsed differently"
    run("TestCase2 with dict json + 1-channel half-res mask", cad2, real2, l_alt, n_alt,
        expect_absent=[30, 31], expect_present=[28, 29, 15, 19], H=H2)

    # FRESH (written after the z-test / assembly-gate changes; never used for tuning)
    run("FRESH case1: 4 of 5 bolt heads gone (26 kept)", cad1, remove_parts(real1, lab1, [22, 23, 24, 25], H1),
        lab1, names1, expect_absent=[22, 23, 24, 25], expect_present=[26], H=H1)
    run("FRESH TestCase2: both side bolts gone", cad2, remove_parts(real2, lab2, [15, 19], H2), lab2, names2,
        expect_absent=[15, 19, 30, 31], expect_present=[28, 29], H=H2)
    run("FRESH case1: top-left bolt head + washer gone, rest intact", cad1, remove_parts(real1, lab1, [25], H1),
        lab1, names1, expect_absent=[25], expect_present=[22, 23, 24, 26, 8, 9, 10], H=H1)

    print("\nSUMMARY:", sum(ok for _, ok in results), "/", len(results), "passed")
    for n, ok in results:
        print(("  PASS " if ok else "  FAIL ") + n)


if __name__ == "__main__":
    main()
