"""Evaluate the inspector on the provided sample data against hand-labelled ground truth.

Ground truth was written down from visual inspection BEFORE the method was designed:
  BG_00            : every visible CAD part present
  BG_00_TestImage  : top-right bolt head (24) and its washer (10) painted out  -> absent
  BG_00_TestImage2 : top-right bolt+washer cut, rotated and re-pasted          -> PRESENT (pose differs)
  BG_00_TestImage3 : top-left bolt head (25) scribbled over                     -> absent, its washer (7) present
  TestCase2        : top plate bolts (30, 31) missing, bare holes               -> absent
Anything not listed as absent and assessed by the pipeline is expected present.
"""
import sys, os, time, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cad_inspect.core import Dino, Inspector, read_image, read_label_mask, read_part_map, register

D = ROOT / "AI_sample_CAD"
CASES = {
    "BG": (D / "BG_00.png", D, set()),
    "T1": (D / "BG_00_TestImage.png", D, {10, 24}),
    "T2": (D / "BG_00_TestImage2.png", D, set()),
    "T3": (D / "BG_00_TestImage3.png", D, {25}),
    "C2": (D / "TestCase2" / "BG_00.png", D / "TestCase2", {30, 31}),
}
# parts a human can clearly see in the photo; the pipeline must assess them (not skip as too small)
MUST_ASSESS = {"BG": {6, 7, 8, 9, 10, 22, 23, 24, 25, 26}, "C2": {28, 29, 30, 31, 15, 19}}


def main(cache_dir=None, only=None):
    dino = Dino()
    insp = Inspector(dino)
    tot = dict(tp=0, tn=0, fp=0, fn=0)
    failures = []
    for k, (real_p, d, absent) in CASES.items():
        if only and k not in only:
            continue
        cad = read_image(d / "FG_00.png"); real = read_image(real_p)
        names = read_part_map(d / "0000.json"); lab = read_label_mask(d / "Mask_00_00.bmp", set(names))
        H = None
        if cache_dir:
            hp = Path(cache_dir) / f"H_{k}.npy"
            H = np.load(hp) if hp.exists() else None
        t = time.time()
        out = insp.run(cad, real, lab, names, H=H, log=lambda *a: None)
        if cache_dir and H is None:
            np.save(Path(cache_dir) / f"H_{k}.npy", out["H"])
        print(f"\n== {k}  ({time.time() - t:.0f}s)")
        for p in out["parts"]:
            if p.status in ("present", "absent"):
                exp = "absent" if p.value in absent else "present"
                ok = exp == p.status
                key = {("absent", "absent"): "tp", ("present", "present"): "tn",
                       ("absent", "present"): "fn", ("present", "absent"): "fp"}[(exp, p.status)]
                tot[key] += 1
                e = p.evidence
                print(f"  {'OK ' if ok else 'XX '} {p.value:3d} {p.name[:24]:24s} {p.status:8s} conf={p.confidence:.2f} "
                      f"score={e.get('score', e.get('margin', 0)):+.2f} s_sib={e.get('s_sib', float('nan')):+.2f} "
                      f"s_cad={e.get('s_cad', float('nan')):+.2f} rot={e.get('rotation', 0)} grp={e.get('group')}")
                if not ok:
                    failures.append((k, p.value, p.name, exp, p.status))
        skipped = [(p.value, p.status) for p in out["parts"] if p.status not in ("present", "absent")]
        print("  not assessed:", skipped)
        for v in MUST_ASSESS.get(k, ()):
            p = next(p for p in out["parts"] if p.value == v)
            if p.status not in ("present", "absent"):
                failures.append((k, v, p.name, "assessed", p.status))
        for v in absent:
            p = next(p for p in out["parts"] if p.value == v)
            if p.status not in ("present", "absent"):
                failures.append((k, v, p.name, "absent", p.status))
    print("\nconfusion (positive = absent):", tot)
    print("FAILURES:" if failures else "ALL CASES PASS", *failures, sep="\n  ")
    return failures


if __name__ == "__main__":
    main(cache_dir=os.environ.get("H_CACHE"), only=sys.argv[1:] or None)
