"""CAD vs real-photo part presence check.

Usage
  python inspect_parts.py --real BG_00.png --cad FG_00.png --mask Mask_00_00.bmp --json 0000.json --out out/
  python inspect_parts.py --dir AI_sample_CAD            # every *real* image in a folder vs its CAD/mask/json

Outputs per photo: <stem>_inspection.png (side-by-side CAD | photo, green = present, red = absent,
grey = not verifiable in this view, plus list), <stem>_report.json, <stem>_report.csv
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

from cad_inspect.core import Config, Dino, Inspector, read_image, read_label_mask, read_part_map
from cad_inspect.report import render, write_reports


def find_set(folder: Path):
    """Locate CAD render / mask / json / real photos in a folder using loose naming rules."""
    files = [f for f in folder.iterdir() if f.is_file()]
    low = lambda f: f.name.lower()
    js = [f for f in files if f.suffix.lower() == ".json"]
    mask = [f for f in files if "mask" in low(f)]
    cad = [f for f in files if any(t in low(f) for t in ("_cad", "fg_", "cad.")) and f not in mask]
    real = [f for f in files if f.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
            and f not in mask and f not in cad]
    if not (js and mask and cad and real):
        raise SystemExit(f"{folder}: need a json, a *mask* image, a CAD render (_CAD / FG_) and >=1 real photo")
    return cad[0], mask[0], js[0], sorted(real)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--real", nargs="*", help="real photo(s)")
    ap.add_argument("--cad"); ap.add_argument("--mask"); ap.add_argument("--json")
    ap.add_argument("--dir", help="folder containing one CAD/mask/json set and one or more real photos")
    ap.add_argument("--out", default="out")
    ap.add_argument("--model", default="facebook/dinov2-base")
    ap.add_argument("--min-area-frac", type=float, default=Config.min_area_frac)
    a = ap.parse_args(argv)

    if a.dir:
        cad_p, mask_p, json_p, reals = find_set(Path(a.dir))
    else:
        if not (a.real and a.cad and a.mask and a.json):
            ap.error("give --dir, or all of --real --cad --mask --json")
        cad_p, mask_p, json_p, reals = Path(a.cad), Path(a.mask), Path(a.json), [Path(r) for r in a.real]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    names = read_part_map(json_p)
    labels = read_label_mask(mask_p, set(names))
    cad = read_image(cad_p)
    print(f"CAD: {cad_p.name}  mask: {mask_p.name}  parts in json: {len(names)}")
    insp = Inspector(Dino(a.model), Config(min_area_frac=a.min_area_frac))
    for rp in reals:
        t = time.time()
        real = read_image(rp)
        res = insp.run(cad, real, labels, names)
        stem = rp.stem
        render(cad, real, res, out / f"{stem}_inspection.png")
        rep = write_reports(res, out, stem)
        print(f"\n{rp.name}  ({time.time() - t:.0f}s)")
        print("  ABSENT :", rep["summary"]["absent"] or "none")
        print("  present:", rep["summary"]["present"])
        print("  not verifiable in this view:", rep["summary"]["not_verifiable"])
        print(f"  -> {out / (stem + '_inspection.png')}")


if __name__ == "__main__":
    sys.exit(main())
