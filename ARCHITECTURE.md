# Problem 2 — Architecture: is each present part at the right place, size and orientation?

Problem 1 answers *is it there?*. Problem 2 asks *is it right?*: position, size, orientation and shape
compared with the CAD. The Problem 1 pipeline already computes raw versions of some measurements (unvalidated); this
design adds the missing pieces and turns pixel errors into engineering tolerances.

```
            ┌──────────────── inputs ────────────────┐
            │ photo │ CAD render │ stencil mask │ JSON │ (optional) 3D CAD + camera intrinsics
            └───┬───────────┬────────────┬───────────┘
                │           │            │
   [1] GLOBAL REGISTRATION (assembly-level pose)
       2D: DINOv2 mutual-NN + RANSAC  →  DINOv2 re-match on object crop  →  masked ECC on gradients   (implemented)
       3D: FoundationPose / MegaPose with the CAD mesh → 6-DoF pose → re-render CAD + mask from that pose
                │
   [2] PER-PART PRESENCE (Problem 1)  → present / absent / not verifiable      (implemented)
                │  only present parts continue
   [3] PER-PART LOCALISATION in the CAD frame
       a. shape search: gradient template, translation + scale (+ rotation)     (implemented: dx, dy, scale)
       b. appearance search: rotation-invariant DINOv2 re-match                  (implemented: rotation)
       c. precise outline: SAM 2 prompted with the part's warped CAD box/points → real part mask
                │
   [4] MEASUREMENT  (real outline vs CAD outline, both in the CAD frame)
       position  Δcentroid (px)           orientation  Δangle of min-area rect / PCA / hex-corner fit
       size      area ratio, Δw, Δh        shape        IoU, Chamfer/Hausdorff distance of contours
       3D only   per-part 6-DoF pose vs CAD placement  (ICP on depth, or per-part pose estimation)
                │
   [5] METRIC CONVERSION
       px → mm via (i) camera intrinsics + assembly pose from [1], or (ii) a known CAD dimension
       visible in the image (e.g. plate width) as the scale reference on that plane
                │
   [6] DECISION with uncertainty
       measurement noise σ estimated per image from parts that are known-good (residual spread of
       sibling parts after global registration) → flag only if |error| > tolerance + k·σ
       verdict per part: OK | MISPLACED | WRONG SIZE | ROTATED | WRONG PART | ABSENT | NOT VISIBLE
                │
   [7] OUTPUT: colour-coded overlay, displacement arrows, per-part table (mm, deg), JSON for MES/QA
```

## Why this order
* Global first, local second. A bad global fit makes *every* part look misplaced. Separating the two
  means a per-part offset is a real deviation, not a registration error. This is also why the per-part
  noise level σ is estimated from the residuals of sibling parts.
* The CAD tolerance is meaningful only in mm, so a calibrated camera or a CAD-known reference length
  is required for an accept/reject decision. In pixels only, the system can rank deviations but cannot
  sign them off.

## What the current code records today — NOT validated
* `dx, dy` – per-part offset after global registration (CAD-frame pixels), from the shape search.
  Never compared against a known true displacement.
* `scale` – best of only three template scales {0.9, 1.0, 1.1}.
* `rotation` – the in-plane rotation (30° steps) at which the photo crop best matches its siblings / CAD.
  On `BG_00_TestImage2` it correctly detects *that* the re-pasted bolt+washer are rotated (reported
  ~90–120°), but a visual estimate of the true rotation is ~150–180°, so the angle is not trustworthy.
  Hex parts are 60°-symmetric, so rotation is only meaningful modulo the part's symmetry.
* No px→mm conversion, no tolerances, no OK/MISPLACED/WRONG SIZE verdicts are implemented.

**Next step to implement Problem 2:** generate photos with known per-part shifts/scales/rotations (use
angles that are not multiples of the part's symmetry), measure the error of dx/dy/scale/rotation, then add
SAM 2 outlines, px→mm and tolerance verdicts as in the diagram above.

## What makes the data hard and how each stage copes
| Difficulty | Effect | Mitigation |
|---|---|---|
| render ≠ photo (colour, texture, lighting) | pixel comparison meaningless | DINOv2 features + gradient *shape*; decisions relative to in-image references |
| viewpoint differs from the render | parts land in wrong place | global homography (2D) or 6-DoF pose + re-render (3D) |
| CAD geometry ≠ as-built (tolerances) | small genuine offsets | local search radius ∝ part size, σ from sibling residuals |
| occlusion / self-occlusion | parts partly hidden | visible area from the stencil mask; tiny/hidden parts reported "not verifiable" |
| repeated identical parts | ambiguous matches | search window ≤ ¼ part size around the expected location |
| symmetric parts (hex bolts) | rotation ambiguous by 60° | report rotation modulo the part's symmetry (from CAD) |
| depth (parts sticking out) | homography is exact only for the dominant plane | 3D route; or per-plane homographies |

## Upgrade path
1. SAM 2 outlines → exact IoU / Hausdorff and size per part.
2. Depth or stereo (or monocular depth) → out-of-plane errors (bolt not fully tightened, part tilted).
3. FoundationPose with the CAD mesh → 6-DoF assembly pose; per-part pose refinement for 3D deviations.
4. Human-in-the-loop: borderline cases (confidence < 0.3) go to an operator; their labels calibrate the
   final score → probability mapping (isotonic regression) without retraining any network.
