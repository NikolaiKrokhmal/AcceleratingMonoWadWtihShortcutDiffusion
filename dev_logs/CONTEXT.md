# MonoWAD reimplementation

Monocular 3D object detection with a weather-adaptive diffusion model, reimplemented off the
legacy `visualDet3D` tree onto Hydra + PyTorch Lightning + WandB.

## Language

**Clear / Foggy**:
The paired input images for one frame — clear is the clean reference, foggy is the same
scene with weather degradation synthesized in. The model is asymmetric around this pair:
eval and the final detection only ever use clear; foggy exists purely to drive training.
_Avoid_: left/right image, stereo pair (this is not a stereo setup, despite reusing a
legacy stereo augmentation pipeline).

**MonoWAD core**:
The `backbone → neck → Weather Codebook → diffusion → depth head → DTR` stack
(`models/MonoWAD.py`). Produces a feature map and a depth map (eval), plus a proposed loss
(train). Distinct from the **Detector**, which wraps this core with the detection head.
_Avoid_: "the model" (ambiguous — could mean core or Detector).

**Detector**:
`MonoWAD_3D` (`models/detector.py`) — wires the MonoWAD core to the detection head and owns
the depth loss. Train path returns `(cls_loss, reg_loss, l_proposed, loss_dict)`; test path
returns `(scores, bboxes, cls_indexes)` for a single sample.
_Avoid_: "the network" (used loosely elsewhere for both core and Detector).

**Weather Codebook (WC)**:
Learned codebook (`models/wc.py`) that produces the CKR loss, used to condition the
diffusion process on weather. One of the leaf modules feeding the MonoWAD core.

**Diffusion**:
The `Unet` + `GaussianDiffusion` pair (`models/diffusion/`), a heavily modified vendored
port of lucidrains' implementation. Denoises the foggy→clear residual during training and
yields **`l_proposed`**, the proposed-loss term logged alongside cls/reg loss.
_Avoid_: "denoising loss" for `l_proposed` — the proposed loss is the diffusion's training
signal, not a denoising metric.

**DFE / DPE / DTR**:
`DepthAwareFE`, `DepthAwarePosEnc`, `DepthAwareTransformer` — leaf modules with no
cross-dependencies on each other, composed inside the MonoWAD core to make the feature
extraction, positional encoding, and final transformer stage depth-aware.

**Anchor**:
A 3D box prior generated per spatial location (`models/anchors.py`, `generate_anchors`).
Anchors are filtered by a 3D frustum check before being handed to the head for
assign/encode. Anchor priors (`anchor_{mean,std}_<cls>.npy`) are precomputed per class and
loaded flat from the preprocessed data directory.

**Head**:
`AnchorBasedDetection3DHead` (`models/heads/detection_3d_head.py`) — assigns/samples
anchors against ground truth, encodes/decodes 3D boxes, and computes `loss`/`get_bboxes`.
Sits downstream of the MonoWAD core inside the Detector.

**Compound annotation**:
The dense `[B, max, 12]` tensor (`utils/annotations.py`) that packs a batch's ragged,
per-frame labels (2D box, 3D box, class) into a single padded tensor the head's `loss`
consumes. Built once per training step from the dataset's raw ragged labels.

**Reprojection**:
The step (`dataset._reproject`) that (re)builds `bbox3d`/`bbox2d` from the raw KITTI label
fields and the frame's `P2`, run after any transform (e.g. mirroring) changes `P2`. Ensures
labels stay geometrically consistent with whatever augmentation was applied.

**P2 / P2_original**:
Camera calibration matrices for a frame. `P2` is post-`CropTop`+`Resize` (what the model
actually sees); `P2_original` is the raw, full-KITTI-resolution calibration, kept around
solely to remap 2D boxes back to original resolution for 2D AP scoring. 3D boxes are metric
and need no remap.
_Avoid_: "the calibration" unqualified — always say which one.

**KITTI AP**:
The validation metric family (`monowad/eval/`): per class, per `{3d, bev, bbox}`, per
`{easy, mod, hard}` difficulty. Computed by writing per-frame KITTI result files during
`validation_step` and scoring them in `on_validation_epoch_end`. GPU-only (the rotated-IoU
kernels compile at import time), so scoring is skipped when `eval.enabled=false`.

## Relationships

- A **Detector** wraps one **MonoWAD core** and one **Head**.
- The **MonoWAD core** contains a **Weather Codebook**, a **Diffusion** stage, and the
  **DFE / DPE / DTR** modules.
- A **Clear/Foggy** pair feeds the **Diffusion** stage during training; only **Clear** is
  used at eval.
- The **Head** consumes **Anchors** plus a **Compound annotation** to compute its loss, and
  produces decoded boxes scored via **KITTI AP** at eval time.
- **Reprojection** derives `bbox3d`/`bbox2d` from raw labels and **P2**; augmentation that
  changes `P2` (e.g. mirroring) must run before reprojection, not after.

## Example dialogue

> **Dev:** "Why does validation only report `num_detections` sometimes but AP other times?"
> **Domain expert:** "`num_detections` always logs — it's just the raw inference count from
> the **Detector**'s test path. **KITTI AP** only logs when `eval.enabled=true`, since scoring
> needs the GPU-only rotated-IoU kernels and a full val pass; toggle it off for a fast
> inference-only sanity check."

> **Dev:** "Is `l_proposed` the diffusion's reconstruction error?"
> **Domain expert:** "No — it's the proposed-loss term the **Diffusion** stage contributes to
> training, logged separately from cls/reg loss. Don't conflate it with a denoising metric."

## Flagged ambiguities

- "the model" was used to mean both the **MonoWAD core** and the **Detector** in early notes
  — resolved: **Detector** wraps **MonoWAD core** + **Head**; use the specific term.
- "the calibration" was used for both **P2** and **P2_original** — resolved: always qualify
  which one, since only one is what the model actually sees.