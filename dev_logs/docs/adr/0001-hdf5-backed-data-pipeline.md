# HDF5-backed data pipeline, not imdb.pkl + per-file images

Legacy `visualDet3D` read per-file KITTI images plus an `imdb.pkl` index at train time. We
instead pack each split into a single `data.h5` (`scripts/pack_hdf5.py`), baking in `CropTop`
+ `Resize` (deterministic geometry ops, fixed `288x1280`) and the post-resize `P2`, with depth
GT at ¼ resolution. `PhotometricDistort`, `RandomMirror`, `Normalize`, and 3D→2D reprojection
are deliberately left **out** of the bake and run at runtime via an injected transform,
because they involve randomness or depend on `P2` changing (mirroring) — baking them would
fix the augmentation across every epoch.

## Consequences

Baking moved `PhotometricDistort` to *after* resize, so training is not bit-identical to the
legacy pipeline (accepted; val/test are identical, since they have no randomness). The data
format is now locked to whatever's baked in — adding a new deterministic geometric op needs a
re-pack of both splits.
