# No dependency on legacy visualDet3D

Geometry helpers (`alpha2theta_3d`, `theta2alpha_3d`, `BBox3dProjector`, `calc_iou`,
`BackProjection`, `ClipBoxes`) and the KITTI evaluator (`eval.py`, `kitti_common.py`,
`rotate_iou.py`, `evaluate.py`) were ported directly into `monowad.utils.geometry` /
`monowad.eval` rather than importing them from `visualDet3D`. This keeps the reimplementation
self-contained and installable without carrying the legacy registry/EasyDict-based tree as a
runtime dependency.

## Consequences

Any future upstream fix in `visualDet3D`'s geometry or eval code must be manually re-ported —
the two trees can silently drift apart.
