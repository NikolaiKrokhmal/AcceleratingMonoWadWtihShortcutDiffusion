# Augmentation pipeline: two deliberate departures from legacy

`transforms.py` ports `visualDet3D/data/pipeline/stereo_augmentator.py`, pared down to what
isn't baked into `data.h5` (see [ADR-0001](./0001-hdf5-backed-data-pipeline.md)). Two points
deliberately diverge from a straight port:

1. **`RandomMirror` drops the clear/foggy role swap.** Legacy `RandomMirror` lived in a
   *stereo* pipeline and swapped `left_image ↔ foggy` plus `P2 ↔ P3` on mirror — correct for
   swapping left/right stereo cameras. MonoWAD reused the right-image slot for the foggy
   image, so the swap got applied to clear↔foggy, where it has no geometric meaning: the
   model is asymmetric (clear is the clean eval reference; foggy only drives the diffusion's
   `noise = foggy - clean`). We mirror clear/foggy/depth/P2/labels in place, without swapping
   which array fills which slot.
2. **`PhotometricDistort` shares one sampled set of random params across clear and foggy**
   (not independent per-image sampling), so the weather residual stays coherent between the
   two.

Both are silent deviations from the legacy source — a future diff against
`stereo_augmentator.py` would otherwise look like a bug and get "fixed" back to the
stereo-correct-but-MonoWAD-incorrect behavior.

## Consequences

Dropping the clear/foggy swap has no label implication: labels are geometry-driven off
flip + `P2`, identical either way. Both departures are covered by sanity checks (residual
stays 0 when clear == foggy; box/`x`/`cx` reflect about the image width).
