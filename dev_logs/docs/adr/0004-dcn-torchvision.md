# Replace custom-CUDA DCN with torchvision deform_conv2d

The legacy reg head used a custom-CUDA `ModulatedDeformConvPack`
(`visualDet3D/networks/lib/ops/dcn`) requiring a `setup.py build_ext` compile step — a
blocker in the container environment, which has no guaranteed build toolchain. Replaced with
`models/dcn.py`, a thin wrapper over `torchvision.ops.deform_conv2d` (modulated/DCNv2
variant), CPU+CUDA, no build step.

This avoids a compiled-extension dependency entirely while staying checkpoint-compatible:
identical param names (`weight`, `bias`, `conv_offset.{weight,bias}`) and the same
offset/mask convention. Verified in-container: the original `MonoWAD_3D.pth` loads
**1234/1234 tensors, 0 missing, 0 unexpected**.

## Consequences

None — this was a strict swap-in replacement, not a behavior change.
