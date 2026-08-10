# Validation scores KITTI AP, not a training loss

The val split's HDF5 pack has no depth ground truth (unlike train), so the training loss
(which depends on depth GT) can't be computed on it. `validation_step` instead runs the
Detector's `test_forward` path per-sample and writes KITTI result files;
`on_validation_epoch_end` scores KITTI AP (`{3d,bev,bbox} × {easy,mod,hard}`) via the ported
evaluator, controlled by `cfg.eval`.

This is a data-availability constraint, not a preference — there's no val-loss alternative
without adding depth GT to the val pack.

## Consequences

Validation is an inference-only pass with no loss curve to watch on val. `eval.enabled=false`
gives a fast inference-only sanity pass without the AP-scoring cost (the rotated-IoU kernels
are GPU-only and a full val pass is otherwise slow — see `dev_logs/reinplementation_plan.md`
"Stubs / TODO").
