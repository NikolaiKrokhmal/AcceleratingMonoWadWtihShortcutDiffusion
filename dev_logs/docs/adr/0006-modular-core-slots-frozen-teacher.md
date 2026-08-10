# Modular core slots + sealed frozen teacher

The MonoWAD core's middle stages become three optional *slots* — WC
(`pretrained | pretrained_frozen | scratch | none`), enhancer
(`diffusion | shortcut | none`), and teacher (`diffusion | none`) — selected via nested
Hydra config groups under `detector/` and passed into `MonoWAD_3D` as instantiated modules
(or `None`). Slot combinations are constrained: both enhancers cross-attend to the
codebook, so `wc: none` is only legal with `enhancer: none` (asserted at build). Backbone + neck stay hard-wired,
always loaded, always frozen; DFE/DPE/DTR and the head are always present with per-component
`ckpt`/`freeze` config. Weights come from per-component files split offline out of
`MonoWAD_3D.pth`, replacing the single module-level `ckpt_path`.

Two decisions here were genuinely contested:

1. **Structural absence over fresh-init.** "Component off" means *absent from the graph*
   (enhancer → identity pass-through, WC → unconditioned enhancer), not "present with random
   weights". A randomly-initialized WC would feed garbage conditioning rather than being
   off, and "no enhancement at all" is a required ablation.
2. **The teacher is a sealed bundle, not a shared reference.** `FrozenTeacher` owns its
   *own* frozen pretrained WC + Unet+GaussianDiffusion copies and exposes only
   `enhance(clear_feat)` under `no_grad`. The pretrained diffusion needs its original WC
   conditioning to produce in-distribution targets, and the student-side WC may be fresh
   or drifting mid-run — sharing it would silently corrupt distillation targets.

A same-day follow-up session revised one decision and pinned the student-side WC down:
the shortcut U-Net originally had to run unconditioned (`cond=None`); instead, WC
conditioning is now **required** whenever an enhancer is present, and the student's WC is
a config choice among `pretrained` (default: init from `wc.pth`, trainable, `ckr` on),
`pretrained_frozen` (same init, frozen, `ckr` off — stays byte-identical to the teacher's
WC), and `scratch` (random init, trainable, `ckr` on). The teacher's sealed copy is
unaffected in all three.

Loss composition moves from hard-coded sums to a dict: active components contribute terms
(`ckr`, `wae`, `flow`, `self_consistency`, `distill`, plus `cls`/`reg`), and the module
computes `Σ cfg.loss.weights[k] · losses[k]`. Frozen components imply forced `eval()` via a
`train()` override (BatchNorm running stats), not just `requires_grad_(False)`.

Full design, config tree, and phase plan: `dev_logs/shortcut_modularization_plan.md`.

## Consequences

- Absent components' loss terms simply never appear — no special-casing. Forward passes
  neck features through when the enhancer is absent; enhancers do **not** accept
  `cond=None` — an absent WC forces an absent enhancer, so the `wc=none enhancer=shortcut`
  ablation does not exist.
- `enhancer=diffusion teacher=diffusion` holds two Unet+WC copies in memory (one trainable,
  one frozen). Intentional — that configuration is "diffusion distilling into a fresh copy
  of itself".
- The teacher's 15-step loop runs inside every training step; distillation runs cost
  roughly an extra val-speed forward per step.
- Validation always exercises `self.enhancer`; the teacher never runs at eval. Scoring the
  teacher means a separate `enhancer=diffusion teacher=none` run (byte-identical to the
  pre-refactor network, which doubles as the regression baseline).
- The global `ckpt_path` warm-start becomes legacy; per-component `ckpt:` fields supersede it.