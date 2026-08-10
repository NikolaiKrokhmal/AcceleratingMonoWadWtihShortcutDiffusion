# Shortcut flow matching + modular MonoWAD core — plan

Restructure the MonoWAD core so its middle stages become configurable *slots*, then add a
shortcut flow-matching enhancer (a second U-Net conditioned on timestep **and** stepsize)
that can be distilled from the original pretrained diffusion acting as a frozen teacher.
Decisions below were settled in the 2026-07-04 grill session and amended in the same-day
follow-up planning session (student-model internals; WC no longer optional for enhancers);
the structural decision is recorded in
`docs/adr/0006-modular-core-slots-frozen-teacher.md`.

## Decisions (settled)

| Question | Decision |
|---|---|
| Always-frozen scope | DLA-102 backbone + DLAUp neck: always built, always loaded, always frozen. |
| Always-present components | DFE / DPE / DTR (+ `depth_embed`, `img_conv`) and the head: always in the graph; per-component load (pretrained/scratch) and freeze are config choices. |
| Structurally optional slots | **WC** (`pretrained \| pretrained_frozen \| scratch \| none`; `none` only legal with `enhancer: none`), **enhancer** (`diffusion \| shortcut \| none`), **teacher** (`diffusion \| none`). |
| Teacher supervision | Output-level distillation: teacher runs its full 15-step enhancing pass; student regresses the final enhanced feature. |
| Teacher construction | Sealed frozen bundle with its **own** pretrained WC + Unet+GaussianDiffusion copies. Training-only, `no_grad`, contributes no loss terms of its own. |
| Shortcut net | Same 256-ch 36×160 feature space, same Unet backbone + a stepsize embedding → conditioned on (t, d), Frans et al. shortcut-model formulation (flow matching + self-consistency). WC conditioning is **required** — the U-Net asserts a codebook at build. (This already held de facto for the diffusion enhancer: its mid cross-attention crashes on `codebook=None`.) |
| Self-consistency | Paper (Frans et al.) **d/2 recursion**, not the reference file's d=0 bootstrap: `v1 = s(x_t, t, d/2)`, `x_mid = x_t + (d/2)·v1`, `v2 = s(x_mid, t+d/2, d/2)`, target `= (v1+v2)/2` under `no_grad`. Shortcut samples draw `d ∈ {2/M, …, 1}` so `d/2` stays on the grid. |
| Train-time student rollout | **1 step**: `x + v(x, t=0, d=1)`. One grad-enabled U-Net call serves both the `distill` loss and (post-warmup, `head_input=student`) the head input. Val-time `steps` stays an independent knob; multi-step val is covered by the consistency ladder, not distillation. |
| `wc` for the shortcut run | Config choice among three variants: `pretrained` (**default**; trainable, `ckr` on — the codebook drifts toward what the student needs), `pretrained_frozen` (same init, `freeze: true`, `ckr` off — conditioning stays byte-identical to the teacher's WC all run), `scratch` (random init, trainable, `ckr` on). The teacher keeps its own sealed frozen WC copy in all cases. |
| U-Net composability | YAML scalars only (`dim, dim_mults, full_attn, attn_heads, attn_dim_head, resnet_block_groups, flash_attn`). Hydra `_target_`-level block swapping deferred until a concrete block experiment exists. |
| `head_input` | `student \| teacher`, default **`student`** (detection losses backprop through the detection stack into the shortcut net once enabled). |
| Checkpoint source | Split `MonoWAD_3D.pth` **offline** into per-component files; each component config carries `ckpt: <path or null>`. |
| Loss composition | Components return a loss **dict**; the module computes `total = Σ cfg.loss.weights[k] · losses[k]`. Missing/zero weight = term off. Terms from absent components never appear. |
| Phased training | Detection losses gated off until `detection_start_epoch`, then linearly ramped over `detection_ramp_epochs`. Gate via loss weights + skipping the detection forward — **never** via optimizer surgery. Fixed epoch first; metric-triggered callback later if the curves justify it. |
| Eval path | Validation always runs `self.enhancer`; the teacher never runs at val. "Evaluate the teacher" = a run with `enhancer=diffusion teacher=none` (byte-identical to today's network). |

## Target architecture

```python
class MonoWAD(nn.Module):
    def __init__(self, wc=None, enhancer=None, teacher=None, head_input="student", ...):
        # backbone + neck: built internally, loaded from backbone_neck.pth, frozen
        # wc / enhancer / teacher: instantiated (or None) — Hydra passes them in
        # dfe/dpe/dtr/depth_embed/img_conv: always built, load/freeze per config
        # asserts wc is not None whenever enhancer is not None (both enhancers
        # cross-attend to the codebook; wc=none is only legal with enhancer=none)

    def forward(self, x):
        training = x["training"]
        clear_feat = self._extract(x["image"])                    # frozen path
        foggy_feat = self._extract(x["foggy"]) if training else None
        losses = {}

        cond = None                                               # 1. conditioning
        if self.wc is not None:
            if training: cond, losses["ckr"] = self.wc(clear_feat, foggy_feat)
            else:        cond = self.wc(clear_feat)

        teacher_feat = None                                       # 2. teacher (train-only)
        if training and self.teacher is not None:
            with torch.no_grad():
                teacher_feat = self.teacher.enhance(clear_feat)

        if self.enhancer is None:                                 # 3. enhancement
            feat = clear_feat                                     #    identity when absent
        else:
            if training and self.head_input == "teacher":
                feat = teacher_feat        # skip student enhance — saves a reverse pass
                student_out = None         # losses() rolls its own 1-step for distill
            else:
                feat = self.enhancer.enhance(clear_feat, cond=cond)
                student_out = feat if training else None   # share the rollout w/ distill
            if training:
                losses.update(self.enhancer.losses(
                    clear=clear_feat, foggy=foggy_feat, cond=cond,
                    teacher=teacher_feat, student_out=student_out))

        ...                                                        # 4. DFE/DPE/DTR (unchanged)
        return out_feat, depth, losses
```

### Enhancer interface

Both enhancers expose the same two methods so `forward` never branches on which one it has:

```python
class DiffusionEnhancer(nn.Module):        # wraps today's Unet + GaussianDiffusion
    def losses(self, clear, foggy, cond, teacher=None, student_out=None) -> dict:
        # {"wae": ...}
    def enhance(self, feat, cond) -> Tensor                       # 15-step reverse loop

class ShortcutEnhancer(nn.Module):         # new (t, d)-conditioned Unet
    def losses(self, clear, foggy, cond, teacher=None, student_out=None) -> dict:
        # {"flow": ..., "self_consistency": ...,
        #  "distill": mse(student_out, teacher)}  — only if teacher given.
        # student_out: the caller's 1-step rollout when head_input=student already
        # produced one (shared call); rolled internally otherwise (e.g. warmup).
    def enhance(self, feat, cond, steps=None) -> Tensor
        # Euler loop, steps defaults from config (1-step capable).
        # NOT @inference_mode — the distill/head path backprops through it;
        # val runs under Lightning's no_grad anyway.
```

Shortcut training internals (deliberate deviations from
`dev_logs/shortcut_diffusion_reference.py`, which is otherwise the basis):

- **Batch split:** `flow_ratio` (default 0.75) of the batch trains grounding (`d=0`
  conditioning, `t ~ U[0,1]`, target `clean − foggy`); the rest trains self-consistency
  with `d ∈ {2/M, …, 1}` and `t = k·d` on the grid (`t + d ≤ 1`).
- **d/2 recursion** for consistency targets (see decisions table) — the reference's two
  d=0 bootstrap queries never exercise the step-size conditioning in targets.
- **No `[0,1]↔[-1,1]` normalization** — these are neck features, not images; identity,
  matching how the current `GaussianDiffusion` path effectively behaves.
- **Scale `t` and `d` by `M` before the sinusoidal embeddings** — base-10000 sinusoids
  over raw `[0,1]` inputs barely resolve 1/16 differences; the current diffusion embeds
  integer timesteps 0–14, this restores that resolution.
- **Empty-subset NaN guard on both loss terms** — the reference guards the consistency
  side only; `int(0.75·b) = 0` at `b=1` makes the grounding MSE NaN.
- **Build asserts:** `mid_dim == codebook_dim` (the YAML scalars can silently break the
  cross-attention geometry), codebook required.
- Reuses the existing diffusion blocks + in-tree `attend.py` (the reference imports
  `Attend` from `visualDet3D`).

### Teacher bundle

```python
class FrozenTeacher(nn.Module):
    """Pretrained WC + diffusion fused into a target generator. Inference-only."""
    def __init__(self, wc_ckpt, diffusion_ckpt):
        ...  # build WC + DiffusionEnhancer, load both, requires_grad_(False), eval()

    @torch.no_grad()
    def enhance(self, clear_feat):
        return self.diffusion.enhance(clear_feat, self.wc(clear_feat))
```

Why it owns its WC instead of sharing the student's: the pretrained diffusion was trained
*with* WC conditioning (unconditioned targets would be garbage), and the student's WC may be
`none`, `scratch`, or unfrozen-and-drifting — the teacher's targets must stay stationary.
A run with `enhancer=diffusion teacher=diffusion` therefore holds two Unet+WC copies in
memory (one trainable, one frozen) — intentional; that's "old diffusion distilling into a
fresh copy of itself" with zero special-casing.

### Freezing semantics

`requires_grad_(False)` alone is not enough — DLA is full of BatchNorm and `trainer.fit()`
calls `module.train()`, which would keep updating running stats in "frozen" parts. The core
keeps a registry of always-eval submodules (backbone, neck, teacher, plus anything with
`freeze: true`) and overrides `train()`:

```python
def train(self, mode=True):
    super().train(mode)
    for m in self._always_eval: m.eval()
    return self
```

### Component loading

A uniform `load_component` wrapper instantiates a module, loads its `ckpt` (or leaves random
init when `null`), applies `freeze`, and tags it for the always-eval registry:

```yaml
_target_: monowad.models.build.load_component
module: {_target_: monowad.models.wc.WeatherCodebook, ...}
ckpt: ${paths.ckpt_dir}/wc.pth      # null = train from scratch
freeze: false
```

## Hydra config tree

Nested groups under `detector/` pack to `detector.<slot>`, so `instantiate(cfg.detector)`
passes them straight into `MonoWAD_3D(network_cfg=..., wc=..., enhancer=..., teacher=...)`
with recursive instantiation. Absent slots: a `none.yaml` whose whole body is `null` does
**not** work — Hydra/OmegaConf composes it to an empty dict `{}`, which passes `is not
None` checks (found in stage-0 testing). Each `none.yaml` instead carries a
`# @package detector` header and sets its key explicitly (`wc: null`); the core also
refuses any slot that is neither `None` nor an `nn.Module`.

```
configs/
  config.yaml                 # defaults list gains the slot groups + loss group
  detector/
    monowad.yaml              # slimmed: obj_types, head cfg, detection-stack load/freeze,
                              # head_input
    wc/        {pretrained, pretrained_frozen, scratch, none}.yaml
    enhancer/  {diffusion, shortcut, none}.yaml
    teacher/   {diffusion, none}.yaml
  loss/
    default.yaml
```

`enhancer/shortcut.yaml` carries the U-Net scalars (`dim: 64`, `dim_mults: [1, 2, 4]`,
`full_attn: [false, false, true]`, `attn_heads`, `attn_dim_head`, `resnet_block_groups`,
`flash_attn`) plus `max_steps: 16` (M), `flow_ratio: 0.75`, `steps: 1` (val-time Euler
steps), `train_steps: 1` (the differentiable rollout).

```yaml
# config.yaml defaults (additions)
defaults:
  - detector: monowad
  - detector/wc: pretrained
  - detector/enhancer: shortcut
  - detector/teacher: diffusion
  - loss: default

# loss/default.yaml
weights:
  cls: 1.0
  reg: 1.0            # depth folds into reg as today; own key later if needed
  ckr: 1.0
  wae: 1.0            # diffusion enhancer only
  flow: 1.0           # shortcut enhancer only
  self_consistency: 1.0
  distill: 1.0
detection_start_epoch: 20   # cls/reg forced to 0 before this epoch
detection_ramp_epochs: 5    # then linear 0 -> configured weight
```

Representative runs:

```bash
# today's network, byte-identical (regression baseline)
detector/wc=pretrained detector/enhancer=diffusion detector/teacher=none
# the main experiment
detector/wc=pretrained detector/enhancer=shortcut detector/teacher=diffusion
# ablation: raw neck features, no enhancement
detector/wc=none detector/enhancer=none detector/teacher=none
# ablation: student conditioning pinned to the teacher's WC
detector/wc=pretrained_frozen detector/enhancer=shortcut detector/teacher=diffusion
# ablation: codebook learned jointly from scratch
detector/wc=scratch detector/enhancer=shortcut detector/teacher=diffusion
```

(`wc=none enhancer=shortcut` was dropped in the follow-up session: enhancers require WC
conditioning, so `wc: none` composes only with `enhancer: none` — asserted at build.)

## Module-level changes (`module.py`)

- `training_step` stops hard-coding `cls + reg + l_proposed`; it reads the loss dict,
  applies `cfg.loss.weights` with the phase gate, logs every term individually (the
  `loss_dict` logging loop already generalizes), and logs the effective detection weight.
- Phase gate: before `detection_start_epoch`, detection weights are 0 **and** the detector
  is told to skip the detection stack forward (`run_detection=False` on the train path) —
  no DFE/DTR/head/anchor-assignment cost during warmup.
- All trainable params go to the optimizer at step 0; the phase boundary lives purely in
  the loss. No optimizer reconfiguration mid-fit (Adam state for late-added params would
  start cold, and Lightning makes mid-fit optimizer surgery painful).
- Hard 0→1 switches destabilize; the linear ramp over `detection_ramp_epochs` is cheap
  insurance.
- The global `ckpt_path` warm-start in `MonoWADModule.__init__` is superseded by
  per-component `ckpt:` fields and gets removed (keep `ckpt_path=null` working for one
  release of the configs, then drop).

## Checkpoint split (offline, one-time)

`scripts/split_checkpoint.py`: read `checkpoints/MonoWAD_3D.pth`, write per-component files
under `checkpoints/components/`:

| File | Source key prefixes |
|---|---|
| `backbone_neck.pth` | `mono_core.backbone.*`, `mono_core.neck.*` |
| `wc.pth` | `mono_core.codebook.*` |
| `diffusion.pth` | `mono_core.diffusion.*` (see note) |
| `detection_stack.pth` | `mono_core.dfe.*`, `mono_core.dpe.*`, `mono_core.dtr.*`, `mono_core.depth_embed.*`, `mono_core.img_conv.*` |
| `head.pth` | `bbox_head.*`, `depth_loss.*` (if any params) |

**Note — duplicated Unet keys:** `unet` is a submodule of both `MonoWAD` and
`GaussianDiffusion`, so the state dict carries the same tensors twice
(`mono_core.unet.*` and `mono_core.diffusion.model.*`). Split from the `mono_core.diffusion.*`
view only and assert the two views agree; the script must also assert that the union of all
prefix groups covers the full state dict (no silently dropped keys).

## Phases

1. **Checkpoint split.** `scripts/split_checkpoint.py` + coverage/duplication asserts.
   Verify: every tensor accounted for; re-assembled dict `allclose` to the original.
2. **Refactor, no behavior change.** `DiffusionEnhancer` wrapper, slotted `MonoWAD.forward`,
   loss-dict plumbing through detector + module, `load_component`, freeze/always-eval
   mechanics. Old monolithic config still composes to the identical network.
   Verify: `fast_dev_run` with all `freeze: false`, all slots = today's components →
   loss terms match a pre-refactor run to float tolerance; frozen-backbone run shows
   backbone grads absent and BN stats static across a step.
3. **Config tree.** New groups as above; delete the superseded keys from
   `detector/monowad.yaml`; representative-run matrix composes without struct-mode errors.
4. **Teacher + phase gate.** `FrozenTeacher`, `head_input` switch, warmup gating +
   ramp in `training_step`, `run_detection` flag on the detector train path.
   Verify: warmup step spends no time in the head (profile or assert not-called);
   `train/distill` logs; teacher params report `requires_grad=False` and stay in eval mode.
5. **Shortcut enhancer.** New (t, d)-conditioned Unet in `models/diffusion/shortcut.py`
   (YAML-scalar hyperparams; reuses the existing diffusion blocks + in-tree `attend.py`),
   flow-matching + d/2-recursion self-consistency losses, `distill` via the shared 1-step
   rollout, grad-enabled N-step `enhance` with `steps` from config (1-step capable),
   `cond` required. Deviations from the reference file per "Shortcut training internals"
   above (identity normalization, t/d scaled by M, NaN guards, build asserts).
   Verify: `fast_dev_run` on the full distillation config and on the
   `wc=pretrained_frozen` / `wc=scratch` variants; loss curves finite; 1/2/4-step val
   sweep on one checkpoint produces detections (checks the consistency ladder composes).
6. **Docs.** Update `CONTEXT.md` with the new terms (Enhancer, Teacher/Student, slots,
   `head_input`, warmup phase) once the code lands, so the glossary tracks reality.

## Expectations / known costs

- **Teacher cost:** the 15-step reverse loop runs inside every training step (roughly a
  val-speed forward per step). Unavoidable while augmentation (mirroring, photometric)
  randomizes inputs per epoch. If a no-augmentation run ever happens, teacher features
  become deterministic per frame and could be precomputed — keep the door open, don't
  build it now.
- **`distill` floor:** with a trainable student-side WC (`wc=pretrained` or `scratch`),
  the student's conditioning drifts from the teacher's during warmup; `distill` is
  expected to plateau at a nonzero floor, not reach zero. Not a bug. The
  `wc=pretrained_frozen` variant removes this effect (conditioning stays identical to the
  teacher's), which is exactly what makes it a useful ablation.
- **Warmup monitoring:** val AP runs student features through the frozen pretrained
  detection stack, so AP climbing toward the teacher-run's AP directly measures how well
  the student copies the teacher — use it (with `train/distill`) to pick
  `detection_start_epoch` empirically from the first run.