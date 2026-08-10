# Experiment results summary — 2026-08-10

Summary of runs under `../results/`: 4 shortcut-enhancer training runs, each with a
`<timestamp>.hydra/` folder holding the training `config.yaml`/`overrides.yaml` plus one or
two `.out` logs from `eval_in_apptainer.sh` runs against that training run's checkpoint
(folder timestamps are `DDMMYYHHMMSS`, ordered chronologically below — `results/` itself has
no consistent naming tying folders to git history, so dates here are read directly off the
folder names); plus 2 eval-only jobs under `results/legacy_model_experiments/` against the
original, untouched MonoWAD architecture (legacy diffusion enhancer), used as the paper's
$T{=}15$ baseline — see "Legacy MonoWAD baseline" below.

All commands were run on 2×NVIDIA RTX A5000 via Apptainer/SLURM (`shared_a5000` partition),

## Fixed across all 4 shortcut runs

- Dataset: KITTI + foggy-KITTI (`monowad_train_*.out` eval logs report AP separately per
  `eval.weather_type`).
- Object class: Car only. Metric: `Car AP@{0.70,0.70,0.70}` (strict) and `@{0.70,0.50,0.50}`
  (loose), bbox/bev/3d/aos, Easy/Moderate/Hard.
- `data.batch_size=16` (per-GPU), `data.num_workers=8`, `trainer.devices=2`,
  `optimizer=Adam` (`weight_decay=0.0`), `scheduler=CosineAnnealingLR` (`eta_min=5e-6`,
  `T_max` = `max_epochs`), `trainer.gradient_clip_val=0.1`, `seed=42`,
  `detector.wc.module.codebook_dim=4096`, `detection_stack`/`head_load`/`enhancer` all
  unfrozen (i.e. fine-tuned, not kept frozen from the pretrained legacy checkpoint).
- Enhancer is always `detector/enhancer=shortcut` (this project's flow-matching /
  shortcut-model accelerated enhancer, not the original 15-step diffusion enhancer).
- `trainer.max_epochs=50`, `optimizer.lr=5e-4`.
- Val-time inference always uses 1 Euler step (`enhancer.module.steps=1`, unchanged across
  runs) — consistent with all 4 runs reporting ~22 ms/frame, ~44.5–45.5 FPS regardless of
  training configuration. Inference speed is therefore not distinguishing between these
  runs; only AP is.

## Legacy MonoWAD baseline (original architecture, `results/legacy_model_experiments/`)

Two eval-only jobs (`scripts/eval.py`, `eval_in_apptainer.sh`, `trainer.devices=1` — note:
**single GPU**, unlike the shortcut runs above which all evaluated under `devices=2`) against
the untouched original MonoWAD architecture: `detector/enhancer=diffusion` (legacy Gaussian
diffusion enhancer, `timesteps=15` default, not this repo's shortcut enhancer),
`detector/teacher=none`, `ckpt_path=null` — per `eval_in_apptainer.sh`'s comment, this means
every submodule warm-starts straight from the split pretrained checkpoint
(`checkpoints/components/*.pth`), i.e. no fine-tuning of ours has touched these weights at
all. Same data/eval pipeline as the shortcut runs (KITTI + foggy-KITTI, `batch_size=16`,
`codebook_dim=4096`).

| Job (dir) | weather | bbox (E/M/H) | 3D AP (E/M/H) | inference |
|---|---|---|---|---|
| `13-51-00` (job 7727) | foggy | 96.63 / 84.94 / 75.47 | 27.46 / 19.69 / 16.28 | 52.74 ms, 19.0 FPS |
| `14-15-30` (job 7735) | clear | 99.19 / 90.26 / 80.65 | 29.17 / 21.12 / 17.77 | 52.22 ms, 19.2 FPS |

Both jobs are `timesteps=15` (config default, not overridden) — this is the report's
**original MonoWAD, $T{=}15$** baseline, now with both weather conditions covered. Pattern
matches every shortcut run: clear beats foggy on both bbox AP (by ~5 points Moderate/Hard)
and 3D AP (here by ~1.4 points Moderate, ~1.5 Easy) — a larger clear/foggy 3D-AP gap than
any of the shortcut runs show (see cross-run table below), consistent with the untouched
legacy model having no weather-adaptation training at all (this checkpoint was never
fine-tuned by us — it's the split pretrained weights straight out of the box), whereas the
shortcut runs were explicitly trained to close that gap.

Inference time is consistent between the two weathers (52.22–52.74 ms, ~19–19.2 FPS) as
expected — weather condition doesn't change the model's compute path, only which image
stream is fed in.

### Legacy $T{=}15$ vs. this repo's shortcut enhancer — performance and eval-time comparison

| Model | timesteps/steps | weather | 3D-AP-mod | inference | Speed vs. $T{=}15$ |
|---|---|---|---|---|---|
| Original MonoWAD ($T{=}15$) | 15 | foggy | 19.69 | 52.74 ms / 19.0 FPS | 1.0× |
| Original MonoWAD ($T{=}15$) | 15 | clear | 21.12 | 52.22 ms / 19.2 FPS | 1.0× |
| Shortcut, Run 1 (best) | 1 | foggy | 19.59 | 22.31 ms / 44.8 FPS | 2.36× |
| Shortcut, Run 1 (best) | 1 | clear | 19.55 | 22.29 ms / 44.9 FPS | 2.34× |
| Shortcut, Run 2 | 1 | foggy | 19.51 | 22.06 ms / 45.3 FPS | 2.39× |
| Shortcut, Run 2 | 1 | clear | 19.23 | 22.15 ms / 45.1 FPS | 2.36× |
| Shortcut, Run 3 | 1 | foggy | 19.21 | 22.00 ms / 45.5 FPS | 2.40× |
| Shortcut, Run 3 | 1 | clear | 19.13 | 22.19 ms / 45.1 FPS | 2.35× |
| Shortcut, Run 4 | 1 | foggy | 18.94 | 22.46 ms / 44.5 FPS | 2.33× |
| Shortcut, Run 4 | 1 | clear | 19.01 | 22.67 ms / 44.1 FPS | 2.30× |

This is the headline result the report's baseline comparison is built around: at 1
inference step, the shortcut-enhancer runs are consistently **~2.3–2.4× faster**
(22.0–22.7 ms vs. ~52.5 ms per frame) than the original 15-step diffusion enhancer. On
**foggy** 3D-AP-Moderate they land within **0.1–0.75 points** of the original (19.69) —
Run 1 is closest, 0.10 AP below at less than half the latency. On **clear**, the gap is
larger: every shortcut run trails the legacy clear result (21.12) by **1.6–2.1 AP points**
— unlike the foggy comparison, none of the shortcut runs get close to legacy-clear. That
makes sense given what the legacy model actually is: an unmodified pretrained checkpoint
that has presumably seen a lot of clear-weather-like data historically (MonoWAD's own
clear-weather numbers), whereas the shortcut runs were fine-tuned with a training recipe
built around closing the *foggy* gap, which may be trading some clear-weather headroom
for foggy robustness.

**Confound to flag:** the legacy baseline ran on `trainer.devices=1` while every shortcut
run above used `devices=2`. `inference_time_ms`/FPS is logged as a per-image average, so it
shouldn't be strongly sensitive to GPU count (each GPU processes its own shard at the same
per-image cost), but it hasn't been verified that DDP eval and single-GPU eval produce
identical per-image timing on this codebase — worth a single-GPU rerun of one shortcut
config to confirm before quoting the ~2.3–2.4× numbers in the paper.

## Per-run configuration and results

### Run 1 — `220726174938` (2026-07-22 17:49)

First run after the 2026-07-21 bugfix pass. Checkpoint evaluated:
`outputs/2026-07-21/14-23-57/v05vi83q/checkpoints/epoch29-step3480.ckpt` (per
`eval_in_apptainer.sh`'s comment) — i.e. epoch 29 of a configured 50, not a completed run.

- `detector/wc=pretrained_frozen`, `detector/teacher=none` (**no distillation** — the only
  run of the 4 with the teacher disabled; `loss.weights.distill=0` explicit)
- `enhancer.module` left at config defaults (`max_steps=16`, `train_steps=16`,
  `flow_ratio_warmup_epochs=10`)
- `loss.detection_start_epoch=1`, `detection_ramp_epochs=5` — detection loss ramps in from
  epoch 1, much earlier than every other run (default/other-runs' start is epoch 20)
- All other loss weights explicit at 1.0 (`cls`, `reg`, `ckr`, `flow`, `self_consistency`),
  `wae=0`

| Weather | bbox (E/M/H) | 3D AP (E/M/H) | inference |
|---|---|---|---|
| clear (`7725.out`) | 98.63 / 89.05 / 79.74 | 27.01 / 19.55 / 16.42 | 22.29 ms, 44.9 FPS |
| foggy (`7726.out`) | 98.15 / 86.36 / 77.15 | 26.16 / 19.59 / 16.51 | 22.31 ms, 44.8 FPS |

Both `.out` files were cut off mid-print, before the final `"clear"`/`"foggy"` line that
every other log has, but the bbox-AP pattern (clear consistently above foggy — see all
other runs below) confirms `7725.out` is clear and `7726.out` is foggy. **Best 3D AP of
all 4 shortcut runs on both weathers** (easy up to 27.01, moderate ~19.55–19.59, and
notably the *foggy* moderate AP, 19.59, is the single highest number among the shortcut
runs) — achieved with the teacher/distillation loss disabled and the earliest detection
warmup start of any run, at only 29/50 epochs.

### Run 2 — `020826191737` (2026-08-02 19:17)

- `detector/wc=pretrained` (default, **trainable** — the only one of the 4 runs that does
  not freeze the weather codebook), `detector/teacher=diffusion` (default, distill on)
- `enhancer.module` at defaults (`max_steps=16`, `train_steps=16`,
  `flow_ratio_warmup_epochs=10`)
- `loss.weights.wae=0`, `self_consistency=1.0`, `detection_ramp_epochs=10`
  (`detection_start_epoch` left at its default of 20)

| Weather | bbox (E/M/H) | 3D AP (E/M/H) | inference |
|---|---|---|---|
| foggy (`7681.out`) | 98.48 / 82.25 / 75.01 | 25.84 / 19.51 / 16.43 | 22.06 ms, 45.3 FPS |
| clear (`7724.out`) | 98.80 / 87.22 / 79.97 | 25.58 / 19.23 / 16.40 | 22.15 ms, 45.1 FPS |

### Run 3 — `030826100417` (2026-08-03 10:04)

Identical overrides to Run 2 except `detector/wc=pretrained_frozen` — isolates the effect
of freezing the weather codebook.

| Weather | bbox (E/M/H) | 3D AP (E/M/H) | inference |
|---|---|---|---|
| clear (`7670.out`, tagged "clear weather") | 98.89 / 89.35 / 79.99 | 25.25 / 19.13 / 16.22 | 22.19 ms, 45.1 FPS |
| foggy (`7678.out`) | 98.47 / 82.54 / 75.27 | 25.89 / 19.21 / 16.24 | 22.00 ms, 45.5 FPS |

Nearly identical numbers to Run 2 (trainable WC) — freezing the weather codebook made
little measurable difference to AP in this setup.

### Run 4 — `030826172130` (2026-08-03 17:21)

Identical overrides to Run 3 (`wc=pretrained_frozen`, `teacher=diffusion`,
`detection_start_epoch` default 20) except a larger self-consistency grid:
`enhancer.module.max_steps=64`, `train_steps=64` (vs. the default 16).

| Weather | bbox (E/M/H) | 3D AP (E/M/H) | inference |
|---|---|---|---|
| clear (`7666.out`, tagged "clear weather") | 98.78 / 87.16 / 77.75 | 24.90 / 19.01 / 16.35 | 22.67 ms, 44.1 FPS |
| foggy (`7680.out`) | 98.47 / 82.38 / 72.95 | 25.02 / 18.94 / 16.04 | 22.46 ms, 44.5 FPS |

Slightly below Runs 2/3 (16-step grid) across the board — bumping the self-consistency
grid from 16 to 64 steps did not help at 50 epochs, and cost a bit of inference speed too.

## Cross-run comparison (3D AP, Moderate)

| Run | wc | teacher | detection start/ramp | grid (max/train steps) | 3D-AP-mod clear | 3D-AP-mod foggy |
|---|---|---|---|---|---|---|
| 1 (220726) | frozen | **none** | epoch 1 / 5 | 16/16 | **19.55** | **19.59** |
| 2 (020826) | trainable | diffusion | epoch 20 / 10 | 16/16 | 19.23 | 19.51 |
| 3 (030826-1) | frozen | diffusion | epoch 20 / 10 | 16/16 | 19.13 | 19.21 |
| 4 (030826-2) | frozen | diffusion | epoch 20 / 10 | 64/64 | 19.01 | 18.94 |
| legacy $T{=}15$ | pretrained (untouched) | none | n/a | 15 timesteps | 21.12 | 19.69 |

## Takeaways

1. **Run 1 (no distillation teacher, detection warmup starting at epoch 1 instead of 20)
   is the clear best of the 4 shortcut runs** on both weathers (3D-AP-mod 19.55 clear /
   19.59 foggy, easy up to 27.01) — and it gets there from only 29/50 epochs, while every
   other run trained the full 50. Two changes distinguish it from the rest: the frozen
   diffusion teacher/distillation loss is off entirely, and the detection head starts
   training almost immediately (epoch 1) rather than after a long delay (epoch 20). Either
2. **Runs 2, 3, 4 (with the diffusion teacher, default epoch-20 detection warmup) cluster
   tightly** around 3D-AP-mod ≈ 19.0–19.5, both weathers, all fully trained to 50 epochs.
   Freezing vs. training the weather codebook (Run 2 vs. 3) and growing the
   self-consistency grid from 16 to 64 steps (Run 3 vs. 4) both had small-to-negative
   effects in this range — neither looks like a clear win at 50 epochs.
3. Foggy vs. clear AP gap is generally small for 3D AP on the shortcut runs (≤0.3 mod AP,
   and reversed — foggy slightly *ahead* of clear — in Runs 1 and 2) but consistently
   larger for bbox AP (clear runs ~3–5 points above foggy on bbox-Moderate/Hard in every
   run). The **legacy untouched model shows a much bigger foggy/clear 3D-AP gap**
   (21.12 clear vs. 19.69 foggy, ~1.4 points) than any shortcut run — consistent with the
   shortcut runs being explicitly fine-tuned to close that gap, while the legacy model has had no such training.
4. Inference speed (~22 ms/frame, ~44–45.5 FPS) is stable across all shortcut
   configurations, as expected since val-time step count is fixed at 1 regardless of
   `train_steps`/`max_steps`; Run 4's 64-step grid costs a small amount (~44.1–44.5 FPS vs.
   ~45 FPS elsewhere).
5. **Against the original 15-step MonoWAD diffusion enhancer (~52.2–52.7 ms/frame,
   ~19–19.2 FPS), every shortcut run is ~2.3–2.4× faster** at 1 inference step. On
   **foggy** AP the shortcut runs are competitive (within 0.1–0.75 points of legacy,
   Run 1 closest); on **clear** AP they trail legacy by a larger 1.6–2.1 points. The
   speed/accuracy story is therefore weather-dependent: near-parity + 2.3–2.4× speedup on
   foggy (the condition MonoWAD targets), a real but smaller accuracy cost on clear. See
   "Legacy MonoWAD baseline" above for the single-GPU-vs-2-GPU eval confound on the timing
   comparison, and the still-missing `timesteps=4` naive-truncation baseline (baseline #2
   in the report) needed to complete the speed/accuracy curve.
