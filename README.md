# Accelerating MonoWAD with Shortcut Diffusion

A reimplementation of **MonoWAD** (Weather-Adaptive Diffusion for Robust Monocular 3D
Object Detection) on **Hydra** (config) · **PyTorch Lightning** (training) · **WandB**
(logging) — with its 15-step Gaussian diffusion weather-enhancer replaced by a
**shortcut / flow-matching model** distilled from the original, cutting the enhancer down
to a single inference step.

The model is a monocular 3D detector for KITTI that trains on clear/foggy image pairs.
At inference only the clear image is used; the weather-adaptive diffusion stage enhances
its neck features during training.

**Headline result:** the shortcut enhancer runs **~2.3–2.4× faster** per frame
(22.0–22.7 ms vs. ~52.2–52.7 ms) than the original 15-step diffusion enhancer, landing
within 0.1–0.75 3D-AP points of it on foggy weather (the condition MonoWAD targets), at a
larger ~1.6–2.1 point cost on clear weather. See [Results](#results) below.

This repo is a reimplementation built on top of the original
[MonoWAD](https://github.com/visualaikhu/monowad) — see
[Acknowledgments](#acknowledgments).

---

## Setting up the Apptainer for interactive work

```bash
srun --partition=shared_a5000 --gres=gpu:2 --cpus-per-task=8 --mem=64G --time=04:00:00 --pty bash
apptainer shell --nv /truenas/sif_images/pytorch_cuda12.6_ngc_conda_vscode.sif
source /opt/conda/etc/profile.d/conda.sh
export PYTHONPATH=$(pwd)/src
```

---

## Repository layout

```
configs/            # Hydra config tree (entry point: configs/config.yaml)
src/monowad/        # Python package — data, models, LightningModule, eval, utils
scripts/            # thin entrypoints (train.py, eval.py, split_checkpoint.py, …)
checkpoints/
  MonoWAD_3D.pth            # original monolithic checkpoint (gitignored)
  components/               # per-component files produced by split_checkpoint.py
    backbone_neck.pth
    wc.pth
    diffusion.pth
    detection_stack.pth
    head.pth
data/               # gitignored — KITTI tree + preprocessed HDF5/npy artifacts
outputs/            # gitignored — Hydra timestamped run dirs, wandb, Lightning ckpts
dev_logs/           # domain docs and ADRs (start here for background)
```

---

## Results

Full writeup with per-run configs, ablations, and takeaways:
[`dev_logs/2026-08-10-experiment-results-summary.md`](dev_logs/2026-08-10-experiment-results-summary.md).
All numbers below are `Car AP@{0.70,0.70,0.70}` (strict) on KITTI + foggy-KITTI, run on
2×RTX A5000; the shortcut enhancer evaluated at 1 Euler step.

| Model | steps | weather | 3D-AP-mod | inference | Speed vs. original |
|---|---|---|---|---|---|
| Original MonoWAD (diffusion, $T{=}15$) | 15 | foggy | 19.69 | 52.74 ms / 19.0 FPS | 1.0× |
| Original MonoWAD (diffusion, $T{=}15$) | 15 | clear | 21.12 | 52.22 ms / 19.2 FPS | 1.0× |
| **Shortcut (best run)** | **1** | **foggy** | **19.59** | **22.31 ms / 44.8 FPS** | **2.36×** |
| **Shortcut (best run)** | **1** | **clear** | **19.55** | **22.29 ms / 44.9 FPS** | **2.34×** |

Takeaways (see the linked doc for all 4 shortcut runs and ablations):

- The best shortcut run disables the distillation teacher entirely and starts ramping in
  the detection loss from epoch 1 instead of epoch 20 — the single biggest lever found so
  far, and it gets there in 29/50 epochs.
- On foggy weather (what MonoWAD targets) the shortcut enhancer is competitive with the
  original at less than half the latency; on clear weather it trails by a larger margin,
  plausibly because training was tuned to close the foggy gap specifically.
- Inference speed (~22 ms/frame) is stable across every shortcut configuration tried,
  since val-time step count is fixed at 1 regardless of training-time step count.

---

## Hydra config structure

`configs/config.yaml` is the composition root. It declares a Hydra *defaults list* that
picks one file from each config group, then adds a handful of top-level keys (`seed`,
`eval`, and the legacy `ckpt_path`).

```
configs/
  config.yaml               ← defaults list + top-level keys
  paths/
    default.yaml            ← root_dir, data_dir, ckpt_dir, output_dir (path interpolations)
  data/
    kitti.yaml              ← batch_size, num_workers, rgb_shape, H5 paths, anchor npy paths
  detector/
    monowad.yaml            ← _target_: MonoWAD_3D, network_cfg (obj_types, head, anchor cfg)
    wc/
      pretrained.yaml       ← WeatherCodebook warm-started and trainable
      pretrained_frozen.yaml← WeatherCodebook warm-started, frozen (ckr skipped)
      scratch.yaml          ← WeatherCodebook from random init, trainable
      none.yaml             ← no WC (only legal with enhancer=none)
    enhancer/
      diffusion.yaml        ← legacy 15-step Unet+GaussianDiffusion, warm-started
      shortcut.yaml         ← shortcut flow-matching Unet (t,d)-conditioned, trained from scratch
      none.yaml             ← identity pass-through (raw neck features)
    teacher/
      diffusion.yaml        ← FrozenTeacher: sealed pretrained WC + diffusion (train-only)
      none.yaml             ← no teacher, no distill loss
  loss/
    default.yaml            ← per-term weights, detection_start_epoch, detection_ramp_epochs
  optimizer/
    adam.yaml               ← torch.optim.Adam lr/weight_decay
  scheduler/
    cosine.yaml             ← CosineAnnealingLR T_max/eta_min
  trainer/
    default.yaml            ← PyTorch Lightning Trainer (epochs, GPUs, precision, clip, val cadence)
  logger/
    wandb.yaml              ← WandbLogger project/entity/name
```

### The detector slot system

`detector/monowad.yaml` targets `MonoWAD_3D`. The three optional *slots* —
**wc**, **enhancer**, and **teacher** — are separate nested config groups under
`detector/`. Hydra composes them into `cfg.detector.wc`, `cfg.detector.enhancer`, and
`cfg.detector.teacher`, which are then recursively instantiated and passed to the
constructor.

| Slot | Options | Notes |
|------|---------|-------|
| `detector/wc` | `pretrained` · `pretrained_frozen` · `scratch` · `none` | `none` only legal with `enhancer=none`; both enhancers require WC conditioning (asserted at build) |
| `detector/enhancer` | `diffusion` · `shortcut` · `none` | `none` → neck features pass through untouched |
| `detector/teacher` | `diffusion` · `none` | `diffusion` → sealed frozen `FrozenTeacher` bundle; runs only during training under `no_grad` |

Each non-`none` slot config is wrapped in `monowad.models.build.load_component`:

```yaml
_target_: monowad.models.build.load_component
module:
  _target_: monowad.models.wc.WeatherCodebook
  ...
ckpt: ${paths.ckpt_dir}/wc.pth   # null = random init
freeze: false
```

`load_component` instantiates the inner `module`, loads `ckpt` if given, applies
`requires_grad_(False)` if `freeze: true`, and registers it for the `eval()`-override
registry (so frozen BatchNorm layers never update their running stats during `trainer.fit`).

### Loss composition

`loss/default.yaml` holds per-term scalar weights. The module computes
`total = Σ weights[k] · losses[k]` over whatever terms active components return.
Setting a weight to `0.0` disables the term; terms from absent components never appear.

```yaml
weights:
  cls: 1.0
  reg: 1.0
  ckr: 1.0            # Weather Codebook reconstruction loss
  wae: 1.0            # diffusion enhancer only
  flow: 1.0           # shortcut enhancer only
  self_consistency: 1.0
  distill: 1.0        # shortcut → teacher knowledge distillation

detection_start_epoch: 20   # cls/reg forced to 0 before this epoch
detection_ramp_epochs: 5    # then linearly ramped 0 → configured weight
```

### Path interpolation

`paths/default.yaml` reads `PROJECT_ROOT` from the environment (set by `pyrootutils` in
the entrypoint) and derives all other paths from it. Override any path on the CLI:

```bash
python scripts/train.py paths.ckpt_dir=/mnt/checkpoints/components
```

---

## Running training

`scripts/train.py` is the single entry point. Hydra composes `configs/config.yaml` and
any CLI overrides, then hands the config to `MonoWADModule` and `pytorch_lightning.Trainer`.

Override syntax: `group.key=value` (no spaces around `=`). Add a key that does not exist in
any YAML file with `+group.key=value`.

### Quick sanity pass (1 train + 1 val batch, then exit)

```bash
python scripts/train.py trainer.fast_dev_run=true
```

### Inside the Docker container (laptop)

```bash
# Start the container once (mounts $PWD as /workspace, starts Jupyter on :8888)
./run.sh

# Run training in the already-running container
docker exec -w /workspace \
  -e PYTHONPATH=/workspace/src \
  ai_ev python scripts/train.py \
    data.batch_size=2 data.num_workers=0 \
    trainer.max_epochs=120
```

`data.num_workers=0` is required when CUDA is initialized in the parent process (Lightning
default) — forked workers crash at step 0 otherwise. Compute dominates I/O so this costs
little.

### On the HPC (Apptainer)

Edit `train_in_apptainer.sh` to set Hydra overrides, then choose one of the two launch
modes below. `WANDB_MODE=offline` is set in `train_in_apptainer.sh` — compute nodes have
no internet. Sync runs afterward:

```bash
wandb sync outputs/wandb/offline-run-*
```

#### Queuing a batch job (recommended — log out freely)

`submit_train.sh` wraps `run_hpc_job.sh` as a SLURM batch script:

```bash
cd /path/to/AcceleratingMonoWadWtihShortcutDiffusion
sbatch submit_train.sh
# → Submitted batch job 12345
```

You can log out immediately. Logs land in `monowad_train_<jobid>.out` / `.err` next to the
script.

```bash
squeue -u $USER                          # check status (PD = pending, R = running)
tail -f monowad_train_12345.out          # follow stdout (replace with your job ID)
scancel 12345                            # cancel if needed
```

Key SLURM parameters in `submit_train.sh` (edit the file to change them):

| Parameter | Value | Notes |
|-----------|-------|-------|
| `--partition` | `shared_a5000` | Check available partitions with `sinfo` |
| `--gres` | `gpu:2` | Must match `trainer.devices` in `train_in_apptainer.sh` |
| `--time` | `48:00:00` | Increase if 100 epochs needs more; check cluster max wall time |
| `--mem` | `64G` | Increase if OOM |

#### Interactive session

```bash
srun --partition=shared_a5000 --gres=gpu:2 --cpus-per-task=8 --mem=64G --time=04:00:00 --pty bash

# Then from inside the allocated node:
cd /path/to/AcceleratingMonoWadWtihShortcutDiffusion
./run_hpc_job.sh
```

---

## Common configurations

### 1. Original MonoWAD (regression baseline)

The pretrained 15-step diffusion enhancer, no distillation teacher. Byte-identical to the
pre-refactor network and the starting point for all ablations.

```bash
python scripts/train.py \
  detector/wc=pretrained \
  detector/enhancer=diffusion \
  detector/teacher=none
```

This is equivalent to running "today's network": the diffusion U-Net warm-starts from
`checkpoints/components/diffusion.pth` and is fine-tuned jointly with the WC.

### 2. Main experiment — shortcut enhancer with distillation teacher

The shortcut flow-matching net trains from scratch, distilling from the frozen pretrained
diffusion teacher.

```bash
python scripts/train.py \
  detector/wc=pretrained \
  detector/enhancer=shortcut \
  detector/teacher=diffusion
```

This is the default config in `config.yaml`. The `distill` loss term measures how well
the shortcut student copies the teacher's enhanced features. Monitor `train/distill`
alongside `val/Car_3d_mod` to pick `loss.detection_start_epoch` from the first run.

### 3. Changing the loss function

Loss weights are plain YAML scalars and can be overridden from the CLI without touching
any file:

```bash
# Double the distillation weight, halve self-consistency
python scripts/train.py loss.weights.distill=2.0 loss.weights.self_consistency=0.5

# Disable the CKR term entirely
python scripts/train.py loss.weights.ckr=0.0

# Start detection earlier and ramp it faster
python scripts/train.py loss.detection_start_epoch=10 loss.detection_ramp_epochs=3
```

To make a persistent variant, add a new file under `configs/loss/` and reference it in the
defaults list or on the CLI:

```bash
# configs/loss/no_distill.yaml
python scripts/train.py loss=no_distill
```

### 4. Swapping the teacher model

The teacher slot accepts `diffusion` or `none`. Switch between them on the CLI:

```bash
# Add a frozen teacher to any run
python scripts/train.py detector/teacher=diffusion

# Remove the teacher (no distill loss, no 15-step teacher pass per training step)
python scripts/train.py detector/teacher=none
```

The `diffusion` teacher is a `FrozenTeacher` bundle — it owns its **own** copies of the
pretrained WC and diffusion U-Net (loaded from `checkpoints/components/wc.pth` and
`diffusion.pth`), runs under `no_grad`, and never updates. It is independent of the
student-side `detector/wc` and `detector/enhancer` slots. This means
`enhancer=diffusion teacher=diffusion` holds two U-Net + WC copies in memory (one trainable,
one frozen) — that configuration is "the diffusion net distilling into a fresh copy of
itself".

The teacher runs only during training; validation always exercises `self.enhancer`. To
score the teacher's own detection performance, run it as the enhancer with no teacher:

```bash
python scripts/train.py \
  detector/wc=pretrained \
  detector/enhancer=diffusion \
  detector/teacher=none \
  eval.enabled=true
```

### 5. Ablation: raw neck features (no enhancement)

```bash
python scripts/train.py \
  detector/wc=none \
  detector/enhancer=none \
  detector/teacher=none
```

`wc=none` is only legal with `enhancer=none` — both enhancers require WC conditioning and
the combination is refused at model build time.

### 6. Ablation: pin student WC to the teacher's

The student's WC is frozen and never drifts from the pretrained init, keeping the student's
conditioning byte-identical to the teacher's for the whole run.

```bash
python scripts/train.py \
  detector/wc=pretrained_frozen \
  detector/enhancer=shortcut \
  detector/teacher=diffusion
```

### 7. Ablation: WC learned from scratch

```bash
python scripts/train.py \
  detector/wc=scratch \
  detector/enhancer=shortcut \
  detector/teacher=diffusion
```

---

## Useful overrides reference

| Override | Default | Why you'd change it |
|----------|---------|---------------------|
| `trainer.fast_dev_run=true` | false | 1 train + 1 val batch, then exit — fastest smoke test |
| `data.batch_size=N` | 8 | Drop to 2–4 on smaller GPUs (diffusion U-Net is memory-heavy) |
| `data.num_workers=0` | 8 | Required when CUDA init happens in parent (inside Docker) |
| `trainer.max_epochs=N` | 120 | Mirror with `scheduler.T_max=N` so cosine LR anneals over the full run |
| `trainer.devices=2` | 1 | Multi-GPU (DDP) |
| `trainer.precision=16` | 32 | Mixed precision — saves memory |
| `trainer.check_val_every_n_epoch=N` | 5 | Validation cadence |
| `+trainer.limit_val_batches=N` | — | Cap validation for smoke runs (full val pass is slow) |
| `+trainer.enable_checkpointing=false` | true | Skip checkpoint writes for smoke runs |
| `eval.enabled=false` | true | Skip KITTI AP scoring (rotated-IoU kernels are GPU-only) |
| `eval.score_thr=0.4` | 0.4 | Min confidence for KITTI result files |
| `logger.name=my-run` | auto | WandB run name |
| `logger.entity=my-team` | null | WandB team or user |
| `seed=0` | 42 | Global seed |

---

## First-time setup: checkpoint split

The pretrained weights ship as a single `checkpoints/MonoWAD_3D.pth`. Split it into
per-component files before the first run:

```bash
python scripts/split_checkpoint.py
```

This writes `backbone_neck.pth`, `wc.pth`, `diffusion.pth`, `detection_stack.pth`, and
`head.pth` under `checkpoints/components/`. The script asserts full coverage (no silently
dropped keys) and that the two duplicate Unet views in the original dict agree.

---

## Background reading

| File | Contents |
|------|----------|
| `dev_logs/CONTEXT.md` | Domain glossary — MonoWAD core vs Detector, WC, Diffusion, clear/foggy, KITTI AP, etc. |
| `dev_logs/shortcut_modularization_plan.md` | Slot architecture, shortcut training internals, teacher design, phase plan |
| `dev_logs/docs/adr/0006-modular-core-slots-frozen-teacher.md` | ADR for the slot + sealed teacher decision |
| `dev_logs/initial_reimplementation_details.md` | Training invocation guide, WandB setup, useful override table |
| `dev_logs/reinplementation_plan.md` | KITTI AP eval flow, `rotate_iou.py` CUDA import notes |

---

## Acknowledgments

This project reimplements and builds on **MonoWAD: Weather-Adaptive Diffusion Model for
Robust Monocular 3D Object Detection**, by the VisualAIKHU lab (Korea University):

> [github.com/visualaikhu/monowad](https://github.com/visualaikhu/monowad)

The pretrained weather codebook, diffusion enhancer, and detection backbone/head all
warm-start from the original authors' checkpoint. This repo's contribution is the
shortcut/flow-matching enhancer that replaces MonoWAD's 15-step Gaussian diffusion stage
(`src/monowad/models/diffusion/shortcut.py`), the distillation training recipe used to
transfer it from the original diffusion enhancer, and the surrounding Hydra/Lightning
reimplementation. Licensed under MIT, carrying forward the original repo's license (see
[`LICENSE`](LICENSE)).
