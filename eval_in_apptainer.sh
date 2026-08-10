#!/bin/bash
# Run validation-only (KITTI AP eval) against a trained checkpoint, via scripts/eval.py
# (MonoWADModule.load_from_checkpoint + trainer.validate — no fit()). Meant to be run
# from an already-active Apptainer shell (conda env activated, cwd = my_implementation)
# — this script does NOT enter the container itself, see run_hpc_job.sh for that.
#
# IMPORTANT: the component-composition and architecture overrides below must match
# whatever the checkpoint was *trained* with (train_in_apptainer.sh), or
# load_from_checkpoint will hit a state_dict mismatch / silently build wrong shapes.
# Training-only knobs (optimizer, scheduler, loss weights, logger) are omitted here —
# they don't affect trainer.validate(); scripts/eval.py also forces logger=False.
#
# Every override below is a `group.key=value` path into configs/ (see
# scripts/eval.py -> @hydra.main(config_path="configs", config_name="config")).
# Uncomment/edit whatever you need; leave the rest commented as a reference of
# every knob that exists. Composition choices (which yaml a group resolves to)
# use `group/subgroup=name` with no dot; leaf values use `group.key=value`.
# Every trailing comment states the value that applies if the line stays commented out.

export PYTHONPATH="$(pwd)/src"
export PYTHONUNBUFFERED=1
export WANDB_MODE=offline

OVERRIDES=(
  ## --- checkpoint to evaluate ---
  # Original MonoWAD paper baseline (legacy diffusion enhancer) for comparison against
  # this repo's shortcut-enhancer runs. No fine-tuning run of ours uses enhancer=diffusion,
  # so leave ckpt_path at its default null: eval.py builds the model straight from cfg,
  # which per-submodule warm-starts from checkpoints/components/*.pth (split out of
  # MonoWAD_3D.pth by scripts/split_checkpoint.py) — i.e. the untouched original pretrained
  # model, unmodified by any of our training.
  # "ckpt_path=/path/to/some.ckpt"        # default: null; Lightning .ckpt from a training run

  ## --- weather condition to evaluate on ---
  # "clear": detector runs on clear images (default, matches training validation)
  # "foggy": detector runs on foggy images (set this to get foggy AP for paper comparison)
  "eval.weather_type=clear"

  ## --- component composition (configs/detector/{wc,enhancer,teacher}/*.yaml) ---
  # original MonoWAD architecture: wc + legacy diffusion enhancer, no distillation teacher
  # "detector/wc=pretrained"              # wc warm-started + trainable (default) — original MonoWAD architecture
  # "detector/wc=pretrained_frozen"       # wc warm-started, frozen
  # "detector/wc=scratch"                 # wc random init, trainable
  # "detector/wc=none"                    # no wc slot, only legal with enhancer=none
  # "detector/enhancer=shortcut"          # flow-matching enhancer; this repo's main experiment
  "detector/enhancer=diffusion"         # legacy 15-step diffusion enhancer; original MonoWAD architecture
  # "detector/enhancer=none"              # raw neck features, no enhancer
  # "detector/teacher=diffusion"          # frozen distillation teacher (default)
  "detector/teacher=none"               # no teacher, no distill loss — original MonoWAD architecture has no distillation

  ## --- trainer (configs/trainer/default.yaml) ---
  "trainer.devices=1"                     # default: 1
  # "trainer.accelerator=gpu"             # default: gpu
  # "trainer.precision=32"                # default: 32 (or 16-mixed / bf16-mixed)
  # "trainer.strategy=ddp_find_unused_parameters_true"   # default: ddp_find_unused_parameters_true

  ## --- data (configs/data/kitti.yaml) ---
  "data.num_workers=8"                    # default: 8
  "data.batch_size=16"                   # default: 8, per-GPU batch size
  # "data.pin_memory=true"                # default: true
  # "data.rgb_shape=[288,1280]"           # default: [288, 1280] (H, W; no spaces inside the list)
  # "data.val_h5=/path/to/val/data.h5"       # default: ${paths.val_dir}/data.h5
  # "data.anchor_mean=/path/to/anchor_mean_Car.npy"  # default: ${paths.train_dir}/anchor_mean_Car.npy
  # "data.anchor_std=/path/to/anchor_std_Car.npy"    # default: ${paths.train_dir}/anchor_std_Car.npy

  ## --- detector / network_cfg (configs/detector/monowad.yaml) ---
  # "detector.network_cfg.head_input=student"   # default: student (or teacher)
  # "detector.network_cfg.backbone_neck.ckpt=/path/to/backbone_neck.pth"    # default: ${paths.ckpt_dir}/backbone_neck.pth
  # "detector.network_cfg.detection_stack.ckpt=/path/to/detection_stack.pth"  # default: ${paths.ckpt_dir}/detection_stack.pth
  # "detector.network_cfg.head.anchors_cfg.sizes=[24]"                # default: [24]
  # "detector.network_cfg.head.anchors_cfg.ratios=[0.5,1.0,2.0]"      # default: [0.5, 1.0, 2.0]
  # "detector.network_cfg.head.test_cfg.score_thr=0.75"               # default: 0.75
  # "detector.network_cfg.head.test_cfg.nms_iou_thr=0.4"              # default: 0.4
  # "detector.network_cfg.head.test_cfg.post_optimization=false"      # default: false

  ## --- enhancer module internals (configs/detector/enhancer/{shortcut,diffusion}.yaml) ---
  # must match training: architecture-relevant (dims), not just tuning
  # "detector.enhancer.module.max_steps=16"       # default: 16; shortcut only, self-consistency grid (power of two)
  # "detector.enhancer.module.steps=1"            # default: 1; shortcut only, val-time Euler steps
  # "detector.enhancer.module.timesteps=15"       # default: 15; diffusion only

  ## --- wc module internals (configs/detector/wc/*.yaml) ---
  "detector.wc.module.codebook_dim=4096"        # default: 4096

  ## --- top-level (configs/config.yaml) ---
  # "seed=42"                             # default: 42
  # "eval.enabled=true"                   # default: true; KITTI AP eval on validation, false = inference-only
  # "eval.label_dir=/path/to/KITTI/object/training/label_2"  # default: ${paths.root_dir}/data/KITTI/object/training/label_2
  # "eval.score_thr=0.4"                  # default: 0.4
  # "eval.gpu=0"                          # default: 0
)

python scripts/eval.py "${OVERRIDES[@]}"
