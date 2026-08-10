#!/bin/bash
# Run training with Hydra overrides. Meant to be run from an already-active
# Apptainer shell (conda env activated, cwd = my_implementation) — this script
# does NOT enter the container itself, see submit_train.sh for that.
#
# Every override below is a `group.key=value` path into configs/ (see
# scripts/train.py -> @hydra.main(config_path="configs", config_name="config")).
# Uncomment/edit whatever you need; leave the rest commented as a reference of
# every knob that exists. Composition choices (which yaml a group resolves to)
# use `group/subgroup=name` with no dot; leaf values use `group.key=value`.
# Every trailing comment states the value that applies if the line stays commented out.

export PYTHONPATH="$(pwd)/src"
export PYTHONUNBUFFERED=1
export WANDB_MODE=offline

OVERRIDES=(
  ## --- component composition (configs/detector/{wc,enhancer,teacher}/*.yaml) ---
  # "detector/wc=pretrained"              # wc warm-started + trainable (default)
  "detector/wc=pretrained_frozen"       # wc warm-started, frozen; ckr skipped
  # "detector/wc=scratch"                 # wc random init, trainable
  # "detector/wc=none"                    # no wc slot, only legal with enhancer=none
  "detector/enhancer=shortcut"          # flow-matching enhancer, main experiment (default)
  # "detector/enhancer=diffusion"         # legacy 15-step diffusion enhancer
  # "detector/enhancer=none"              # raw neck features, no enhancer
  # "detector/teacher=diffusion"          # frozen distillation teacher (default)
  # "detector/teacher=none"               # no teacher, no distill loss

  ## --- trainer (configs/trainer/default.yaml) ---
  "trainer.devices=2"                     # default: 1
  "trainer.max_epochs=200"                 # default: 120
  # "trainer.accelerator=gpu"             # default: gpu
  # "trainer.precision=32"                # default: 32 (or 16-mixed / bf16-mixed)
  # "trainer.gradient_clip_val=0.1"       # default: 0.1
  "trainer.check_val_every_n_epoch=10"   # default: 5
  "trainer.fast_dev_run=false"           # default: false; smoke-test: 1 batch train+val then exit
  # "trainer.strategy=ddp_find_unused_parameters_true"   # default: ddp_find_unused_parameters_true

  ## --- data (configs/data/kitti.yaml) ---
  "data.num_workers=8"                    # default: 8
  "data.batch_size=16"                   # default: 8, per-GPU batch size
  # "data.pin_memory=true"                # default: true
  # "data.rgb_shape=[288,1280]"           # default: [288, 1280] (H, W; no spaces inside the list)
  # "data.train_h5=/path/to/train/data.h5"   # default: ${paths.train_dir}/data.h5
  # "data.val_h5=/path/to/val/data.h5"       # default: ${paths.val_dir}/data.h5
  # "data.anchor_mean=/path/to/anchor_mean_Car.npy"  # default: ${paths.train_dir}/anchor_mean_Car.npy
  # "data.anchor_std=/path/to/anchor_std_Car.npy"    # default: ${paths.train_dir}/anchor_std_Car.npy

  ## --- optimizer (configs/optimizer/adam.yaml) ---
  "optimizer.lr=1e-3"                   # default: 1e-4
  # "optimizer.weight_decay=0.1"          # default: 0.0

  ## --- scheduler (configs/scheduler/cosine.yaml) ---
  "scheduler.T_max=200"                 # default: 120; keep in sync with trainer.max_epochs
  # "scheduler.eta_min=5e-6"              # default: 5e-6

  ## --- logger (configs/logger/wandb.yaml) ---
  # "logger=csv"                          # no default group exists yet (only wandb) — swap not currently wired
  # "logger.project=monowad"              # default: monowad
  # "logger.entity=my_wandb_entity"       # default: null
  # "logger.name=wc_frozen_shortcut_"             # default: null -> wandb auto-name
  # "logger.log_model=false"              # default: false

  ## --- loss (configs/loss/default.yaml) ---
  # "loss.weights.cls=1.0"                # default: 1.0
  # "loss.weights.reg=1.0"                # default: 1.0
  # "loss.weights.ckr=1.0"                # default: 1.0
  "loss.weights.wae=0"                # default: 1.0; diffusion enhancer only
  # "loss.weights.flow=1.0"               # default: 1.0; shortcut enhancer only
  "loss.weights.self_consistency=1.0"   # default: 1.0; shortcut enhancer only
  # "loss.weights.distill=1.0"          # default: 1.0; teacher only
  # "loss.detection_start_epoch=10"       # default: 20; cls/reg forced to 0 before this epoch
  "loss.detection_ramp_epochs=10"        # default: 5; linear ramp-in length after that

  ## --- detector / network_cfg (configs/detector/monowad.yaml) ---
  # "detector.network_cfg.head_input=student"   # default: student (or teacher)
  # "detector.network_cfg.mono_backbone.pretrained=false"  # default: false; pull ImageNet DLA weights
  # "detector.network_cfg.backbone_neck.ckpt=/path/to/backbone_neck.pth"    # default: ${paths.ckpt_dir}/backbone_neck.pth
  # "detector.network_cfg.detection_stack.ckpt=/path/to/detection_stack.pth"  # default: ${paths.ckpt_dir}/detection_stack.pth
  "detector.network_cfg.detection_stack.freeze=false"     # default: true
  # "detector.network_cfg.head_load.ckpt=/path/to/head.pth"   # default: ${paths.ckpt_dir}/head.pth
  "detector.network_cfg.head_load.freeze=false"           # default: true
  # "detector.network_cfg.head.anchors_cfg.sizes=[24]"                # default: [24]
  # "detector.network_cfg.head.anchors_cfg.ratios=[0.5,1.0,2.0]"      # default: [0.5, 1.0, 2.0]
  # "detector.network_cfg.head.loss_cfg.fg_iou_threshold=0.5"         # default: 0.5
  # "detector.network_cfg.head.loss_cfg.bg_iou_threshold=0.4"         # default: 0.4
  # "detector.network_cfg.head.loss_cfg.focal_loss_gamma=2.0"         # default: 2.0
  # "detector.network_cfg.head.test_cfg.score_thr=0.75"               # default: 0.75
  # "detector.network_cfg.head.test_cfg.nms_iou_thr=0.4"              # default: 0.4
  # "detector.network_cfg.head.test_cfg.post_optimization=false"      # default: false

  ## --- enhancer module internals (configs/detector/enhancer/{shortcut,diffusion}.yaml) ---
  "detector.enhancer.freeze=false"              # default: false
  "detector.enhancer.module.max_steps=64"       # default: 16; shortcut only, self-consistency grid (power of two)
  # "detector.enhancer.module.flow_ratio=0.75"    # default: 0.75; shortcut only, grounding vs consistency split, post-warmup
  # "detector.enhancer.module.flow_ratio_warmup_start=1.0"    # default: 1.0; shortcut only, flow_ratio at epoch 0
  "detector.enhancer.module.flow_ratio_warmup_epochs=10"     # default: 5; shortcut only, anneal length; 0 disables
  # "detector.enhancer.module.steps=1"            # default: 1; shortcut only, val-time Euler steps
  "detector.enhancer.module.train_steps=64"      # default: 1; shortcut only, differentiable rollout depth
  # "detector.enhancer.module.timesteps=15"       # default: 15; diffusion only

  ## --- wc module internals (configs/detector/wc/*.yaml) ---
  # "detector.wc.freeze=false"                    # default: false (pretrained); true for pretrained_frozen
  "detector.wc.module.codebook_dim=4096"        # default: 4096

  ## --- top-level (configs/config.yaml) ---
  # "seed=42"                             # default: 42
  # "eval.enabled=true"                   # default: true; KITTI AP eval on validation, false = inference-only
  # "eval.label_dir=/path/to/KITTI/object/training/label_2"  # default: ${paths.root_dir}/data/KITTI/object/training/label_2
  # "eval.score_thr=0.4"                  # default: 0.4
  # "eval.gpu=0"                          # default: 0
)

python scripts/train.py "${OVERRIDES[@]}"


