#!/bin/bash
#SBATCH --job-name=monowad_train
#SBATCH --partition=shared_a5000
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

SIF=/truenas/sif_images/pytorch_cuda12.6_ngc_conda_vscode.sif
CONDA_ENVS=/truenas/home/nikolaik/conda_envs
WORKSPACE=/truenas/home/nikolaik/ShortcutMonoWAD

apptainer exec --nv \
    --bind "$CONDA_ENVS":/conda_envs \
    --bind "$WORKSPACE":/workspace \
    "$SIF" \
    bash -lc "
      source /opt/conda/etc/profile.d/conda.sh
      conda activate /conda_envs/ai_ev
      cd /workspace/my_implementation
      ./train_in_apptainer.sh
    "
