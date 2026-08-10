#!/bin/bash

SIF=/truenas/sif_images/pytorch_cuda12.6_ngc_conda_vscode.sif
CONDA_ENVS=/truenas/home/nikolaik/conda_envs
WORKSPACE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

apptainer exec --nv \
    --bind "$CONDA_ENVS":/conda_envs \
    --bind "$WORKSPACE":/workspace \
    "$SIF" \
    bash -lc "
      source /opt/conda/etc/profile.d/conda.sh
      conda activate /conda_envs/ai_ev
      cd /workspace
      ./train_in_apptainer.sh
    "