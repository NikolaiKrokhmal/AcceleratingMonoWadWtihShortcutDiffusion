# CLAUDE.md — `my_implementation`

## Dev environment

There is no single local Python env for this package — which one applies depends on where
you're working:

- **Laptop:** Docker container `ai_ev`, launched via `./run.sh` (from `my_implementation/`).
  Mounts this directory as `/workspace`, sets `PYTHONPATH=/workspace/src`, runs Jupyter Lab on
  `:8888`. One-off commands against an already-running container use
  `docker exec -w /workspace/my_implementation -e PYTHONPATH=/workspace/my_implementation/src ai_ev <cmd>`.
  Requires `--shm-size=8g` (already in `run.sh`) — Docker's default 64 MB `/dev/shm` kills
  DataLoader workers (`num_workers>0`) with no traceback otherwise.
- **Remote (uni HPC):** Apptainer container (not Docker — HPC has no Docker daemon).
  SIF image: `/truenas/sif_images/pytorch_cuda12.6_ngc_conda_vscode.sif`.
  Conda env: `/truenas/home/nikolaik/conda_envs/ai_ev` (bound into the container at `/conda_envs`).
  Workspace bound at `/workspace`. `PYTHONPATH=/workspace/my_implementation/src` (same as laptop —
  no pip-install). `WANDB_MODE=offline` required (compute nodes have no internet).
  Use `run_hpc.sh` to launch training. To get an interactive GPU node first:
  ```
  srun --partition=shared_a5000 --gres=gpu:2 --cpus-per-task=16 --mem=64G --time=04:00:00 --pty bash
  ```
  `/dev/shm` is shared from the host by default in Apptainer — no size flag needed.

Either way, the `monowad` package is not pip-installed in the container (setuptools too old
for PEP 660 editable installs there); `src` goes on `PYTHONPATH` instead. See
`dev_logs/initial_reimplementation_details.md` for full training-invocation examples.

## Dev docs

Domain glossary and architectural decisions for this reimplementation live under
`dev_logs/`, not the repo-root default locations:

- `dev_logs/CONTEXT.md` — domain language (terms, relationships)
- `dev_logs/docs/adr/` — architecture decision records

When running a `/grill-with-docs` session on this package, read/write docs there instead of
`./CONTEXT.md` / `./docs/adr/`.

## KITTI AP validation

See `dev_logs/reinplementation_plan.md` → "KITTI AP validation" for the eval flow
(`monowad/eval/`, `rotate_iou.py`'s CUDA-only-at-import kernels, `_remap_2d`, etc.).