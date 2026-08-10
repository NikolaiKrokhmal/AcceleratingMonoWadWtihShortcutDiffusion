# Environment Fixes — HPC conda env `ai_ev`

## 2026-07-04

### Broken PyTorch installation

**Symptom:** `AttributeError: module 'torch._C' has no attribute '_OutOfMemoryError'` on any torch import.

**Cause:** A previous interrupted pip install/uninstall left a corrupt `-orch` dist-info directory, causing the compiled C extension and Python wrapper files to be mismatched. Visible via `WARNING: Ignoring invalid distribution -orch`.

**Fix:** Force-reinstalled torch for CUDA 12.6:
```bash
pip uninstall torch torchvision -y
rm -rf /conda_envs/ai_ev/lib/python3.10/site-packages/*orch* /conda_envs/ai_ev/lib/python3.10/site-packages/-orch*
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
```
Installed: `torch==2.12.1+cu126`, `torchvision==0.27.1+cu126`.

Note: `pyproject.toml` still pins `torch==2.0.1` / `torchvision==0.15.2` — these are stale exact pins and should be updated.

---

### cv2 fails to import on compute nodes

**Symptom:** `ImportError: libX11.so.6: cannot open shared object file: No such file or directory` when importing `cv2`.

**Cause:** `opencv-python` (GUI build) requires X11 display libraries, which are absent on headless HPC compute nodes.

**Fix:** Use the headless build. `opencv-python-headless` was already present in the env (4.13.0.92). Updated `pyproject.toml` to declare `opencv-python-headless` instead of `opencv-python` to prevent the GUI build from being pulled in again.
