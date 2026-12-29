#!/usr/bin/env bash
# Run inside the dedicated upstream Python 3.11 / CUDA 12.1 Linux environment.
set -euo pipefail
: "${SAM3D_SOURCE:?Set the absolute path to the trusted SAM 3D checkout}"
: "${CUDA_HOME:?Set the CUDA toolkit path for PyTorch3D and gsplat}"
: "${MAX_JOBS:?Set the number of parallel CUDA build jobs}"
: "${TORCH_CUDA_ARCH_LIST:?Set the target GPU architecture}"
# Conda stores the CUDA runtime headers under targets, which the host
# compiler does not search automatically when gsplat builds its extension.
cuda_targets_include="$CUDA_HOME/targets/x86_64-linux/include"
if [[ -f "$cuda_targets_include/cuda_runtime_api.h" ]]; then
  export CPLUS_INCLUDE_PATH="$cuda_targets_include${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}"
fi
cd "$SAM3D_SOURCE"
python -c 'import sys; assert sys.version_info[:2] == (3, 11), "Worker requires Python 3.11"'
if [[ $(git rev-parse HEAD) != f91db411c50efee93d8db7aeb323885650f6f722 ]]; then
  echo "Unexpected SAM 3D revision. Use the checkout in MODEL_SETUP.md." >&2
  exit 1
fi
pip_install() {
  python -m pip install --disable-pip-version-check "$@"
}
pip_install numpy==1.26.4 ninja setuptools==75.8.0 wheel packaging iopath
pip_install --extra-index-url https://download.pytorch.org/whl/cu121 \
  torch==2.5.1+cu121 torchvision==0.20.1+cu121 xformers==0.0.28.post3
if [[ -n ${PYTORCH3D_WHEEL:-} ]]; then
  : "${PYTORCH3D_WHEEL_SHA256:?Set the SHA-256 of the trusted wheel}"
  if [[ "$PYTORCH3D_WHEEL" != /* || ! -f "$PYTORCH3D_WHEEL" ]]; then
    echo "PYTORCH3D_WHEEL must be an absolute path to a local wheel." >&2
    exit 1
  fi
  python - "$PYTORCH3D_WHEEL" "$PYTORCH3D_WHEEL_SHA256" <<'PYTHON'
import hashlib
import sys

with open(sys.argv[1], "rb") as file:
    actual = hashlib.file_digest(file, "sha256").hexdigest()
if actual != sys.argv[2].lower():
    raise SystemExit("PyTorch3D wheel SHA-256 does not match")
PYTHON
  pip_install --no-deps "$PYTORCH3D_WHEEL"
elif ! python -c 'import importlib.util as u, sys; sys.exit(u.find_spec("pytorch3d") is None)'; then
  FORCE_CUDA=1 pip_install --no-build-isolation -r requirements.p3d.txt
fi
pip_install 'numpy<2' astor==0.8.1 easydict==1.13 einops-exts==0.0.4 \
  hydra-core==1.3.2 igraph==0.11.8 lightning==2.3.3 loguru==0.7.2 \
  open3d==0.18.0 opencv-python==4.9.0.80 optree==0.14.1 \
  pymeshfix==0.17.0 spconv-cu121==2.3.8 timm==0.9.16 xatlas==0.0.9 \
  seaborn==0.13.2 'plyfile<1.1.3' trimesh pyvista plotly imageio safetensors \
  'huggingface_hub<1' 'torchmetrics<1.6' 'setuptools<76' 'pillow>=11' \
  'kaolin==0.17.0' -f https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.5.1_cu121.html
# Compile the pinned gsplat extension during setup so inference can use its cache.
BUILD_NO_CUDA=1 pip_install --no-build-isolation "$(grep '^gsplat @ ' requirements.inference.txt)"
python -c 'import torch; from gsplat.cuda._backend import _C; assert _C is not None'
# The texture baker uses utils3d, whose CUDA rasterizer imports nvdiffrast.
pip_install --no-build-isolation 'git+https://github.com/NVlabs/nvdiffrast.git@v0.3.3'
python -c 'import torch; from nvdiffrast.torch import RasterizeCudaContext; RasterizeCudaContext()'
# The upstream metapackage also requests training, notebook and demo packages.
# Install just the inference imports above and MoGe's pinned geometry helper.
pip_install --no-deps 'git+https://github.com/EasternJournalist/utils3d.git@3913c65d81e05e47b9f367250cf8c0f7462a0900' \
  "$(grep '^MoGe @ ' requirements.txt)" -e .
python patching/hydra || echo "Warning: upstream patching/hydra failed (stale URL); continuing with stock hydra 1.3.2" >&2
# Upstream inference_pipeline.py forces flash_attn on A100/H100/H200 GPUs.
if ! python -c 'import importlib.util as u, sys; sys.exit(u.find_spec("flash_attn") is None)'; then
  if python -c 'import torch, sys; name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else ""; sys.exit(0 if any(g in name for g in ("A100", "H100", "H200")) else 1)'; then
    pip_install --no-deps --no-build-isolation \
      https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3.post2/flash_attn-2.8.3.post2%2Bcu12torch2.5cxx11abiFALSE-cp311-cp311-linux_x86_64.whl
    python -c 'import flash_attn'
  fi
fi
LIDRA_SKIP_INIT=true python -c 'import torch; from pytorch3d import _C; from sam3d_objects.pipeline.inference_pipeline_pointmap import InferencePipelinePointMap; from sam3d_objects.utils.visualization import SceneVisualizer'
