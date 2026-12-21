#!/usr/bin/env bash
# Run in the activated upstream SAM 3D Objects environment.
set -euo pipefail
: "${SAM3D_SOURCE:?Set the absolute path to the trusted upstream checkout}"
: "${OBJECT_MODEL_ID:?Set the Hugging Face repository for the object checkpoint}"
: "${OBJECT_MODEL_DIR:?Set a private absolute checkpoint directory}"
: "${HF_TOKEN:?Supply a read token from server secrets}"
requirements="$(cd "$(dirname "$0")" && pwd)/models.txt"
(
  cd "$SAM3D_SOURCE"
  export PIP_EXTRA_INDEX_URL="https://pypi.ngc.nvidia.com https://download.pytorch.org/whl/cu121"
  python -m pip install -e '.[dev]'
  python -m pip install -e '.[p3d]'
  export PIP_FIND_LINKS="https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.5.1_cu121.html"
  python -m pip install -e '.[inference]'
  ./patching/hydra
)
python -m pip install --no-build-isolation -r "$requirements"
hf download "$OBJECT_MODEL_ID" --local-dir "$OBJECT_MODEL_DIR" --max-workers 1
test -s "$OBJECT_MODEL_DIR/checkpoints/pipeline.yaml" || {
  echo 'Downloaded snapshot lacks checkpoints/pipeline.yaml' >&2
  exit 1
}
