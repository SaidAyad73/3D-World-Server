"""Cross-device server launcher: installs dependencies, sets up models, and starts the server."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import os
import shutil
import signal
import subprocess
import sys
import urllib.request
from pathlib import Path

from dotenv import dotenv_values

SERVER_DIR = Path(__file__).resolve().parent
SAM3D_REPO_URL = "https://github.com/facebookresearch/sam-3d-objects.git"
SAM3D_PINNED_REV = "f91db411c50efee93d8db7aeb323885650f6f722"
VGGT_SPEC = "vggt @ git+https://github.com/facebookresearch/vggt.git@a288dd0f14786c93483e45524328726ab7b1b4ce"
PYTORCH3D_WHEEL_URL = (
    "https://github.com/MiroPsota/torch_packages_builder/releases/download/"
    "pytorch3d-0.7.8/pytorch3d-0.7.8%2Bpt2.5.1cu121-cp311-cp311-linux_x86_64.whl"
)


def install_requirements(python: str, requirements: Path) -> None:
    """Install Python packages listed in ``requirements`` into ``python``.

    Args:
        python: Path to the target Python interpreter executable.
        requirements: Path to the ``requirements.txt`` file to install.

    Raises:
        FileNotFoundError: If ``requirements`` does not exist.
        subprocess.CalledProcessError: If ``pip install`` exits with a non-zero status.
    """
    if not requirements.is_file():
        raise FileNotFoundError(f"Requirements file not found: {requirements}")
    subprocess.run([python, "-m", "pip", "install", "-q", "-r", str(requirements)], cwd=SERVER_DIR, check=True)


def ensure_geometry_and_segmentation(python: str) -> None:
    """Install the pinned VGGT package and its runtime dependencies if missing.

    Args:
        python: Path to the target Python interpreter executable.

    Raises:
        subprocess.CalledProcessError: If either ``pip install`` command fails.
    """
    if importlib.util.find_spec("vggt") is not None:
        return
    subprocess.run([python, "-m", "pip", "install", "-q", "--no-deps", VGGT_SPEC], check=True)
    subprocess.run(
        [python, "-m", "pip", "install", "-q", "einops", "safetensors", "huggingface-hub", "iopath", "transformers"],
        check=True,
    )


def ensure_sam3d_worker(python: str, env: dict[str, str]) -> None:
    """Ensure the isolated Python 3.11 SAM 3D worker venv and checkpoint exist on Linux CUDA hosts.

    Downloads the pinned Hugging Face model snapshot in parallel (``max_workers=8``)
    when ``OBJECT_MODEL_CONFIG`` is not yet present on disk.

    Args:
        python: Path to the host Python interpreter executable.
        env: Environment mapping supplying ``OBJECT_MODEL_CONFIG``, ``SAM3D_SOURCE``,
            ``OBJECT_MODEL_DIR``, ``OBJECT_PYTHON``, and optional wheel/token settings.

    Raises:
        RuntimeError: If the PyTorch3D wheel SHA-256 mismatches, ``HF_TOKEN`` is missing
            when downloading weights, or the downloaded snapshot lacks ``OBJECT_MODEL_CONFIG``.
        subprocess.CalledProcessError: If git, uv, pip, nvidia-smi, or worker setup fails.
    """
    if sys.platform != "linux" or not shutil.which("nvidia-smi"):
        return
    config_raw = env.get("OBJECT_MODEL_CONFIG", "").strip()
    source_raw = env.get("SAM3D_SOURCE", "").strip()
    model_dir_raw = env.get("OBJECT_MODEL_DIR", "").strip()
    worker_py_raw = env.get("OBJECT_PYTHON", "").strip()
    model_id = env.get("OBJECT_MODEL_ID", "facebook/sam-3d-objects").strip()

    if not config_raw or not worker_py_raw or not source_raw or not model_dir_raw:
        return

    config_path = Path(config_raw)
    source_path = Path(source_raw)
    model_dir = Path(model_dir_raw)
    worker_py = Path(worker_py_raw)
    venv_dir = worker_py.parent.parent

    if not source_path.is_dir():
        subprocess.run(["git", "clone", SAM3D_REPO_URL, str(source_path)], check=True)
        subprocess.run(["git", "-C", str(source_path), "checkout", SAM3D_PINNED_REV], check=True)

    worker_ready = (
        worker_py.is_file()
        and subprocess.run(
            [str(worker_py), "-c", "from sam3d_objects.pipeline.inference_pipeline_pointmap import InferencePipelinePointMap"],
            env={**env, "LIDRA_SKIP_INIT": "true"},
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ).returncode == 0
    )
    if not worker_ready:
        if not shutil.which("uv"):
            subprocess.run([python, "-m", "pip", "install", "-q", "uv"], check=True)
        if not worker_py.is_file():
            subprocess.run(["uv", "venv", "--seed", "--python", "3.11", str(venv_dir)], check=True)
        cuda_arch = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"], text=True
        ).splitlines()[0].strip()
        worker_env = {
            **env,
            "PATH": f"{worker_py.parent}:{env.get('PATH', '')}",
            "VIRTUAL_ENV": str(venv_dir),
            "SAM3D_SOURCE": str(source_path),
            "CUDA_HOME": env.get("CUDA_HOME") or "/usr/local/cuda",
            "MAX_JOBS": str(max(2, min(4, os.cpu_count() or 2))),
            "TORCH_CUDA_ARCH_LIST": cuda_arch,
            "LIDRA_SKIP_INIT": "true",
        }
        if not worker_env.get("PYTORCH3D_WHEEL"):
            wheel_url = env.get("PYTORCH3D_WHEEL_URL", PYTORCH3D_WHEEL_URL).strip()
            wheel_dir = venv_dir.parent / "sam3d_wheels"
            wheel_dir.mkdir(parents=True, exist_ok=True)
            wheel_name = wheel_url.rsplit("/", 1)[-1].replace("%2B", "+")
            wheel_path = wheel_dir / wheel_name
            if not wheel_path.is_file():
                urllib.request.urlretrieve(wheel_url, str(wheel_path))
            with wheel_path.open("rb") as fh:
                actual_sha = hashlib.file_digest(fh, "sha256").hexdigest()
            expected_sha = env.get("PYTORCH3D_WHEEL_SHA256", "").strip().lower()
            if expected_sha and actual_sha != expected_sha:
                raise RuntimeError(f"PyTorch3D wheel SHA-256 mismatch: {actual_sha} != {expected_sha}")
            worker_env["PYTORCH3D_WHEEL"] = str(wheel_path)
            worker_env["PYTORCH3D_WHEEL_SHA256"] = actual_sha
        subprocess.run(["bash", str(SERVER_DIR / "deploy" / "setup_worker.sh")], env=worker_env, check=True)

    if not config_path.is_file():
        token = env.get("HF_TOKEN", "").strip().strip("'\"")
        if not token:
            raise RuntimeError(f"Set HF_TOKEN to download {model_id} into {model_dir}")
        from huggingface_hub import snapshot_download

        model_dir.mkdir(parents=True, exist_ok=True)
        snapshot_download(repo_id=model_id, local_dir=str(model_dir), token=token, max_workers=8)
        if not config_path.is_file():
            raise RuntimeError(f"Downloaded {model_id} lacks {config_path}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI flags for skipping dependency installation or specifying a custom ``.env`` file.

    Args:
        argv: Optional list of CLI argument strings; defaults to ``sys.argv[1:]``.

    Returns:
        Parsed ``argparse.Namespace`` with ``skip_install`` and ``env_file`` attributes.
    """
    parser = argparse.ArgumentParser(description="Install server dependencies, set up models, and start the server.")
    parser.add_argument("--skip-install", action="store_true", help="Skip pip/model setup before starting main.py.")
    parser.add_argument("--env-file", type=Path, default=None, help="Optional .env file to load before starting.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Load environment configuration, optionally install dependencies/models, and run ``main.py``.

    Args:
        argv: Optional list of CLI argument strings forwarded to :func:`parse_args`.

    Returns:
        Exit status code returned by the ``main.py`` child process.

    Raises:
        FileNotFoundError: If ``server/main.py`` does not exist.
    """
    args = parse_args(argv)
    python = sys.executable

    env = os.environ.copy()
    env_file = args.env_file.expanduser().resolve() if args.env_file else SERVER_DIR / ".env"
    if env_file.is_file():
        for key, value in dotenv_values(env_file).items():
            if value is not None:
                env.setdefault(key, value)

    if not args.skip_install:
        install_requirements(python, SERVER_DIR / "requirements.txt")
        ensure_geometry_and_segmentation(python)
        ensure_sam3d_worker(python, env)

    entry = SERVER_DIR / "main.py"
    if not entry.is_file():
        raise FileNotFoundError(f"Server entry point not found: {entry}")

    process = subprocess.Popen([python, str(entry)], cwd=SERVER_DIR, env=env)

    def _forward_stop(_signum, _frame):
        if process.poll() is None:
            process.terminate()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _forward_stop)
        except (ValueError, OSError):
            pass

    try:
        return process.wait()
    except KeyboardInterrupt:
        if process.poll() is None:
            process.terminate()
            try:
                return process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                return process.wait()
        return process.returncode or 0


if __name__ == "__main__":
    raise SystemExit(main())
