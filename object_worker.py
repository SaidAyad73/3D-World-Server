"""Run a single reconstruction in an isolated Python environment."""

import logging
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from contracts import ModelResourceError


def external_objects(device, config, budget_mib, python):
    """Bind a trusted interpreter and checkpoint without importing its dependencies."""
    executable = Path(python).expanduser().absolute()
    # Resolving a venv's interpreter symlink would bypass the isolated environment.
    if not executable.is_file():
        raise FileNotFoundError(f"Missing object worker interpreter: {executable}")
    checkpoint = Path(config).resolve(strict=True)

    def reconstruct(image, mask, camera_xyz):
        """Exchange non-pickled arrays privately and release all GPU state on exit."""
        with TemporaryDirectory() as folder:
            root = Path(folder)
            np.savez(root / "inputs.npz", image=image, mask=mask, camera=camera_xyz)
            command = [
                str(executable),
                str(Path(__file__).resolve()),
                folder,
                device,
                str(checkpoint),
                str(budget_mib),
            ]
            env = os.environ.copy()
            for key in (
                "PYTHONHOME",
                "PYTHONPATH",
                "OPENAI_API_KEY",
                "SESSION_TOKEN",
                "HF_TOKEN",
            ):
                env.pop(key, None)
            env["PATH"] = str(executable.parent) + os.pathsep + env["PATH"]
            if cuda_home := env.get("CUDA_HOME"):
                headers = Path(cuda_home) / "targets/x86_64-linux/include"
                if (headers / "cuda_runtime_api.h").is_file():
                    existing = env.get("CPLUS_INCLUDE_PATH")
                    env["CPLUS_INCLUDE_PATH"] = (
                        str(headers) + os.pathsep + existing
                        if existing
                        else str(headers)
                    )
            env["PYTHONNOUSERSITE"] = "1"
            result = subprocess.run(command, env=env, check=False)
            if result.returncode:
                diagnostics = root / "memory-error.txt"
                if diagnostics.is_file():
                    raise ModelResourceError(diagnostics.read_text(encoding="utf8"))
                # Full traceback goes to the server's stderr, never a public response.
                raise RuntimeError(
                    f"Object worker exited with status {result.returncode}. "
                    "See worker stderr for the failing stage and memory diagnostics."
                )
            data = (root / "mesh.glb").read_bytes()
            if not data.startswith(b"glTF") or int.from_bytes(
                data[8:12], "little"
            ) != len(data):
                raise ValueError("Object worker produced an invalid or incomplete GLB")
            return data

    return reconstruct


def main(folder, device, config, budget_mib):
    """Load the heavy adapter only in the worker process."""
    from sam3d import _object_pipeline

    root = Path(folder)
    try:
        reconstruct = _object_pipeline(device, config, int(budget_mib))
        with np.load(root / "inputs.npz", allow_pickle=False) as data:
            mesh = reconstruct(data["image"], data["mask"], data["camera"])
    except ModelResourceError as exc:
        (root / "memory-error.txt").write_text(str(exc), encoding="utf8")
        raise
    (root / "mesh.glb").write_bytes(mesh)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    main(*sys.argv[1:])
