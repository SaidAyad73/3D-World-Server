"""Persistent isolated Python 3.11 worker for SAM 3D Objects reconstruction."""

import atexit
import hashlib
import json
import logging
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from contracts import ModelResourceError

_LOG = logging.getLogger(__name__)


def _sanitized_env(executable: Path) -> dict[str, str]:
    """Copy the current environment with parent Python paths and secrets removed.

    Args:
        executable: Path to the isolated worker Python interpreter whose parent
            directory is prepended to ``PATH``.

    Returns:
        Sanitized environment dictionary with ``PYTHONNOUSERSITE=1``.
    """
    env = os.environ.copy()
    for key in ("PYTHONHOME", "PYTHONPATH", "OPENAI_API_KEY", "SESSION_TOKEN", "HF_TOKEN"):
        env.pop(key, None)
    env["PATH"] = str(executable.parent) + os.pathsep + env.get("PATH", "")
    env["PYTHONNOUSERSITE"] = "1"
    return env


def _frame_digest(image: np.ndarray, camera_xyz: np.ndarray) -> str:
    """Compute a SHA-256 digest of an image and its camera XYZ array for cache reuse.

    Args:
        image: RGB frame array.
        camera_xyz: Camera-space XYZ point map array.

    Returns:
        Hexadecimal SHA-256 digest string covering shapes, dtypes, and raw bytes.
    """
    h = hashlib.sha256(repr((image.shape, str(image.dtype), camera_xyz.shape, str(camera_xyz.dtype))).encode())
    h.update(np.ascontiguousarray(image).tobytes())
    h.update(np.ascontiguousarray(camera_xyz).tobytes())
    return h.hexdigest()


class PersistentObjectWorker:
    """Warm isolated child process reusing loaded weights and per-frame XYZ maps.

    Attributes:
        executable: Path to the isolated Python interpreter.
        device: Compute device identifier passed to the worker.
        checkpoint: Path to the SAM 3D Hydra config file.
        budget_mib: CUDA VRAM budget in MiB.
        texture_mode: Texture export mode (``"baked"`` or ``"vertex"``).
        layout_postprocess: Whether layout postprocessing is enabled in the worker.
    """

    def __init__(self, executable: Path, device: str, checkpoint: Path, budget_mib: int, texture_mode: str = "baked", layout_postprocess: bool = False):
        """Configure the persistent worker and register an ``atexit`` shutdown hook.

        Args:
            executable: Path to the isolated Python interpreter.
            device: Compute device string passed to ``--serve``.
            checkpoint: Path to the SAM 3D configuration file.
            budget_mib: CUDA VRAM budget in MiB.
            texture_mode: Texture mode (``"baked"`` or ``"vertex"``).
            layout_postprocess: Whether to enable SAM 3D layout postprocessing.
        """
        self.executable, self.device, self.checkpoint = executable, device, checkpoint
        self.budget_mib, self.texture_mode, self.layout_postprocess = int(budget_mib), texture_mode, bool(layout_postprocess)
        self._lock = threading.Lock()
        self._process: subprocess.Popen[str] | None = None
        self._cached_digest: str | None = None
        self._closed = False
        atexit.register(self.close)

    def _start(self):
        """Spawn the isolated worker subprocess and wait for its JSON readiness banner.

        Raises:
            RuntimeError: If the worker exits before emitting a banner or reports ``ready=False``.
        """
        cmd = [
            str(self.executable), str(Path(__file__).resolve()), "--serve",
            self.device, str(self.checkpoint), str(self.budget_mib),
            self.texture_mode, "true" if self.layout_postprocess else "false",
        ]
        self._process = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf8", bufsize=1, env=_sanitized_env(self.executable))
        self._cached_digest = None
        line = self._process.stdout.readline()
        if not line:
            code = self._process.wait()
            self._process = None
            raise RuntimeError(f"Persistent object worker failed during startup with status {code}")
        banner = json.loads(line)
        if not banner.get("ready"):
            self._terminate()
            raise RuntimeError(banner.get("message") or "Object worker failed startup")
        _LOG.info("Persistent object worker ready (cold_load=%.2fs)", banner.get("cold_load_s", 0.0))

    def _terminate(self):
        """Send shutdown over stdin, wait up to 10 seconds, force-kill if needed, and close pipes."""
        proc, self._process, self._cached_digest = self._process, None, None
        if proc is None:
            return
        try:
            if proc.poll() is None and proc.stdin is not None:
                proc.stdin.write(json.dumps({"op": "shutdown"}) + "\n")
                proc.stdin.flush()
                proc.wait(timeout=10)
        except Exception:
            proc.kill()
            proc.wait()
        finally:
            for s in (proc.stdin, proc.stdout):
                if s is not None:
                    try:
                        s.close()
                    except Exception:
                        pass

    def close(self):
        """Gracefully shut down the child worker process if it is running."""
        with self._lock:
            self._closed = True
            self._terminate()

    def __call__(self, image, mask, camera_xyz) -> bytes:
        """Reconstruct a masked object into GLB bytes, reusing cached per-frame arrays when unchanged.

        Args:
            image: RGB frame as an ``H x W x 3`` ``np.ndarray``.
            mask: Boolean segmentation mask matching ``image.shape[:2]``.
            camera_xyz: OpenCV camera-space XYZ point map matching ``image.shape``.

        Returns:
            Validated raw GLB binary bytes.

        Raises:
            ModelResourceError: If the worker reports a CUDA resource/OOM failure.
            ValueError: If the worker reports invalid input or returns an invalid/incomplete GLB.
            RuntimeError: If the worker exits unexpectedly or reports another execution error.
        """
        with self._lock:
            self._closed = False
            if self._process is None or self._process.poll() is not None:
                self._process = None
                self._start()
            assert self._process is not None and self._process.stdin is not None and self._process.stdout is not None
            digest = _frame_digest(image, camera_xyz)
            reuse = digest == self._cached_digest
            with TemporaryDirectory() as folder:
                root = Path(folder)
                np.save(root / "mask.npy", np.asarray(mask, dtype=bool), allow_pickle=False)
                if not reuse:
                    np.save(root / "image.npy", np.asarray(image), allow_pickle=False)
                    np.save(root / "camera.npy", np.asarray(camera_xyz, dtype=np.float32), allow_pickle=False)
                self._process.stdin.write(json.dumps({"op": "reconstruct", "dir": folder, "reuse_frame": reuse, "frame_digest": digest}) + "\n")
                self._process.stdin.flush()
                reply_line = self._process.stdout.readline()
                if not reply_line:
                    code = self._process.wait()
                    self._process = self._cached_digest = None
                    raise RuntimeError(f"Object worker exited unexpectedly with status {code}. See worker stderr for diagnostics.")
                reply = json.loads(reply_line)
                if not reply.get("ok"):
                    if not reuse and reply.get("frame_cached"):
                        self._cached_digest = digest
                    msg, kind = reply.get("message", "Object reconstruction failed"), reply.get("kind")
                    raise ModelResourceError(msg) if kind == "resource" else ValueError(msg) if kind == "value" else RuntimeError(msg)
                self._cached_digest = digest
                data = (root / "mesh.glb").read_bytes()
                if not data.startswith(b"glTF") or int.from_bytes(data[8:12], "little") != len(data):
                    raise ValueError("Object worker produced an invalid or incomplete GLB")
                return data


def external_objects(device, config, budget_mib, python, texture_mode="baked", layout_postprocess=False):
    """Validate interpreter and config paths and return a persistent isolated object worker.

    Args:
        device: Compute device string passed to the worker.
        config: Path to the SAM 3D configuration file.
        budget_mib: CUDA memory budget in MiB.
        python: Path to the isolated Python interpreter executable.
        texture_mode: Texture export mode (``"baked"`` or ``"vertex"``).
        layout_postprocess: Whether to enable SAM 3D layout postprocessing.

    Returns:
        Configured :class:`PersistentObjectWorker` instance.

    Raises:
        FileNotFoundError: If ``python`` or ``config`` does not exist.
    """
    executable = Path(python).expanduser().absolute()
    if not executable.is_file():
        raise FileNotFoundError(f"Missing object worker interpreter: {executable}")
    return PersistentObjectWorker(executable, device, Path(config).resolve(strict=True), budget_mib, texture_mode, layout_postprocess)


def _serve(device, config, budget_mib, texture_mode, layout_postprocess):
    """Run the JSON-lines stdin/stdout server loop inside the isolated SAM 3D worker process.

    Redirects normal stdout to stderr so protocol messages written to the duplicated
    stdout descriptor remain unambiguous.

    Args:
        device: Compute device identifier string.
        config: Path to the SAM 3D configuration file.
        budget_mib: CUDA VRAM budget in MiB (string or int).
        texture_mode: Texture export mode (``"baked"`` or ``"vertex"``).
        layout_postprocess: String flag (``"true"`` enables layout postprocessing).
    """
    if cuda_home := os.environ.get("CUDA_HOME"):
        headers = Path(cuda_home) / "targets/x86_64-linux/include"
        if (headers / "cuda_runtime_api.h").is_file():
            cur = os.environ.get("CPLUS_INCLUDE_PATH")
            os.environ["CPLUS_INCLUDE_PATH"] = f"{headers}{os.pathsep}{cur}" if cur else str(headers)
    protocol_out = os.fdopen(os.dup(1), "w", encoding="utf8", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    send = lambda payload: (protocol_out.write(json.dumps(payload) + "\n"), protocol_out.flush())

    from sam3d import _object_pipeline

    try:
        t0 = time.monotonic()
        reconstruct = _object_pipeline(device, config, int(budget_mib), texture_mode=texture_mode, layout_postprocess=(layout_postprocess == "true"))
        send({"ready": True, "cold_load_s": round(time.monotonic() - t0, 3)})
    except Exception as exc:
        _LOG.exception("Persistent object worker startup failed")
        send({"ready": False, "message": str(exc)})
        return

    cached_digest = cached_image = cached_camera = None
    for raw in sys.stdin:
        if not (raw := raw.strip()):
            continue
        req = json.loads(raw)
        if req.get("op") == "shutdown":
            send({"ok": True})
            break
        if req.get("op") != "reconstruct":
            send({"ok": False, "kind": "value", "message": f"Unknown op: {req.get('op')}"})
            continue
        root, digest, reuse = Path(req["dir"]), req.get("frame_digest"), bool(req.get("reuse_frame"))
        try:
            if not reuse:
                cached_image = np.load(root / "image.npy", allow_pickle=False)
                cached_camera = np.load(root / "camera.npy", allow_pickle=False)
                cached_digest = digest
            elif digest != cached_digest or cached_image is None or cached_camera is None:
                raise ValueError("Worker frame cache mismatch")
            t0 = time.monotonic()
            (root / "mesh.glb").write_bytes(reconstruct(cached_image, np.load(root / "mask.npy", allow_pickle=False), cached_camera))
            send({"ok": True, "elapsed_s": round(time.monotonic() - t0, 3)})
        except Exception as exc:
            kind = "resource" if isinstance(exc, ModelResourceError) else "value" if isinstance(exc, ValueError) else "error"
            if kind == "error":
                _LOG.exception("Object worker failed on mask")
            msg = str(exc) if kind != "error" else f"{type(exc).__name__}: {exc}"
            send({"ok": False, "kind": kind, "message": msg, "frame_cached": cached_digest == digest})


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if len(sys.argv) < 7 or sys.argv[1] != "--serve":
        raise SystemExit("Usage: object_worker.py --serve <device> <config> <budget_mib> <texture_mode> <layout_postprocess>")
    _serve(*sys.argv[2:])
