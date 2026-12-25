"""Run reconstructions in a single persistent isolated Python environment."""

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
    """Strip parent interpreter paths and server secrets from child environment."""
    env = os.environ.copy()
    for key in (
        "PYTHONHOME",
        "PYTHONPATH",
        "OPENAI_API_KEY",
        "SESSION_TOKEN",
        "HF_TOKEN",
    ):
        env.pop(key, None)
    env["PATH"] = str(executable.parent) + os.pathsep + env.get("PATH", "")
    env["PYTHONNOUSERSITE"] = "1"
    return env


def _frame_digest(image: np.ndarray, camera_xyz: np.ndarray) -> str:
    """Fingerprint an aligned RGB + camera XYZ frame for worker-side caching."""
    h = hashlib.sha256()
    h.update(repr((image.shape, str(image.dtype), camera_xyz.shape, str(camera_xyz.dtype))).encode())
    h.update(np.ascontiguousarray(image).tobytes())
    h.update(np.ascontiguousarray(camera_xyz).tobytes())
    return h.hexdigest()


class PersistentObjectWorker:
    """Warm isolated child process reusing loaded weights and per-frame XYZ maps."""

    def __init__(
        self,
        executable: Path,
        device: str,
        checkpoint: Path,
        budget_mib: int,
        texture_mode: str = "baked",
        layout_postprocess: bool = False,
    ):
        self.executable = executable
        self.device = device
        self.checkpoint = checkpoint
        self.budget_mib = int(budget_mib)
        self.texture_mode = texture_mode
        self.layout_postprocess = bool(layout_postprocess)
        self._lock = threading.Lock()
        self._process: subprocess.Popen[str] | None = None
        self._cached_digest: str | None = None
        self._closed = False
        atexit.register(self.close)

    def _start(self):
        command = [
            str(self.executable),
            str(Path(__file__).resolve()),
            "--serve",
            self.device,
            str(self.checkpoint),
            str(self.budget_mib),
            self.texture_mode,
            "true" if self.layout_postprocess else "false",
        ]
        self._process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            text=True,
            encoding="utf8",
            bufsize=1,
            env=_sanitized_env(self.executable),
        )
        self._cached_digest = None
        line = self._process.stdout.readline()
        if not line:
            code = self._process.wait()
            self._process = None
            raise RuntimeError(
                f"Persistent object worker failed during startup with status {code}"
            )
        banner = json.loads(line)
        if not banner.get("ready"):
            self._terminate()
            raise RuntimeError(banner.get("message") or "Object worker failed startup")
        _LOG.info(
            "Persistent object worker ready (cold_load=%.2fs, host_rss=%s MiB)",
            banner.get("cold_load_s", 0.0),
            banner.get("host_rss_mib"),
        )

    def _ensure_started(self):
        if self._closed:
            raise RuntimeError("Object worker has been closed")
        if self._process is None or self._process.poll() is not None:
            self._process = None
            self._start()

    def _terminate(self):
        proc = self._process
        self._process = None
        self._cached_digest = None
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
            for stream in (proc.stdin, proc.stdout):
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass

    def close(self):
        """Shut down the warm worker process and release GPU/host memory."""
        with self._lock:
            self._closed = True
            self._terminate()

    def __call__(self, image, mask, camera_xyz):
        """Reconstruct a single mask inside the warm worker, caching the frame XYZ."""
        with self._lock:
            self._closed = False
            self._ensure_started()
            assert self._process is not None
            assert self._process.stdin is not None and self._process.stdout is not None
            digest = _frame_digest(image, camera_xyz)
            reuse_frame = digest == self._cached_digest
            with TemporaryDirectory() as folder:
                root = Path(folder)
                np.save(root / "mask.npy", np.asarray(mask, dtype=bool), allow_pickle=False)
                if not reuse_frame:
                    np.save(root / "image.npy", np.asarray(image), allow_pickle=False)
                    np.save(
                        root / "camera.npy",
                        np.asarray(camera_xyz, dtype=np.float32),
                        allow_pickle=False,
                    )
                request = {
                    "op": "reconstruct",
                    "dir": folder,
                    "reuse_frame": reuse_frame,
                    "frame_digest": digest,
                }
                self._process.stdin.write(json.dumps(request) + "\n")
                self._process.stdin.flush()
                reply_line = self._process.stdout.readline()
                if not reply_line:
                    code = self._process.wait()
                    self._process = None
                    self._cached_digest = None
                    raise RuntimeError(
                        f"Object worker exited unexpectedly with status {code}. "
                        "See worker stderr for diagnostics."
                    )
                reply = json.loads(reply_line)
                if not reply.get("ok"):
                    kind = reply.get("kind")
                    message = reply.get("message", "Object reconstruction failed")
                    if not reuse_frame and reply.get("frame_cached"):
                        self._cached_digest = digest
                    if kind == "resource":
                        raise ModelResourceError(message)
                    if kind == "value":
                        raise ValueError(message)
                    raise RuntimeError(message)
                self._cached_digest = digest
                data = (root / "mesh.glb").read_bytes()
                if not data.startswith(b"glTF") or int.from_bytes(
                    data[8:12], "little"
                ) != len(data):
                    raise ValueError("Object worker produced an invalid or incomplete GLB")
                return data


def external_objects(
    device,
    config,
    budget_mib,
    python,
    texture_mode="baked",
    layout_postprocess=False,
):
    """Bind a trusted interpreter and checkpoint into a persistent worker."""
    executable = Path(python).expanduser().absolute()
    # Resolving a venv's interpreter symlink would bypass the isolated environment.
    if not executable.is_file():
        raise FileNotFoundError(f"Missing object worker interpreter: {executable}")
    checkpoint = Path(config).resolve(strict=True)
    return PersistentObjectWorker(
        executable=executable,
        device=device,
        checkpoint=checkpoint,
        budget_mib=budget_mib,
        texture_mode=texture_mode,
        layout_postprocess=layout_postprocess,
    )


def _serve(device, config, budget_mib, texture_mode, layout_postprocess):
    """Load the adapter once and serve per-mask requests over dedicated protocol stdout."""
    if cuda_home := os.environ.get("CUDA_HOME"):
        headers = Path(cuda_home) / "targets/x86_64-linux/include"
        if (headers / "cuda_runtime_api.h").is_file():
            existing = os.environ.get("CPLUS_INCLUDE_PATH")
            os.environ["CPLUS_INCLUDE_PATH"] = (
                str(headers) + os.pathsep + existing if existing else str(headers)
            )
    # Redirect fd 1 to stderr so upstream prints never corrupt JSON protocol lines.
    protocol_fd = os.dup(1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    protocol_out = os.fdopen(protocol_fd, "w", encoding="utf8", buffering=1)

    def send(payload):
        protocol_out.write(json.dumps(payload) + "\n")
        protocol_out.flush()

    from sam3d import _host_rss_mib, _object_pipeline

    try:
        started = time.monotonic()
        reconstruct = _object_pipeline(
            device,
            config,
            int(budget_mib),
            texture_mode=texture_mode,
            layout_postprocess=(layout_postprocess == "true"),
        )
        send(
            {
                "ready": True,
                "cold_load_s": round(time.monotonic() - started, 3),
                "host_rss_mib": _host_rss_mib(),
            }
        )
    except Exception as exc:
        logging.getLogger(__name__).exception("Persistent object worker startup failed")
        send({"ready": False, "message": str(exc)})
        return

    cached_digest = None
    cached_image = None
    cached_camera = None

    for raw in sys.stdin:
        raw = raw.strip()
        if not raw:
            continue
        req = json.loads(raw)
        op = req.get("op")
        if op == "shutdown":
            send({"ok": True})
            break
        if op != "reconstruct":
            send({"ok": False, "kind": "value", "message": f"Unknown op: {op}"})
            continue
        root = Path(req["dir"])
        reuse = bool(req.get("reuse_frame"))
        digest = req.get("frame_digest")
        try:
            if not reuse:
                cached_image = np.load(root / "image.npy", allow_pickle=False)
                cached_camera = np.load(root / "camera.npy", allow_pickle=False)
                cached_digest = digest
            elif digest != cached_digest or cached_image is None or cached_camera is None:
                raise ValueError("Worker frame cache mismatch")
            mask = np.load(root / "mask.npy", allow_pickle=False)
            t0 = time.monotonic()
            mesh = reconstruct(cached_image, mask, cached_camera)
            (root / "mesh.glb").write_bytes(mesh)
            send(
                {
                    "ok": True,
                    "elapsed_s": round(time.monotonic() - t0, 3),
                    "host_rss_mib": _host_rss_mib(),
                }
            )
        except ModelResourceError as exc:
            send(
                {
                    "ok": False,
                    "kind": "resource",
                    "message": str(exc),
                    "frame_cached": cached_digest == digest,
                }
            )
        except ValueError as exc:
            send(
                {
                    "ok": False,
                    "kind": "value",
                    "message": str(exc),
                    "frame_cached": cached_digest == digest,
                }
            )
        except Exception as exc:
            logging.getLogger(__name__).exception("Object worker failed on mask")
            send(
                {
                    "ok": False,
                    "kind": "error",
                    "message": f"{type(exc).__name__}: {exc}",
                    "frame_cached": cached_digest == digest,
                }
            )


def main(folder, device, config, budget_mib):
    """Legacy single-shot entrypoint for direct CLI invocation."""
    if cuda_home := os.environ.get("CUDA_HOME"):
        headers = Path(cuda_home) / "targets/x86_64-linux/include"
        if (headers / "cuda_runtime_api.h").is_file():
            existing = os.environ.get("CPLUS_INCLUDE_PATH")
            os.environ["CPLUS_INCLUDE_PATH"] = (
                str(headers) + os.pathsep + existing if existing else str(headers)
            )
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
    if len(sys.argv) >= 2 and sys.argv[1] == "--serve":
        _serve(*sys.argv[2:])
    else:
        main(*sys.argv[1:])
