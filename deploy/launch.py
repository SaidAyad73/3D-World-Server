"""Optional Quick Tunnel launcher. Run from the repository root."""

import os
import re
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import httpx
from dotenv import load_dotenv


@contextmanager
def running(args, **kwargs):
    """Launch a subprocess and ensure it is terminated and reaped when exiting the context.

    Args:
        args: Command sequence passed to ``subprocess.Popen``.
        **kwargs: Additional keyword arguments forwarded to ``subprocess.Popen``.

    Yields:
        Active ``subprocess.Popen`` handle.
    """
    process = subprocess.Popen(args, **kwargs)
    try:
        yield process
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait()


def wait_ready(url, process, seconds):
    """Poll the authenticated ``/health`` endpoint until it returns a version or the deadline expires.

    Args:
        url: Base HTTP(S) URL of the server or tunnel.
        process: Associated subprocess handle checked for early exit.
        seconds: Timeout in seconds for both polling and individual requests.

    Raises:
        RuntimeError: If ``process`` exits before the health check succeeds.
        TimeoutError: If the endpoint does not become ready within ``seconds``.
    """
    deadline = time.monotonic() + seconds
    headers = {"Authorization": "Bearer " + os.environ["SESSION_TOKEN"]}
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"Process stopped during launch: {process.returncode}")
        try:
            response = httpx.get(url + "/health", headers=headers, timeout=seconds)
            response.raise_for_status()
            if response.json()["version"]:
                return
        except httpx.HTTPError as error:
            print("Waiting for health check:", error, flush=True)
        time.sleep(1)
    raise TimeoutError(f"Service unavailable at {url}")


def launch():
    """Start the loopback server and a Cloudflare Quick Tunnel, waiting for health checks on both.

    Raises:
        ValueError: If ``HOST`` is not ``"127.0.0.1"``.
        TimeoutError: If no Quick Tunnel URL appears in the log before timeout.
        RuntimeError: If either subprocess exits unexpectedly.
    """
    load_dotenv(Path.cwd() / ".env")
    seconds = float(os.environ["LAUNCH_TIMEOUT_SECONDS"])
    host = os.environ["HOST"]
    if host != "127.0.0.1":
        raise ValueError("Tunnel launcher requires IPv4 loopback binding")
    origin = f"http://{host}:{int(os.environ['PORT'])}"
    with (
        running([sys.executable, "main.py"]) as server,
        tempfile.TemporaryDirectory() as tmp,
    ):
        wait_ready(origin, server, seconds)
        path = Path(tmp) / "tunnel.log"
        with (
            path.open("wb") as output,
            running(
                ["cloudflared", "tunnel", "--url", origin],
                stderr=subprocess.STDOUT,
                stdout=output,
            ) as tunnel,
        ):
            deadline = time.monotonic() + seconds
            while time.monotonic() < deadline:
                log = path.read_text(errors="replace")
                match = re.search(r"https://[a-z0-9-]+[.]trycloudflare[.]com\b", log)
                if match:
                    break
                if tunnel.poll() is not None:
                    raise RuntimeError(log)
                time.sleep(1)
            else:
                raise TimeoutError("No Quick Tunnel URL: " + log)
            url = match.group()
            wait_ready(url, tunnel, seconds)
            print("Client server URL", url, flush=True)
            while server.poll() is None and tunnel.poll() is None:
                time.sleep(1)
            raise RuntimeError(
                f"Session ended. Server={server.poll()}, tunnel={tunnel.poll()}"
            )


if __name__ == "__main__":
    launch()
