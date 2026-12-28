"""Cross-device server launcher: installs requirements and starts the server."""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
from pathlib import Path

SERVER_DIR = Path(__file__).resolve().parent


def install_requirements(python: str, requirements: Path) -> None:
    """Install server Python dependencies from requirements.txt."""
    if not requirements.is_file():
        raise FileNotFoundError(f"Requirements file not found: {requirements}")
    subprocess.run(
        [python, "-m", "pip", "install", "-r", str(requirements)],
        cwd=SERVER_DIR,
        check=True,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Install server requirements and start the 3D World server."
    )
    parser.add_argument(
        "--skip-install",
        action="store_true",
        help="Skip installing requirements.txt before starting the server.",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=None,
        help="Optional path to a .env file to load before starting main.py.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    python = sys.executable

    if not args.skip_install:
        install_requirements(python, SERVER_DIR / "requirements.txt")

    env = os.environ.copy()
    if args.env_file is not None:
        env_path = args.env_file.expanduser().resolve()
        if not env_path.is_file():
            raise FileNotFoundError(f"Environment file not found: {env_path}")
        from dotenv import dotenv_values

        for key, value in dotenv_values(env_path).items():
            if value is not None:
                env.setdefault(key, value)

    entry = SERVER_DIR / "main.py"
    if not entry.is_file():
        raise FileNotFoundError(f"Server entry point not found: {entry}")

    process = subprocess.Popen([python, str(entry)], cwd=SERVER_DIR, env=env)

    def _forward_stop(signum, _frame):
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
