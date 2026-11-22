"""Thin helpers for the containerised steps.

Three parts of the agent shell out to docker — the coverage replay, corpus
minimization, and handing root-owned AFL output back to the host — and all of
them were assembling the same `docker run --rm -v ... -e ...` argv by hand.
This centralises the argv building so a change to how containers are launched
(a runtime flag, a different engine) happens in one place.

Nothing here knows what is being run: the image, mounts and command all come
from the caller.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Iterable, Mapping, Sequence


class DockerError(RuntimeError):
    pass


def _mount_args(volumes: Mapping[str, str] | Iterable[tuple[str, str]]) -> list[str]:
    """Build -v arguments from {host_path: container_spec}.

    The container spec may carry mount options, e.g. "/cmin_in:ro".
    """
    items = volumes.items() if isinstance(volumes, Mapping) else volumes
    args: list[str] = []
    for host, container in items:
        args += ["-v", f"{Path(host).resolve()}:{container}"]
    return args


def _env_args(env: Mapping[str, str] | None) -> list[str]:
    if not env:
        return []
    args: list[str] = []
    for key, value in env.items():
        args += ["-e", f"{key}={value}"]
    return args


def run(image: str, command: Sequence[str],
        *,
        volumes: Mapping[str, str] | Iterable[tuple[str, str]] = (),
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
        check: bool = False) -> subprocess.CompletedProcess:
    """Run `command` in `image` and return the completed process.

    `command` is passed through verbatim, so a caller wanting a shell pipeline
    passes ["bash", "-c", "..."] explicitly.
    """
    argv = (["docker", "run", "--rm"]
            + _env_args(env)
            + _mount_args(volumes)
            + [image]
            + list(command))
    proc = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
    if check and proc.returncode != 0:
        tail = ((proc.stdout or "")[-500:] + (proc.stderr or "")[-500:])
        raise DockerError(f"docker run failed (rc={proc.returncode}): {tail}")
    return proc


def chown_to_host(path: str | Path, image: str,
                  timeout: float = 180) -> bool:
    """Give a container-root-owned directory back to the invoking user.

    AFL and afl-cmin run as root inside the container and create their output
    trees mode 0700, which the host user then cannot read. Returns True when
    the chown ran, False when the path does not exist or docker failed (never
    raises: callers treat this as best-effort hygiene).
    """
    target = Path(path)
    if not target.exists():
        return False
    try:
        proc = run(image,
                   ["chown", "-R", f"{os.getuid()}:{os.getgid()}", "/fix"],
                   volumes={str(target): "/fix"},
                   timeout=timeout)
    except (subprocess.SubprocessError, OSError):
        return False
    return proc.returncode == 0


def chown_command(container_path: str = "/work") -> str:
    """A shell fragment that chowns `container_path` back to the host user.

    For the case where the chown must happen inside the SAME container as the
    work itself (the output dir is created root-owned and read immediately
    afterwards, so a second container would race).
    """
    return f"chown -R {os.getuid()}:{os.getgid()} {container_path} 2>/dev/null"
