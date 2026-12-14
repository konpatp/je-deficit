"""Write files without replacing existing ones."""

from __future__ import annotations

import json
import os
import socket
import tempfile
import time
from collections.abc import Callable
from pathlib import Path


def write_new(destination: str | Path, write: Callable[[Path], None], *, suffix: str = "") -> Path:
    """Write through `write(temporary)` and publish the result only if `destination` is absent.

    The temporary file sits beside the destination, so publishing is a hard link in the
    same directory, which fails rather than replacing a file that already exists.
    """
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(
        dir=destination.parent, prefix=f".{destination.name}.", suffix=suffix
    )
    os.close(handle)
    temporary = Path(name)
    try:
        write(temporary)
        handle = os.open(temporary, os.O_RDONLY)
        try:
            os.fsync(handle)  # on disk before it is published
        finally:
            os.close(handle)
        os.link(temporary, destination)
    finally:
        temporary.unlink()
    return destination


def claim(path: str | Path, stale_after: float) -> bool:
    """Create `path` exclusively, or take over a claim older than `stale_after` seconds.

    Workers in any number of jobs share work through such files on a shared file system: a
    worker computes an item only after claiming it. A claim records its owner.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    owner = {
        "job": os.environ.get("SLURM_JOB_ID"),
        "host": socket.gethostname(),
        "pid": os.getpid(),
        "time": time.time(),
    }
    try:
        handle = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        try:
            age = time.time() - path.stat().st_mtime
        except FileNotFoundError:
            return False
        if age < stale_after:
            return False
        path.write_text(json.dumps(owner))  # a lapsed claim; at worst two workers duplicate
        return True
    with os.fdopen(handle, "w") as stream:
        stream.write(json.dumps(owner))
    return True
