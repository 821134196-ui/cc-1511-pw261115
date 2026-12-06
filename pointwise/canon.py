"""Canonical serialization, content digests and durability primitives.

All identities in the protocol (training versions, records, commits,
receipts, snapshots) are derived from canonical JSON so that two processes
on the same machine — or a restarted process reading a file — compute the
same digest for the same logical object.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any


def canonical_json(obj: Any) -> bytes:
    """Deterministic JSON encoding: sorted keys, no whitespace, UTF-8."""
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def digest(obj: Any) -> str:
    """``sha256:``-prefixed digest of :func:`canonical_json`."""
    return "sha256:" + hashlib.sha256(canonical_json(obj)).hexdigest()


def sha256_file(path: str | os.PathLike[str]) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


def fsync_dir(path: str | os.PathLike[str]) -> None:
    """Durably persist directory entry changes (rename/create/unlink)."""
    flags = os.O_RDONLY
    if hasattr(os, "O_DIRECTORY"):
        flags |= os.O_DIRECTORY
    fd = os.open(str(path), flags)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_write_bytes(path: str | os.PathLike[str], data: bytes, *, fsync: bool = True) -> Path:
    """Write ``data`` to ``path`` atomically via temp file + fsync + rename.

    The rename is the publish point: readers either see the old complete
    file or the new complete file, never a torn write.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            if fsync:
                os.fsync(f.fileno())
        os.replace(tmp, path)
        if fsync:
            fsync_dir(path.parent)
    except BaseException:
        try:
            tmp.unlink()
        except FileNotFoundError:
            pass
        raise
    return path


def atomic_write_json(path: str | os.PathLike[str], obj: Any, *, fsync: bool = True) -> Path:
    """Atomically write a JSON object in canonical form."""
    return atomic_write_bytes(path, canonical_json(obj) + b"\n", fsync=fsync)


def read_json(path: str | os.PathLike[str]) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def append_jsonl(path: str | os.PathLike[str], obj: Any, *, fsync: bool = True) -> None:
    """Append one canonical JSON line to a log, fsyncing the file.

    Concurrent appends from multiple processes are serialized by the kernel
    for small writes in O_APPEND mode; each event is one line.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = canonical_json(obj) + b"\n"
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        os.write(fd, line)
        if fsync:
            os.fsync(fd)
    finally:
        os.close(fd)


def read_jsonl(path: str | os.PathLike[str]) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def stable_float_list(values: list[float], ndigits: int = 12) -> list[float]:
    """Round floats for stable pretty storage; digests use raw lists instead."""
    return [round(float(v), ndigits) for v in values]
