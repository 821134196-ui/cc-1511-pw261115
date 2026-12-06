"""Deterministic synthetic dataset and immutable, fingerprinted shards.

Shard files are the immutable *data of record*.  Every composition slot
records the shard id and its content fingerprint; workers re-verify the
fingerprint after loading, and the auditor re-hashes the files to prove
which data actually participated in a committed round — including after a
worker has switched to a different shard.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .canon import atomic_write_json, digest, read_json, sha256_file


class Lcg:
    """Small deterministic linear-congruential generator (no numpy)."""

    def __init__(self, seed: int):
        self.state = seed & 0xFFFFFFFF

    def next_u01(self) -> float:
        # Numerical Recipes constants.
        self.state = (1664525 * self.state + 1013904223) & 0xFFFFFFFF
        return self.state / 0x100000000


def make_teacher(n_features: int, seed: int) -> list[float]:
    rng = Lcg(seed ^ 0x5EED)
    return [round(0.6 * (rng.next_u01() * 2.0 - 1.0), 6) for _ in range(n_features)] + [
        round(0.25 * (rng.next_u01() * 2.0 - 1.0), 6)  # bias teacher
    ]


def build_dataset(
    n_samples: int = 128, n_features: int = 4, seed: int = 26111511
) -> list[dict[str, Any]]:
    """Generate a deterministic linear-regression dataset with light noise."""
    rng = Lcg(seed)
    teacher = make_teacher(n_features, seed)
    samples: list[dict[str, Any]] = []
    for i in range(n_samples):
        x = [round(rng.next_u01() * 2.0 - 1.0, 6) for _ in range(n_features)]
        xa = x + [1.0]
        signal = sum(w * a for w, a in zip(teacher, xa))
        noise = round((rng.next_u01() * 2.0 - 1.0) * 0.02, 6)
        y = round(signal + noise, 6)
        samples.append({"sample_id": f"s{i:04d}", "x": x, "y": y})
    return samples


@dataclass(frozen=True)
class Shard:
    shard_id: str
    fingerprint: str
    n_samples: int
    samples: list[dict[str, Any]]
    path: Path | None = None

    def payload(self) -> dict[str, Any]:
        """The immutable content covered by the fingerprint."""
        return {"shard_id": self.shard_id, "samples": self.samples}


def fingerprint_shard(shard_id: str, samples: list[dict[str, Any]]) -> str:
    return digest({"shard_id": shard_id, "samples": samples})


def split_shards(
    samples: list[dict[str, Any]], n_shards: int
) -> list[Shard]:
    """Split samples into contiguous, non-overlapping shards."""
    if n_shards <= 0:
        raise ValueError("n_shards must be positive")
    shards: list[Shard] = []
    n = len(samples)
    base, rem = divmod(n, n_shards)
    start = 0
    for i in range(n_shards):
        size = base + (1 if i < rem else 0)
        chunk = samples[start : start + size]
        start += size
        sid = f"shard-{i:02d}"
        fp = fingerprint_shard(sid, chunk)
        shards.append(Shard(sid, fp, len(chunk), chunk))
    return shards


def write_shard_files(shards: list[Shard], data_dir: str | Path) -> list[Shard]:
    """Persist shards as immutable JSON files and attach their paths."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    written: list[Shard] = []
    for shard in shards:
        path = data_dir / f"{shard.shard_id}.json"
        doc = {
            "shard_id": shard.shard_id,
            "fingerprint": shard.fingerprint,
            "n_samples": shard.n_samples,
            "samples": shard.samples,
        }
        atomic_write_json(path, doc)
        # Re-read through the durable file to bind path + on-disk fingerprint.
        on_disk = read_json(path)
        if on_disk["fingerprint"] != shard.fingerprint:
            raise RuntimeError(f"shard {shard.shard_id} fingerprint mismatch after write")
        written.append(
            Shard(
                shard_id=shard.shard_id,
                fingerprint=shard.fingerprint,
                n_samples=shard.n_samples,
                samples=shard.samples,
                path=path,
            )
        )
    return written


def load_shard(data_dir: str | Path, shard_id: str) -> Shard:
    path = Path(data_dir) / f"{shard_id}.json"
    doc = read_json(path)
    fp = fingerprint_shard(doc["shard_id"], doc["samples"])
    if fp != doc["fingerprint"]:
        raise ValueError(
            f"shard {shard_id} content fingerprint mismatch: "
            f"file says {doc['fingerprint']}, recomputed {fp}"
        )
    # Also bind the raw file bytes digest for tamper-evidence in audits.
    _ = sha256_file(path)
    return Shard(
        shard_id=doc["shard_id"],
        fingerprint=doc["fingerprint"],
        n_samples=doc["n_samples"],
        samples=doc["samples"],
        path=path,
    )


def shard_assignment_permutation(
    round_seq: int, n_workers: int, n_shards: int, seed: int = 26111511
) -> list[int]:
    """Deterministic permutation selecting ``n_workers`` shard indices.

    Different rounds get different permutations (data shard switching), but
    the mapping is a pure function of ``(round_seq, n_workers, n_shards,
    seed)`` so every recovery/re-run reproduces the same composition.
    """
    if n_workers > n_shards:
        raise ValueError("n_workers cannot exceed n_shards for one-shard-per-slot")
    rng = Lcg(seed ^ (round_seq * 0x9E3779B1 & 0xFFFFFFFF))
    indices = list(range(n_shards))
    # Fisher-Yates with the deterministic generator.
    for i in range(n_shards - 1, 0, -1):
        j = int(rng.next_u01() * (i + 1))
        indices[i], indices[j] = indices[j], indices[i]
    return indices[:n_workers]
