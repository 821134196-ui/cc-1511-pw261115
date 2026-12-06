"""Durable, verifiable parameter snapshots.

A snapshot is written *after* a version's commit is durable.  The parameter
payload is written first and the manifest last (the manifest rename is the
snapshot publish point).  Verification recomputes the parameter digest from
the payload and cross-checks the referenced commit.  Recovery prefers the
newest verified snapshot at the selected restart version, but the commit
chain remains the source of truth.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .canon import append_jsonl, atomic_write_json, digest, read_json, read_jsonl
from .coordinator import CommitRecord, Coordinator
from .store import Layout


@dataclass
class SnapshotHandle:
    snapshot_id: str
    path: Path
    manifest: dict[str, Any]

    @property
    def seq(self) -> int:
        return int(self.manifest["seq"])

    @property
    def param_digest(self) -> str:
        return self.manifest["param_digest"]

    @property
    def version_id(self) -> str:
        return self.manifest["version_id"]


class SnapshotManager:
    def __init__(self, layout: Layout):
        self.layout = layout

    def take(
        self,
        commit: CommitRecord,
        params: list[float],
        *,
        model_schema: str,
        reason: str = "after_commit",
    ) -> SnapshotHandle:
        snap_id = f"snap-{commit.seq:06d}-{commit.param_digest.split(':', 1)[1][:12]}"
        snap_dir = self.layout.snapshots_dir / snap_id
        snap_dir.mkdir(parents=True, exist_ok=True)
        params_doc = {
            "seq": commit.seq,
            "version_id": commit.version_id,
            "digest": commit.param_digest,
            "params": [float(v) for v in params],
        }
        params_path = snap_dir / "params.json"
        atomic_write_json(params_path, params_doc)
        manifest = {
            "snapshot_id": snap_id,
            "seq": commit.seq,
            "version_id": commit.version_id,
            "plan_digest": commit.plan_digest,
            "commit_checksum": commit.commit_checksum,
            "commit_file": commit.params_file and str(
                self.layout.commit_path(commit.seq, commit.version_id).relative_to(self.layout.root)
            ),
            "param_digest": commit.param_digest,
            "params_file": "params.json",
            "model_schema": model_schema,
            "reason": reason,
            "taken_at": time.time(),
            "params_checksum": digest({"params": [float(v) for v in params]}),
        }
        # Manifest last: its atomic rename publishes the snapshot.
        atomic_write_json(snap_dir / "manifest.json", manifest)
        append_jsonl(
            self.layout.snapshot_log,
            {
                "snapshot_id": snap_id,
                "seq": commit.seq,
                "version_id": commit.version_id,
                "param_digest": commit.param_digest,
                "path": str(snap_dir.relative_to(self.layout.root)),
                "taken_at": manifest["taken_at"],
            },
        )
        return SnapshotHandle(snap_id, snap_dir, manifest)

    def list_handles(self) -> list[SnapshotHandle]:
        out: list[SnapshotHandle] = []
        for manifest_path in sorted(self.layout.snapshots_dir.glob("snap-*/manifest.json")):
            try:
                manifest = read_json(manifest_path)
                out.append(
                    SnapshotHandle(manifest["snapshot_id"], manifest_path.parent, manifest)
                )
            except Exception:  # noqa: BLE001 - ignore partial/garbage dirs
                continue
        return sorted(out, key=lambda h: h.seq)

    def verify(self, handle: SnapshotHandle, coordinator: Coordinator | None = None) -> dict[str, Any]:
        errors: list[str] = []
        params_doc = read_json(handle.path / handle.manifest["params_file"])
        params = [float(v) for v in params_doc["params"]]
        recomputed = digest({"params": params})
        if recomputed != handle.param_digest:
            errors.append(
                f"params digest mismatch: manifest {handle.param_digest} vs recomputed {recomputed}"
            )
        if params_doc.get("digest") != handle.param_digest:
            errors.append("params file digest field mismatch")
        if handle.manifest.get("params_checksum") != recomputed:
            errors.append("params_checksum mismatch")
        if coordinator is not None:
            try:
                commit = coordinator.load_commit(handle.seq)
                if commit.commit_checksum != handle.manifest["commit_checksum"]:
                    errors.append("referenced commit checksum mismatch")
                if commit.param_digest != handle.param_digest:
                    errors.append("snapshot/commit param digest divergence")
            except Exception as exc:  # noqa: BLE001
                errors.append(f"referenced commit unreadable: {exc!r}")
        return {"snapshot_id": handle.snapshot_id, "seq": handle.seq, "ok": not errors, "errors": errors}

    def latest_verified(self, coordinator: Coordinator | None = None) -> SnapshotHandle | None:
        for handle in reversed(self.list_handles()):
            result = self.verify(handle, coordinator)
            if result["ok"]:
                return handle
        return None

    def snapshot_log_entries(self) -> list[dict[str, Any]]:
        return read_jsonl(self.layout.snapshot_log)
