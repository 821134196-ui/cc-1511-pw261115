"""Worker-local durable contribution records (the pre-commit local log).

Protocol ordering that this module enforces on the worker side:

1. compute the local contribution from the assigned base parameters and the
   verified shard;
2. build a :class:`LocalContributionRecord` with a self-checksum;
3. atomically publish it under ``wal/records/<record_id>.rec.json`` and
   fsync the directory — the contribution is now **fixed** and survives
   process kill / host restart;
4. only then may the worker publish a report toward the coordinator.

The record is the authoritative local evidence used by recovery (reuse the
fixed contribution instead of recomputing) and by the auditor (cross-check
the parameters against the data that actually participated).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .canon import atomic_write_json, digest, read_json, read_jsonl, append_jsonl


RECORD_FORMAT = "pointwise.local-record/v1"


@dataclass(frozen=True)
class LocalContributionRecord:
    record_id: str
    version_id: str
    plan_digest: str
    seq: int
    worker_id: str
    slot_index: int
    shard_id: str
    data_fingerprint: str
    n_samples: int
    base_param_digest: str
    contribution: dict[str, Any]
    contribution_digest: str
    fixed_at: float
    format: str = RECORD_FORMAT
    checksum: str = ""

    def body_for_checksum(self) -> dict[str, Any]:
        d = self.to_dict()
        d.pop("checksum", None)
        return d

    def compute_checksum(self) -> str:
        return digest(self.body_for_checksum())

    def sealed(self) -> "LocalContributionRecord":
        """Return a copy with the checksum filled in."""
        return LocalContributionRecord(
            **{**self.to_dict(), "checksum": digest(self.body_for_checksum())}
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": self.format,
            "record_id": self.record_id,
            "version_id": self.version_id,
            "plan_digest": self.plan_digest,
            "seq": self.seq,
            "worker_id": self.worker_id,
            "slot_index": self.slot_index,
            "shard_id": self.shard_id,
            "data_fingerprint": self.data_fingerprint,
            "n_samples": self.n_samples,
            "base_param_digest": self.base_param_digest,
            "contribution": self.contribution,
            "contribution_digest": self.contribution_digest,
            "fixed_at": self.fixed_at,
            "checksum": self.checksum,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "LocalContributionRecord":
        return cls(
            format=d.get("format", RECORD_FORMAT),
            record_id=d["record_id"],
            version_id=d["version_id"],
            plan_digest=d["plan_digest"],
            seq=int(d["seq"]),
            worker_id=d["worker_id"],
            slot_index=int(d["slot_index"]),
            shard_id=d["shard_id"],
            data_fingerprint=d["data_fingerprint"],
            n_samples=int(d["n_samples"]),
            base_param_digest=d["base_param_digest"],
            contribution=d["contribution"],
            contribution_digest=d["contribution_digest"],
            fixed_at=float(d.get("fixed_at", 0.0)),
            checksum=d.get("checksum", ""),
        )

    def verify_checksum(self) -> bool:
        if not self.checksum:
            return False
        return self.compute_checksum() == self.checksum


def build_record(
    *,
    plan: Any,
    slot: Any,
    contribution: dict[str, Any],
    fixed_at: float | None = None,
) -> LocalContributionRecord:
    """Construct a sealed record for a plan slot (record id from version coords)."""
    from .model import contribution_digest

    rec = LocalContributionRecord(
        record_id=plan.record_id_for(slot),
        version_id=plan.version_id,
        plan_digest=plan.plan_digest,
        seq=plan.seq,
        worker_id=slot.worker_id,
        slot_index=slot.slot_index,
        shard_id=slot.shard_id,
        data_fingerprint=slot.data_fingerprint,
        n_samples=slot.n_samples,
        base_param_digest=plan.base_param_digest,
        contribution=contribution,
        contribution_digest=contribution_digest(contribution),
        fixed_at=time.time() if fixed_at is None else fixed_at,
    )
    return rec.sealed()


@dataclass
class ScannedRecord:
    record: LocalContributionRecord | None
    path: Path
    valid: bool
    errors: list[str]


class LocalRecordStore:
    """Per-worker directory holding WAL records, acks and local events."""

    def __init__(self, worker_dir: str | Path):
        self.root = Path(worker_dir)
        self.records_dir = self.root / "wal" / "records"
        self.acks_dir = self.root / "wal" / "acks"
        self.invalid_dir = self.root / "wal" / "invalid"
        self.events_path = self.root / "wal" / "events.jsonl"
        self.incarnation_path = self.root / "incarnation"
        self.records_dir.mkdir(parents=True, exist_ok=True)
        self.acks_dir.mkdir(parents=True, exist_ok=True)
        self.invalid_dir.mkdir(parents=True, exist_ok=True)

    # ---- incarnation / lifecycle -------------------------------------
    def read_incarnation(self) -> int:
        if not self.incarnation_path.exists():
            return 1
        return int(read_json(self.incarnation_path)["incarnation"])

    def write_incarnation(self, incarnation: int) -> None:
        atomic_write_json(self.incarnation_path, {"incarnation": incarnation})

    def log_event(self, event: dict[str, Any]) -> None:
        append_jsonl(self.events_path, event)

    def read_events(self) -> list[dict[str, Any]]:
        return read_jsonl(self.events_path)

    # ---- fixed records -------------------------------------------------
    def record_path(self, record_id: str) -> Path:
        return self.records_dir / f"{record_id}.rec.json"

    def write_fixed(self, record: LocalContributionRecord) -> Path:
        """Durably publish the fixed record.  This is the pre-commit barrier."""
        if not record.verify_checksum():
            raise ValueError("refusing to persist record with bad checksum")
        path = self.record_path(record.record_id)
        atomic_write_json(path, record.to_dict())
        return path

    def exists(self, record_id: str) -> bool:
        return self.record_path(record_id).exists()

    def load(self, record_id: str) -> LocalContributionRecord:
        return LocalContributionRecord.from_dict(read_json(self.record_path(record_id)))

    def scan(self) -> list[ScannedRecord]:
        out: list[ScannedRecord] = []
        for path in sorted(self.records_dir.glob("*.rec.json")):
            errors: list[str] = []
            rec: LocalContributionRecord | None = None
            try:
                rec = LocalContributionRecord.from_dict(read_json(path))
                if not rec.verify_checksum():
                    errors.append("checksum mismatch (record file torn/tampered)")
                if rec.contribution_digest != digest(
                    {
                        "sum_grad": [float(v) for v in rec.contribution["sum_grad"]],
                        "n_samples": int(rec.contribution["n_samples"]),
                    }
                ):
                    errors.append("contribution digest mismatch")
            except Exception as exc:  # noqa: BLE001 - scan must report, not raise
                errors.append(f"unreadable record: {exc!r}")
            out.append(ScannedRecord(record=rec, path=path, valid=not errors, errors=errors))
        return out

    def find_for_version_slot(
        self, version_id: str, worker_id: str, slot_index: int
    ) -> ScannedRecord | None:
        candidates = [
            s
            for s in self.scan()
            if s.record is not None
            and s.record.version_id == version_id
            and s.record.worker_id == worker_id
            and s.record.slot_index == slot_index
        ]
        if not candidates:
            return None
        # Deterministic identity means at most one logical record; prefer a
        # valid one, then newest fixed_at.
        valid = [c for c in candidates if c.valid]
        pool = valid or candidates
        return sorted(pool, key=lambda c: c.record.fixed_at)[-1]

    def quarantine(self, scanned: ScannedRecord, reason: str) -> Path:
        dest = self.invalid_dir / scanned.path.name
        atomic_write_json(
            dest,
            {
                "quarantined_from": str(scanned.path),
                "reason": reason,
                "errors": scanned.errors,
                "record": scanned.record.to_dict() if scanned.record else None,
            },
        )
        return dest

    # ---- acknowledgements ----------------------------------------------
    def ack_path(self, record_id: str) -> Path:
        return self.acks_dir / f"{record_id}.ack.json"

    def mark_acked(self, record_id: str, receipt: dict[str, Any]) -> Path:
        doc = {
            "record_id": record_id,
            "receipt_digest": digest(receipt),
            "receipt": receipt,
            "acked_at": time.time(),
        }
        return atomic_write_json(self.ack_path(record_id), doc)

    def is_acked(self, record_id: str) -> bool:
        return self.ack_path(record_id).exists()

    def acked_ids(self) -> set[str]:
        return {p.name[: -len(".ack.json")] for p in self.acks_dir.glob("*.ack.json")}

    def pending_records(self) -> list[ScannedRecord]:
        acked = self.acked_ids()
        return [s for s in self.scan() if s.record is not None and s.record.record_id not in acked]
