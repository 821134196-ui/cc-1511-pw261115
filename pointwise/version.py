"""Training-version identity and the immutable reduction composition.

A *training version* is not just a round number.  It is the binding key for
three decisions that must never drift apart:

1. **Parameter commit** — a commit under version ``v`` is only valid when its
   parent digest equals ``base_param_digest`` (the exact committed parameter
   vector this round computed from).
2. **Reduction composition** — the ordered :class:`Slot` tuple names exactly
   which worker contributes which shard, with the shard content fingerprint
   and sample weight.  The reduced vector is composed only from those slots.
3. **Restart selection** — recovery chooses the newest verified commit /
   snapshot whose chain and schema are compatible, then builds the next
   version with that parameter digest as its base.

Every record, report, receipt, commit, snapshot and GC decision carries
``version_id`` and ``plan_digest``.  A late report for an old version is
routed by that key and can never be folded into a new version's reduction.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .canon import digest

GENESIS_SEQ = 0
GENESIS_VERSION_ID = "genesis"


@dataclass(frozen=True)
class Slot:
    """One position in a round's reduction composition."""

    slot_index: int
    worker_id: str
    shard_id: str
    data_fingerprint: str
    n_samples: int
    weight: int  # sample-count weight used by the sample-weighted reduction

    def body(self) -> dict[str, Any]:
        return {
            "slot_index": self.slot_index,
            "worker_id": self.worker_id,
            "shard_id": self.shard_id,
            "data_fingerprint": self.data_fingerprint,
            "n_samples": self.n_samples,
            "weight": self.weight,
        }


@dataclass(frozen=True)
class VersionedPlan:
    """The immutable specification of one training round/version."""

    seq: int
    epoch: int
    model_schema: str
    base_param_digest: str
    lr: float
    reduce_op: str
    slots: tuple[Slot, ...]
    created_note: str = ""

    def body(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "epoch": self.epoch,
            "model_schema": self.model_schema,
            "base_param_digest": self.base_param_digest,
            "lr": self.lr,
            "reduce_op": self.reduce_op,
            "slots": [s.body() for s in self.slots],
            "created_note": self.created_note,
        }

    @property
    def plan_digest(self) -> str:
        return digest(self.body())

    @property
    def short_digest(self) -> str:
        return self.plan_digest.split(":", 1)[1][:12]

    @property
    def version_id(self) -> str:
        return f"r{self.seq:04d}-{self.short_digest}"

    def slot_for_worker(self, worker_id: str) -> Slot | None:
        for s in self.slots:
            if s.worker_id == worker_id:
                return s
        return None

    def slot_by_record_key(self, worker_id: str, slot_index: int) -> Slot | None:
        for s in self.slots:
            if s.worker_id == worker_id and s.slot_index == slot_index:
                return s
        return None

    def expected_record_ids(self) -> dict[str, str]:
        """Deterministic record id for every composition slot."""
        out: dict[str, str] = {}
        for s in self.slots:
            out[self.record_id_for(s)] = s.worker_id
        return out

    def record_id_for(self, slot: Slot) -> str:
        """Stable identity of the fixed contribution for a slot/version.

        It depends only on version binding coordinates — not on process
        incarnation or delivery attempt — so a recompute after a crash
        produces the same record id and replay is idempotent.
        """
        return "rec-" + digest(
            {
                "version_id": self.version_id,
                "plan_digest": self.plan_digest,
                "slot_index": slot.slot_index,
                "worker_id": slot.worker_id,
                "shard_id": slot.shard_id,
                "data_fingerprint": slot.data_fingerprint,
                "base_param_digest": self.base_param_digest,
            }
        ).split(":", 1)[1][:16]

    def to_dict(self) -> dict[str, Any]:
        d = self.body()
        d["plan_digest"] = self.plan_digest
        d["version_id"] = self.version_id
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "VersionedPlan":
        slots = tuple(
            Slot(
                slot_index=s["slot_index"],
                worker_id=s["worker_id"],
                shard_id=s["shard_id"],
                data_fingerprint=s["data_fingerprint"],
                n_samples=s["n_samples"],
                weight=s["weight"],
            )
            for s in sorted(d["slots"], key=lambda x: x["slot_index"])
        )
        return cls(
            seq=int(d["seq"]),
            epoch=int(d.get("epoch", 0)),
            model_schema=d["model_schema"],
            base_param_digest=d["base_param_digest"],
            lr=float(d["lr"]),
            reduce_op=d["reduce_op"],
            slots=slots,
            created_note=d.get("created_note", ""),
        )


@dataclass(frozen=True)
class TrainingVersion:
    """Convenience handle pairing a version id with its immutable plan."""

    plan: VersionedPlan

    @property
    def version_id(self) -> str:
        return self.plan.version_id

    @property
    def seq(self) -> int:
        return self.plan.seq

    @property
    def plan_digest(self) -> str:
        return self.plan.plan_digest


def build_plan(
    *,
    seq: int,
    base_param_digest: str,
    model_schema: str,
    worker_ids: list[str],
    shards: list[Any],
    lr: float,
    epoch: int = 0,
    reduce_op: str = "sample_weighted_mean_sgd",
    created_note: str = "",
) -> VersionedPlan:
    """Build a composition from ordered ``(worker, shard)`` pairings.

    ``worker_ids`` and ``shards`` must be aligned by slot index.
    """
    if len(worker_ids) != len(shards):
        raise ValueError("worker/shard pairing length mismatch")
    slots: list[Slot] = []
    for i, (wid, shard) in enumerate(zip(worker_ids, shards)):
        slots.append(
            Slot(
                slot_index=i,
                worker_id=wid,
                shard_id=shard.shard_id,
                data_fingerprint=shard.fingerprint,
                n_samples=shard.n_samples,
                weight=shard.n_samples,
            )
        )
    return VersionedPlan(
        seq=seq,
        epoch=epoch,
        model_schema=model_schema,
        base_param_digest=base_param_digest,
        lr=lr,
        reduce_op=reduce_op,
        slots=tuple(slots),
        created_note=created_note,
    )
