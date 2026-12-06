"""Coordinator: version-bound ingestion, reduction, commit and receipts.

The coordinator is the single serialization point for a training version:

* reports are accepted only when they match the registered
  :class:`~pointwise.version.VersionedPlan` — same version id, plan digest,
  composition slot, shard fingerprint and base parameter digest;
* a round commits exactly once, when every composition slot has a valid
  fixed contribution; the commit record (with the full reduction manifest)
  is the atomic publish point;
* duplicate and late reports (including old-version reports arriving after a
  worker switched shards) are idempotent: they reconcile to the existing commit
  and re-issue the durable receipt instead of creating a second reduction.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .canon import (
    append_jsonl,
    atomic_write_json,
    digest,
    read_json,
    read_jsonl,
)
from .model import contribution_digest, reduce_contributions
from .records import LocalContributionRecord
from .store import Layout
from .version import GENESIS_SEQ, GENESIS_VERSION_ID, VersionedPlan


class ProtocolError(RuntimeError):
    """A report/commit violates the version-bound protocol."""


# Outcome statuses
ACCEPTED = "ACCEPTED"
DUPLICATE = "DUPLICATE"
WAITING = "WAITING"
COMMITTED = "COMMITTED"
ALREADY_COMMITTED = "ALREADY_COMMITTED"
REJECTED = "REJECTED"


@dataclass
class Report:
    """Transport envelope around a fixed local record."""

    record: LocalContributionRecord
    report_id: str = ""
    sent_at: float = 0.0
    attempt: int = 1
    source: str = "worker"

    def to_dict(self) -> dict[str, Any]:
        return {
            "report_id": self.report_id or f"rep-{self.record.record_id}",
            "sent_at": self.sent_at or time.time(),
            "attempt": self.attempt,
            "source": self.source,
            "record": self.record.to_dict(),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Report":
        return cls(
            record=LocalContributionRecord.from_dict(d["record"]),
            report_id=d.get("report_id", ""),
            sent_at=float(d.get("sent_at", 0.0)),
            attempt=int(d.get("attempt", 1)),
            source=d.get("source", "worker"),
        )


@dataclass(frozen=True)
class ContributionRef:
    record_id: str
    worker_id: str
    slot_index: int
    shard_id: str
    data_fingerprint: str
    n_samples: int
    contribution_digest: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_id": self.record_id,
            "worker_id": self.worker_id,
            "slot_index": self.slot_index,
            "shard_id": self.shard_id,
            "data_fingerprint": self.data_fingerprint,
            "n_samples": self.n_samples,
            "contribution_digest": self.contribution_digest,
        }


@dataclass
class CommitRecord:
    seq: int
    version_id: str
    plan_digest: str
    parent_param_digest: str
    param_digest: str
    params_file: str
    reduce_op: str
    total_samples: int
    agg_grad_digest: str
    manifest: list[dict[str, Any]]
    committed_at: float = 0.0
    commit_checksum: str = ""

    def body_for_checksum(self) -> dict[str, Any]:
        return self.to_dict()

    def sealed(self) -> "CommitRecord":
        # Normalize the timestamp and blank the checksum first, then seal
        # over exactly the canonical body that verify_checksum recomputes.
        d = self.to_dict()
        d["committed_at"] = self.committed_at or time.time()
        d["commit_checksum"] = ""
        d["commit_checksum"] = digest(d)
        return CommitRecord(**d)

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "version_id": self.version_id,
            "plan_digest": self.plan_digest,
            "parent_param_digest": self.parent_param_digest,
            "param_digest": self.param_digest,
            "params_file": self.params_file,
            "reduce_op": self.reduce_op,
            "total_samples": self.total_samples,
            "agg_grad_digest": self.agg_grad_digest,
            "manifest": list(self.manifest),
            "committed_at": self.committed_at,
            "commit_checksum": self.commit_checksum,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "CommitRecord":
        return cls(
            seq=int(d["seq"]),
            version_id=d["version_id"],
            plan_digest=d["plan_digest"],
            parent_param_digest=d["parent_param_digest"],
            param_digest=d["param_digest"],
            params_file=d["params_file"],
            reduce_op=d["reduce_op"],
            total_samples=int(d["total_samples"]),
            agg_grad_digest=d["agg_grad_digest"],
            manifest=list(d["manifest"]),
            committed_at=float(d.get("committed_at", 0.0)),
            commit_checksum=d.get("commit_checksum", ""),
        )

    def verify_checksum(self) -> bool:
        if not self.commit_checksum:
            return False
        body = self.to_dict()
        body["commit_checksum"] = ""
        return digest(body) == self.commit_checksum


@dataclass
class Receipt:
    receipt_id: str
    record_id: str
    version_id: str
    seq: int
    worker_id: str
    commit_checksum: str
    param_digest: str
    contribution_digest: str
    issued_at: float = 0.0
    checksum: str = ""

    def sealed(self) -> "Receipt":
        d = self.to_dict()
        d["issued_at"] = self.issued_at or time.time()
        # Checksum covers the canonical dict with the checksum field empty,
        # matching Receipt.verify_checksum / the auditor.
        d["checksum"] = digest(d)
        return Receipt(**d)

    def verify_checksum(self) -> bool:
        if not self.checksum:
            return False
        body = self.to_dict()
        body["checksum"] = ""
        return digest(body) == self.checksum

    def to_dict(self) -> dict[str, Any]:
        return {
            "receipt_id": self.receipt_id,
            "record_id": self.record_id,
            "version_id": self.version_id,
            "seq": self.seq,
            "worker_id": self.worker_id,
            "commit_checksum": self.commit_checksum,
            "param_digest": self.param_digest,
            "contribution_digest": self.contribution_digest,
            "issued_at": self.issued_at,
            "checksum": self.checksum,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Receipt":
        return cls(
            receipt_id=d["receipt_id"],
            record_id=d["record_id"],
            version_id=d["version_id"],
            seq=int(d["seq"]),
            worker_id=d["worker_id"],
            commit_checksum=d["commit_checksum"],
            param_digest=d["param_digest"],
            contribution_digest=d["contribution_digest"],
            issued_at=float(d.get("issued_at", 0.0)),
            checksum=d.get("checksum", ""),
        )


@dataclass
class IngestOutcome:
    status: str
    record_id: str | None = None
    version_id: str | None = None
    commit: CommitRecord | None = None
    receipt: Receipt | None = None
    missing_slots: list[dict[str, Any]] = field(default_factory=list)
    detail: str = ""

    @property
    def committed(self) -> bool:
        return self.status in (COMMITTED, ALREADY_COMMITTED)


class Coordinator:
    """Stateful coordinator rooted at a :class:`Layout`."""

    def __init__(self, layout: Layout):
        self.layout = layout
        self._plans: dict[str, VersionedPlan] = {}

    # ---- plan / genesis / chain --------------------------------------
    def register_plan(self, plan: VersionedPlan) -> None:
        self._plans[plan.plan_digest] = plan
        atomic_write_json(self.layout.plan_path(plan.plan_digest), plan.to_dict())
        state = {
            "version_id": plan.version_id,
            "seq": plan.seq,
            "plan_digest": plan.plan_digest,
            "status": "OPEN",
            "expected_slots": [s.body() for s in plan.slots],
            "received": {},
            "created_at": time.time(),
        }
        atomic_write_json(self.layout.round_state_path(plan.version_id), state)

    def load_plan(self, plan_digest: str) -> VersionedPlan:
        if plan_digest in self._plans:
            return self._plans[plan_digest]
        path = self.layout.plan_path(plan_digest)
        plan = VersionedPlan.from_dict(read_json(path))
        self._plans[plan_digest] = plan
        return plan

    def plan_for_version(self, version_id: str) -> VersionedPlan:
        state = read_json(self.layout.round_state_path(version_id))
        return self.load_plan(state["plan_digest"])

    def write_genesis(self, params: list[float], model_schema: str) -> CommitRecord:
        pd = digest({"params": [float(v) for v in params]})
        atomic_write_json(
            self.layout.genesis_params_path(),
            {"seq": GENESIS_SEQ, "version_id": GENESIS_VERSION_ID, "digest": pd, "params": params},
        )
        commit = CommitRecord(
            seq=GENESIS_SEQ,
            version_id=GENESIS_VERSION_ID,
            plan_digest="genesis",
            parent_param_digest="",
            param_digest=pd,
            params_file=str(self.layout.genesis_params_path().relative_to(self.layout.root)),
            reduce_op="genesis",
            total_samples=0,
            agg_grad_digest="",
            manifest=[],
            committed_at=time.time(),
        ).sealed()
        atomic_write_json(self.layout.genesis_commit_path(), commit.to_dict())
        append_jsonl(
            self.layout.commit_log,
            {
                "seq": 0,
                "version_id": GENESIS_VERSION_ID,
                "commit_checksum": commit.commit_checksum,
                "param_digest": pd,
                "commit_file": str(self.layout.genesis_commit_path().relative_to(self.layout.root)),
            },
        )
        return commit

    def load_commit(self, seq: int) -> CommitRecord:
        matches = sorted(self.layout.commits_dir.glob(f"{seq:06d}_*.commit.json"))
        if not matches:
            raise FileNotFoundError(f"no commit for seq {seq}")
        return CommitRecord.from_dict(read_json(matches[-1]))

    def all_commits(self) -> list[CommitRecord]:
        out = []
        for p in sorted(self.layout.commits_dir.glob("*.commit.json")):
            out.append(CommitRecord.from_dict(read_json(p)))
        return sorted(out, key=lambda c: c.seq)

    def commit_log_entries(self) -> list[dict[str, Any]]:
        return read_jsonl(self.layout.commit_log)

    def load_params(self, commit: CommitRecord) -> list[float]:
        path = self.layout.root / commit.params_file
        doc = read_json(path)
        params = [float(v) for v in doc["params"]]
        if digest({"params": params}) != commit.param_digest:
            raise ProtocolError(f"params digest mismatch for commit {commit.version_id}")
        return params

    def params_for_base_digest(self, base_digest: str, seq: int) -> list[float]:
        if seq == 1 or base_digest == self._genesis_digest():
            doc = read_json(self.layout.genesis_params_path())
            params = [float(v) for v in doc["params"]]
            if digest({"params": params}) != base_digest:
                raise ProtocolError("genesis base param digest mismatch")
            return params
        parent = self.load_commit(seq - 1)
        if parent.param_digest != base_digest:
            raise ProtocolError(
                f"base digest {base_digest[:19]} does not match parent commit "
                f"{parent.version_id} digest {parent.param_digest[:19]}"
            )
        return self.load_params(parent)

    def _genesis_digest(self) -> str:
        return CommitRecord.from_dict(read_json(self.layout.genesis_commit_path())).param_digest

    # ---- ingestion -----------------------------------------------------
    def ingest_report(self, report: Report | dict[str, Any]) -> IngestOutcome:
        rep = report if isinstance(report, Report) else Report.from_dict(report)
        rec = rep.record
        if not rec.verify_checksum():
            raise ProtocolError(f"record {rec.record_id}: checksum invalid")
        if rec.contribution_digest != contribution_digest(rec.contribution):
            raise ProtocolError(f"record {rec.record_id}: contribution digest mismatch")

        state_path = self.layout.round_state_path(rec.version_id)
        if not state_path.exists():
            raise ProtocolError(f"unknown training version {rec.version_id} (no registered plan)")
        state = read_json(state_path)
        plan = self.load_plan(state["plan_digest"])

        if rec.plan_digest != plan.plan_digest:
            raise ProtocolError(
                f"record plan_digest {rec.plan_digest[:19]} != version plan {plan.plan_digest[:19]}"
            )
        if rec.version_id != plan.version_id:
            raise ProtocolError("record version_id inconsistent with plan")
        slot = plan.slot_by_record_key(rec.worker_id, rec.slot_index)
        if slot is None:
            raise ProtocolError(
                f"worker {rec.worker_id} slot {rec.slot_index} not in composition {plan.version_id}"
            )
        # Version-binding cross-checks against the composition.
        binding_checks = {
            "shard_id": (rec.shard_id, slot.shard_id),
            "data_fingerprint": (rec.data_fingerprint, slot.data_fingerprint),
            "n_samples": (rec.n_samples, slot.n_samples),
            "base_param_digest": (rec.base_param_digest, plan.base_param_digest),
        }
        for name, (got, expected) in binding_checks.items():
            if got != expected:
                raise ProtocolError(
                    f"record {rec.record_id}: {name} mismatch: got {got!r}, expected {expected!r}"
                )

        # Durably copy the report into the version's reduction directory.
        reports_dir = self.layout.round_reports_dir(plan.version_id)
        reports_dir.mkdir(parents=True, exist_ok=True)
        report_path = reports_dir / f"{rec.record_id}.report.json"
        if not report_path.exists():
            atomic_write_json(report_path, rep.to_dict())

        received: dict[str, Any] = state.setdefault("received", {})
        ref = ContributionRef(
            record_id=rec.record_id,
            worker_id=rec.worker_id,
            slot_index=slot.slot_index,
            shard_id=slot.shard_id,
            data_fingerprint=slot.data_fingerprint,
            n_samples=slot.n_samples,
            contribution_digest=rec.contribution_digest,
        ).to_dict()

        if state["status"] == "COMMITTED":
            commit = self.load_commit(plan.seq)
            manifest_ids = {m["record_id"] for m in commit.manifest}
            if rec.record_id not in manifest_ids:
                raise ProtocolError(
                    f"late report {rec.record_id} for committed {plan.version_id} "
                    "is not part of its reduction manifest"
                )
            receipt = self._ensure_receipt(plan, commit, rec)
            return IngestOutcome(
                ALREADY_COMMITTED,
                record_id=rec.record_id,
                version_id=plan.version_id,
                commit=commit,
                receipt=receipt,
                detail="version already committed; late/duplicate report reconciled idempotently",
            )

        if rec.record_id in received:
            old_digest = received[rec.record_id]["contribution_digest"]
            if old_digest != rec.contribution_digest:
                raise ProtocolError(
                    f"conflicting contributions for same record id {rec.record_id}: "
                    f"{old_digest} vs {rec.contribution_digest}"
                )
            outcome_status = DUPLICATE
        else:
            received[rec.record_id] = ref
            outcome_status = ACCEPTED

        covered = {int(v["slot_index"]) for v in received.values()}
        expected_slots = {s.slot_index for s in plan.slots}
        missing = [
            {
                "slot_index": s.slot_index,
                "worker_id": s.worker_id,
                "shard_id": s.shard_id,
                "data_fingerprint": s.data_fingerprint,
            }
            for s in plan.slots
            if s.slot_index not in covered
        ]

        if not missing:
            commit = self._commit_round(plan, state)
            receipt = self._ensure_receipt_for_record(plan, commit, rec)
            return IngestOutcome(
                COMMITTED if outcome_status == ACCEPTED else COMMITTED,
                record_id=rec.record_id,
                version_id=plan.version_id,
                commit=commit,
                receipt=receipt,
                detail=f"all {len(plan.slots)} composition slots present; version committed",
            )

        state["status"] = "COLLECTING" if received else "OPEN"
        atomic_write_json(state_path, state)
        return IngestOutcome(
            WAITING,
            record_id=rec.record_id,
            version_id=plan.version_id,
            missing_slots=missing,
            detail=f"waiting for {len(missing)} slot(s) of {plan.version_id}",
        )

    def adopt_local_record(
        self, worker_store: Any, record_id: str, *, source: str = "wal_replay"
    ) -> IngestOutcome:
        """Recovery path: ingest a fixed record directly from a worker WAL.

        Used by the recovery planner when a crashed worker's durable local
        contribution is valid and reusable.  The record is validated through
        the same binding checks as a transported report.
        """
        rec = worker_store.load(record_id)
        report = Report(record=rec, source=source, attempt=0)
        return self.ingest_report(report)

    # ---- commit --------------------------------------------------------
    def _commit_round(self, plan: VersionedPlan, state: dict[str, Any]) -> CommitRecord:
        parent_params = self.params_for_base_digest(plan.base_param_digest, plan.seq)

        refs: list[dict[str, Any]] = []
        contributions: list[dict[str, Any]] = []
        for slot in plan.slots:
            rid = plan.record_id_for(slot)
            report_path = self.layout.round_reports_dir(plan.version_id) / f"{rid}.report.json"
            if not report_path.exists():
                raise ProtocolError(f"cannot commit {plan.version_id}: missing report {rid}")
            rep = Report.from_dict(read_json(report_path))
            rec = rep.record
            if not rec.verify_checksum():
                raise ProtocolError(f"cannot commit: record {rid} checksum invalid")
            if rec.data_fingerprint != slot.data_fingerprint:
                raise ProtocolError(f"cannot commit: {rid} shard fingerprint drift")
            if rec.base_param_digest != plan.base_param_digest:
                raise ProtocolError(f"cannot commit: {rid} base param drift")
            contributions.append(rec.contribution)
            refs.append(
                ContributionRef(
                    record_id=rid,
                    worker_id=slot.worker_id,
                    slot_index=slot.slot_index,
                    shard_id=slot.shard_id,
                    data_fingerprint=slot.data_fingerprint,
                    n_samples=slot.n_samples,
                    contribution_digest=rec.contribution_digest,
                ).to_dict()
            )

        new_params, mean_grad, total_n = reduce_contributions(
            parent_params, contributions, lr=plan.lr
        )
        param_digest = digest({"params": [float(v) for v in new_params]})
        params_rel = str(
            self.layout.params_path(plan.seq, plan.version_id).relative_to(self.layout.root)
        )
        commit = CommitRecord(
            seq=plan.seq,
            version_id=plan.version_id,
            plan_digest=plan.plan_digest,
            parent_param_digest=plan.base_param_digest,
            param_digest=param_digest,
            params_file=params_rel,
            reduce_op=plan.reduce_op,
            total_samples=total_n,
            agg_grad_digest=digest({"mean_grad": [float(v) for v in mean_grad]}),
            manifest=refs,
        ).sealed()

        # Params first, commit record last: the commit file rename is the
        # global commit point for this training version.
        atomic_write_json(
            self.layout.params_path(plan.seq, plan.version_id),
            {"seq": plan.seq, "version_id": plan.version_id, "digest": param_digest, "params": new_params},
        )
        atomic_write_json(self.layout.commit_path(plan.seq, plan.version_id), commit.to_dict())
        append_jsonl(
            self.layout.commit_log,
            {
                "seq": plan.seq,
                "version_id": plan.version_id,
                "plan_digest": plan.plan_digest,
                "commit_checksum": commit.commit_checksum,
                "param_digest": param_digest,
                "commit_file": str(
                    self.layout.commit_path(plan.seq, plan.version_id).relative_to(self.layout.root)
                ),
            },
        )

        # Durable coordinator-side receipts (delivery is a separate step so
        # a lost transport delivery never loses the commit's receipt).
        for ref in refs:
            rec = self._load_record_from_ref(plan, ref)
            self._write_receipt(plan, commit, rec)

        state["status"] = "COMMITTED"
        state["committed_at"] = time.time()
        state["commit_checksum"] = commit.commit_checksum
        state["param_digest"] = param_digest
        atomic_write_json(self.layout.round_state_path(plan.version_id), state)
        return commit

    def _load_record_from_ref(self, plan: VersionedPlan, ref: dict[str, Any]) -> LocalContributionRecord:
        report_path = self.layout.round_reports_dir(plan.version_id) / f"{ref['record_id']}.report.json"
        return Report.from_dict(read_json(report_path)).record

    def _write_receipt(
        self, plan: VersionedPlan, commit: CommitRecord, rec: LocalContributionRecord
    ) -> Receipt:
        receipt = Receipt(
            receipt_id=f"rcpt-{rec.record_id}",
            record_id=rec.record_id,
            version_id=plan.version_id,
            seq=plan.seq,
            worker_id=rec.worker_id,
            commit_checksum=commit.commit_checksum,
            param_digest=commit.param_digest,
            contribution_digest=rec.contribution_digest,
        ).sealed()
        path = self.layout.round_receipts_dir(plan.version_id) / f"{rec.record_id}.rcpt.json"
        atomic_write_json(path, receipt.to_dict())
        return receipt

    def _ensure_receipt(
        self, plan: VersionedPlan, commit: CommitRecord, rec: LocalContributionRecord
    ) -> Receipt:
        path = self.layout.round_receipts_dir(plan.version_id) / f"{rec.record_id}.rcpt.json"
        if path.exists():
            return Receipt.from_dict(read_json(path))
        return self._write_receipt(plan, commit, rec)

    def _ensure_receipt_for_record(
        self, plan: VersionedPlan, commit: CommitRecord, rec: LocalContributionRecord
    ) -> Receipt:
        return self._ensure_receipt(plan, commit, rec)

    # ---- receipt delivery (with loss injection) -------------------------
    def delivery_entries(self) -> list[dict[str, Any]]:
        return read_jsonl(self.layout.delivery_log)

    def delivered_record_ids(self) -> set[str]:
        return {
            e["record_id"]
            for e in self.delivery_entries()
            if e.get("result") == "DELIVERED"
        }

    def dropped_count(self, record_id: str) -> int:
        return sum(
            1
            for e in self.delivery_entries()
            if e.get("record_id") == record_id and e.get("result") == "DROPPED"
        )

    def deliver_pending_receipts(
        self, fault_plan: Any = None, event_log: Any = None
    ) -> list[dict[str, Any]]:
        """Deliver every undelivered durable receipt to worker inboxes.

        A :class:`~pointwise.faults.FaultPlan` drop rule makes the first
        ``times`` delivery attempts for a matching receipt fail *in transit*
        (the coordinator receipt stays durable).  Later attempts (worker
        replay / periodic pump) deliver successfully.
        """
        results: list[dict[str, Any]] = []
        delivered = self.delivered_record_ids()
        for rcpt_path in sorted(self.layout.rounds_dir.glob("*/receipts/*.rcpt.json")):
            receipt = Receipt.from_dict(read_json(rcpt_path))
            if receipt.record_id in delivered:
                continue
            plan = self.plan_for_version(receipt.version_id)
            seq = plan.seq
            drop_rule = None
            if fault_plan is not None:
                drop_rule = fault_plan.drop_rule_for(
                    worker=receipt.worker_id, version_seq=seq, record_id=receipt.record_id
                )
            prior_drops = self.dropped_count(receipt.record_id)
            if drop_rule is not None and prior_drops < drop_rule.times:
                entry = {
                    "record_id": receipt.record_id,
                    "worker_id": receipt.worker_id,
                    "version_id": receipt.version_id,
                    "attempt": prior_drops + 1,
                    "result": "DROPPED",
                    "ts": time.time(),
                }
                append_jsonl(self.layout.delivery_log, entry)
                if event_log is not None:
                    event_log.append(
                        "receipt_dropped",
                        record_id=receipt.record_id,
                        worker=receipt.worker_id,
                        version_id=receipt.version_id,
                        attempt=entry["attempt"],
                    )
                results.append(entry)
                continue
            inbox = self.layout.worker_inbox_dir(receipt.worker_id)
            atomic_write_json(inbox / f"{receipt.record_id}.rcpt.json", receipt.to_dict())
            entry = {
                "record_id": receipt.record_id,
                "worker_id": receipt.worker_id,
                "version_id": receipt.version_id,
                "attempt": prior_drops + 1,
                "result": "DELIVERED",
                "ts": time.time(),
            }
            append_jsonl(self.layout.delivery_log, entry)
            if event_log is not None:
                event_log.append(
                    "receipt_delivered",
                    record_id=receipt.record_id,
                    worker=receipt.worker_id,
                    version_id=receipt.version_id,
                    attempt=entry["attempt"],
                )
            results.append(entry)
        return results
