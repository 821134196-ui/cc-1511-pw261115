"""Deterministic fault injection and the drill event log.

The fault script is data (a JSON file in the workdir), so the exact same
scenario can run:

* in real worker processes, where a crash rule delivers ``SIGKILL`` to the
  worker process (the supervisor observes the exit and respawns it with the
  same durable WAL);
* in the in-process deterministic simulator, where the same hook raises
  :class:`WorkerCrash` and the agent is re-incarnated in place.

Every injected fault and every protocol transition is appended to
``drill/events.jsonl``; the auditor uses that ordered log as evidence for the
lost-receipt / second-failure reconciliation.
"""

from __future__ import annotations

import os
import signal
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .canon import append_jsonl, read_jsonl, atomic_write_json, read_json


class WorkerCrash(RuntimeError):
    """Raised by the in-process simulator when a crash rule fires."""

    def __init__(self, rule: "CrashRule", phase: str):
        super().__init__(f"simulated worker crash: {rule} at phase {phase}")
        self.rule = rule
        self.phase = phase


@dataclass(frozen=True)
class CrashRule:
    worker: str
    incarnation: int
    phase: str
    version_seq: int | None = None
    record_id: str | None = None

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "CrashRule":
        return cls(
            worker=d["worker"],
            incarnation=int(d["incarnation"]),
            phase=d["phase"],
            version_seq=d.get("version_seq"),
            record_id=d.get("record_id"),
        )

    def matches(
        self, worker: str, incarnation: int, phase: str, seq: int | None, record_id: str | None
    ) -> bool:
        if self.worker != worker or self.incarnation != incarnation or self.phase != phase:
            return False
        if self.version_seq is not None and self.version_seq != seq:
            return False
        if self.record_id is not None and self.record_id != record_id:
            return False
        return True


@dataclass(frozen=True)
class DropReceiptRule:
    times: int
    worker: str | None = None
    version_seq: int | None = None
    record_id: str | None = None

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "DropReceiptRule":
        return cls(
            times=int(d.get("times", 1)),
            worker=d.get("worker"),
            version_seq=d.get("version_seq"),
            record_id=d.get("record_id"),
        )

    def matches(self, *, worker: str, version_seq: int | None, record_id: str) -> bool:
        if self.worker is not None and self.worker != worker:
            return False
        if self.version_seq is not None and self.version_seq != version_seq:
            return False
        if self.record_id is not None and self.record_id != record_id:
            return False
        return True


@dataclass(frozen=True)
class DelayReportRule:
    worker: str
    version_seq: int
    until_switch_seq: int

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "DelayReportRule":
        return cls(
            worker=d["worker"],
            version_seq=int(d["version_seq"]),
            until_switch_seq=int(d["until_switch_seq"]),
        )


@dataclass
class FaultPlan:
    crashes: list[CrashRule] = field(default_factory=list)
    drop_receipts: list[DropReceiptRule] = field(default_factory=list)
    delay_reports: list[DelayReportRule] = field(default_factory=list)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "FaultPlan":
        return cls(
            crashes=[CrashRule.from_dict(x) for x in d.get("crashes", [])],
            drop_receipts=[DropReceiptRule.from_dict(x) for x in d.get("drop_receipts", [])],
            delay_reports=[DelayReportRule.from_dict(x) for x in d.get("delay_reports", [])],
        )

    @classmethod
    def load(cls, path: str | Path) -> "FaultPlan":
        return cls.from_dict(read_json(path))

    def save(self, path: str | Path) -> Path:
        doc = {
            "crashes": [c.__dict__ for c in self.crashes],
            "drop_receipts": [d.__dict__ for d in self.drop_receipts],
            "delay_reports": [d.__dict__ for d in self.delay_reports],
        }
        return atomic_write_json(path, doc)

    def crash_rule_for(
        self,
        worker: str,
        incarnation: int,
        phase: str,
        *,
        seq: int | None = None,
        record_id: str | None = None,
    ) -> CrashRule | None:
        for rule in self.crashes:
            if rule.matches(worker, incarnation, phase, seq, record_id):
                return rule
        return None

    def delay_for(self, worker: str, version_seq: int) -> DelayReportRule | None:
        for rule in self.delay_reports:
            if rule.worker == worker and rule.version_seq == version_seq:
                return rule
        return None

    def drop_rule_for(self, *, worker: str, version_seq: int | None, record_id: str) -> DropReceiptRule | None:
        for rule in self.drop_receipts:
            if rule.matches(worker=worker, version_seq=version_seq, record_id=record_id):
                return rule
        return None


def default_drill_plan() -> FaultPlan:
    """The canonical scenario exercised by the demo and e2e tests.

    * w2's round-1 receipt is lost on first delivery (replayed and healed);
    * w1 (the double-failure worker) crashes the first time right after
      fixing its round-2 record, before publishing the report;
    * its restarted incarnation is moved onto the round-3 shard first and
      only then flushes the deferred round-2 report;
    * w1 crashes a second time immediately after that delayed publish.
    """
    return FaultPlan(
        crashes=[
            CrashRule(worker="w1", incarnation=1, phase="after_fix", version_seq=2),
            CrashRule(
                worker="w1",
                incarnation=2,
                phase="after_deferred_publish",
                version_seq=2,
            ),
        ],
        drop_receipts=[
            DropReceiptRule(times=1, worker="w2", version_seq=1),
        ],
        delay_reports=[
            DelayReportRule(worker="w1", version_seq=2, until_switch_seq=3),
        ],
    )


class DrillEventLog:
    """Append-only ordered event stream shared by all processes."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, event: str, **fields: Any) -> dict[str, Any]:
        doc = {
            "ts": time.time(),
            "event": event,
            "pid": os.getpid(),
            **fields,
        }
        append_jsonl(self.path, doc)
        return doc

    def read(self) -> list[dict[str, Any]]:
        return read_jsonl(self.path)

    def events_of(self, name: str) -> list[dict[str, Any]]:
        return [e for e in self.read() if e.get("event") == name]


class FaultInjector:
    """Phase hook used by :class:`~pointwise.worker.WorkerAgent`."""

    def __init__(
        self,
        plan: FaultPlan,
        worker_id: str,
        incarnation: int,
        event_log: DrillEventLog | None,
        *,
        simulate: bool = False,
    ):
        self.plan = plan
        self.worker_id = worker_id
        self.incarnation = incarnation
        self.event_log = event_log
        self.simulate = simulate

    def maybe_crash(
        self, phase: str, *, seq: int | None = None, record_id: str | None = None
    ) -> None:
        rule = self.plan.crash_rule_for(
            self.worker_id,
            self.incarnation,
            phase,
            seq=seq,
            record_id=record_id,
        )
        if rule is None:
            return
        if self.event_log is not None:
            self.event_log.append(
                "crash_injected",
                worker=self.worker_id,
                incarnation=self.incarnation,
                phase=phase,
                seq=seq,
                record_id=record_id,
                simulated=self.simulate,
            )
        if self.simulate:
            raise WorkerCrash(rule, phase)
        # Hard process failure: no Python cleanup, exactly like a kill -9.
        os.kill(os.getpid(), signal.SIGKILL)
        os._exit(137)  # pragma: no cover - only reached if SIGKILL is blocked
