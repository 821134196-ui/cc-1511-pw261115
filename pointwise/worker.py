"""Worker process: compute -> durably fix local record -> report -> ack.

The same :class:`WorkerAgent` logic runs:

* inside real ``multiprocessing`` worker processes (``worker_main``), where a
  crash rule kills the process with SIGKILL and the supervisor respawns it with
  a higher incarnation but the *same* worker directory / WAL;
* inside the deterministic in-process drill simulator, where a crash raises
  :class:`~pointwise.faults.WorkerCrash` and the agent is re-incarnated.

Ordering invariant enforced here: the local record is atomically published and
fsynced (``record_fixed``) before any report file is written.  A report for an
old version can be flushed while the worker has already loaded a newer
shard-switch control — that is the "report the previous round only after
switching shards" path, and every message carries the version coordinates.
"""

from __future__ import annotations

import os
import shutil
import time
from pathlib import Path
from typing import Any

from .canon import atomic_write_json, digest, read_json
from .data import load_shard
from .faults import DrillEventLog, FaultInjector, FaultPlan, WorkerCrash
from .model import compute_shard_contribution
from .records import LocalRecordStore, build_record
from .store import Layout
from .version import VersionedPlan


def assignment_doc(
    plan: VersionedPlan,
    slot_index: int,
    *,
    base_params_file: str,
    task_id: str | None = None,
) -> dict[str, Any]:
    slot = plan.slots[slot_index]
    return {
        "type": "training_assignment",
        "task_id": task_id or f"task-{plan.version_id}-{slot.worker_id}",
        "version_id": plan.version_id,
        "plan": plan.to_dict(),
        "slot": slot.body(),
        "base_params_file": base_params_file,
        "base_param_digest": plan.base_param_digest,
        "shard_id": slot.shard_id,
        "data_fingerprint": slot.data_fingerprint,
        "published_at": time.time(),
    }


def publish_assignment(layout: Layout, worker_id: str, doc: dict[str, Any]) -> Path:
    path = layout.assignment_path(worker_id, doc["version_id"])
    atomic_write_json(path, doc)
    return path


def publish_switch_control(
    layout: Layout, worker_id: str, target_seq: int, shard_id: str, data_fingerprint: str
) -> Path:
    path = layout.switch_control_path(worker_id, target_seq)
    atomic_write_json(
        path,
        {
            "type": "shard_switch",
            "target_seq": target_seq,
            "shard_id": shard_id,
            "data_fingerprint": data_fingerprint,
            "published_at": time.time(),
        },
    )
    return path


def publish_stop(layout: Layout, worker_id: str) -> Path:
    return atomic_write_json(layout.stop_control_path(worker_id), {"type": "stop", "at": time.time()})


class WorkerAgent:
    def __init__(
        self,
        worker_id: str,
        layout: Layout,
        fault_plan: FaultPlan | None = None,
        incarnation: int = 1,
        event_log: DrillEventLog | None = None,
        *,
        simulate: bool = False,
    ):
        self.worker_id = worker_id
        self.layout = layout
        self.fault_plan = fault_plan or FaultPlan()
        self.incarnation = incarnation
        self.event_log = event_log or DrillEventLog(layout.drill_events_path)
        self.simulate = simulate
        self.store = LocalRecordStore(layout.worker_dir(worker_id))
        self.injector = FaultInjector(
            self.fault_plan, worker_id, incarnation, self.event_log, simulate=simulate
        )
        self.stop_requested = False
        self._published: set[str] = set()

    def _ev(self, event: str, **fields: Any) -> None:
        self.event_log.append(
            event, worker=self.worker_id, incarnation=self.incarnation, **fields
        )
        self.store.log_event({"event": event, "incarnation": self.incarnation, **fields})

    # ---- inbox / receipts ------------------------------------------------
    def reconcile_inbox(self) -> list[str]:
        """Verify delivered receipts against coordinator commits and ack WAL."""
        inbox = self.layout.worker_inbox_dir(self.worker_id)
        acked_now: list[str] = []
        if not inbox.exists():
            return acked_now
        for rcpt_path in sorted(inbox.glob("*.rcpt.json")):
            try:
                from .coordinator import Receipt

                rcpt = Receipt.from_dict(read_json(rcpt_path))
                if not rcpt.verify_checksum():
                    self._ev("receipt_bad_checksum", record_id=rcpt.record_id)
                    continue
                commit_path = self.layout.commit_path(rcpt.seq, rcpt.version_id)
                if not commit_path.exists():
                    self._ev("receipt_commit_missing", record_id=rcpt.record_id, version_id=rcpt.version_id)
                    continue
                commit = read_json(commit_path)
                if commit.get("commit_checksum") != rcpt.commit_checksum:
                    self._ev("receipt_commit_mismatch", record_id=rcpt.record_id)
                    continue
                manifest_ids = {m["record_id"] for m in commit.get("manifest", [])}
                if rcpt.record_id not in manifest_ids:
                    self._ev("receipt_not_in_manifest", record_id=rcpt.record_id)
                    continue
                if not self.store.is_acked(rcpt.record_id):
                    self.store.mark_acked(rcpt.record_id, rcpt.to_dict())
                    acked_now.append(rcpt.record_id)
                    self._ev(
                        "receipt_acked",
                        record_id=rcpt.record_id,
                        version_seq=rcpt.seq,
                        version_id=rcpt.version_id,
                    )
                    self._move_claimed_task_done(rcpt.version_id)
            except Exception as exc:  # noqa: BLE001 - keep loop alive
                self._ev("inbox_reconcile_error", path=rcpt_path.name, error=repr(exc))
        return acked_now

    def _move_claimed_task_done(self, version_id: str) -> None:
        claimed = self.layout.worker_claimed_dir(self.worker_id) / f"assign-{version_id}.json"
        if claimed.exists():
            dest = self.layout.worker_done_dir(self.worker_id) / claimed.name
            self.layout.worker_done_dir(self.worker_id).mkdir(parents=True, exist_ok=True)
            shutil.move(str(claimed), str(dest))

    # ---- controls --------------------------------------------------------
    def process_controls(self) -> None:
        cdir = self.layout.worker_controls_dir(self.worker_id)
        if not cdir.exists():
            return
        for path in sorted(cdir.glob("*.json")):
            if path.parent.name == "done":
                continue
            try:
                msg = read_json(path)
            except Exception as exc:  # noqa: BLE001
                self._ev("control_unreadable", path=path.name, error=repr(exc))
                continue
            mtype = msg.get("type")
            if mtype == "stop":
                self.stop_requested = True
                self._ev("stop_received")
                self._consume_control(path)
                continue
            if mtype == "shard_switch":
                self._handle_switch(msg, path)
                continue
            self._ev("control_unknown", type=mtype, path=path.name)

    def _consume_control(self, path: Path) -> None:
        done_dir = self.layout.worker_controls_done_dir(self.worker_id)
        done_dir.mkdir(parents=True, exist_ok=True)
        try:
            os.rename(path, done_dir / path.name)
        except OSError:
            shutil.move(str(path), str(done_dir / path.name))

    def _handle_switch(self, msg: dict[str, Any], path: Path) -> None:
        target_seq = int(msg["target_seq"])
        shard = load_shard(self.layout.data_dir, msg["shard_id"])
        if shard.fingerprint != msg["data_fingerprint"]:
            raise RuntimeError(
                f"switch shard fingerprint mismatch for {msg['shard_id']}: "
                f"{shard.fingerprint} != {msg['data_fingerprint']}"
            )
        self._ev(
            "shard_switch_loaded",
            target_seq=target_seq,
            shard_id=shard.shard_id,
            data_fingerprint=shard.fingerprint,
        )
        # The switch is the barrier at which a deferred previous-round report
        # is allowed to be flushed.
        for scanned in self.store.pending_records():
            rec = scanned.record
            if rec is None or not scanned.valid:
                continue
            rule = self.fault_plan.delay_for(self.worker_id, rec.seq)
            if rule is not None and rule.until_switch_seq == target_seq:
                self._publish_record(
                    rec,
                    phase="after_deferred_publish",
                    switched=True,
                    switch_target_seq=target_seq,
                )
        self._consume_control(path)

    # ---- tasks -----------------------------------------------------------
    def claim_and_process_task(self) -> bool:
        tdir = self.layout.worker_tasks_dir(self.worker_id)
        if not tdir.exists():
            return False
        claimed_dir = self.layout.worker_claimed_dir(self.worker_id)
        claimed_dir.mkdir(parents=True, exist_ok=True)
        for path in sorted(tdir.glob("assign-*.json")):
            claimed_path = claimed_dir / path.name
            try:
                os.rename(path, claimed_path)  # atomic claim
            except FileNotFoundError:
                continue
            except OSError:
                # Another incarnation/process claimed it.
                continue
            self._process_assignment(claimed_path)
            return True
        return False

    def _process_assignment(self, task_path: Path) -> None:
        doc = read_json(task_path)
        plan = VersionedPlan.from_dict(doc["plan"])
        slot = plan.slot_for_worker(self.worker_id)
        if slot is None or slot.slot_index != int(doc["slot"]["slot_index"]):
            raise RuntimeError(f"assignment slot mismatch for {self.worker_id}")
        if plan.plan_digest != doc["plan"]["plan_digest"]:
            raise RuntimeError("assignment plan digest inconsistent")

        base_path = self.layout.root / doc["base_params_file"]
        base_doc = read_json(base_path)
        base_params = [float(v) for v in base_doc["params"]]
        if digest({"params": base_params}) != plan.base_param_digest:
            raise RuntimeError(
                f"base params digest mismatch: assignment points at {base_path}"
            )

        shard = load_shard(self.layout.data_dir, slot.shard_id)
        if shard.fingerprint != slot.data_fingerprint:
            raise RuntimeError(f"assigned shard {slot.shard_id} fingerprint mismatch")

        self._ev(
            "task_started",
            version_id=plan.version_id,
            version_seq=plan.seq,
            slot_index=slot.slot_index,
            shard_id=slot.shard_id,
            data_fingerprint=slot.data_fingerprint,
        )

        contribution = compute_shard_contribution(base_params, shard.samples)
        record = build_record(plan=plan, slot=slot, contribution=contribution)
        self.store.write_fixed(record)  # durable local record BEFORE any report
        self._ev(
            "record_fixed",
            record_id=record.record_id,
            version_id=plan.version_id,
            version_seq=plan.seq,
            slot_index=slot.slot_index,
            shard_id=slot.shard_id,
            contribution_digest=record.contribution_digest,
        )
        self.injector.maybe_crash(
            "after_fix", seq=plan.seq, record_id=record.record_id
        )

        delay = self.fault_plan.delay_for(self.worker_id, plan.seq)
        if delay is not None:
            self._ev(
                "report_deferred",
                record_id=record.record_id,
                version_seq=plan.seq,
                until_switch_seq=delay.until_switch_seq,
            )
            return  # report flushed later, at the shard switch / replay path
        self._publish_record(record, phase="after_report_publish")

    # ---- reporting / replay ---------------------------------------------
    def _report_path(self, record_id: str) -> Path:
        return self.layout.spool_reports_dir / f"{record_id}.report.json"

    def _already_published(self, rec: Any) -> bool:
        if rec.record_id in self._published:
            return True
        if self._report_path(rec.record_id).exists():
            return True
        coord_copy = self.layout.round_reports_dir(rec.version_id) / f"{rec.record_id}.report.json"
        return coord_copy.exists()

    def _publish_record(
        self,
        rec: Any,
        *,
        phase: str = "after_report_publish",
        switched: bool = False,
        switch_target_seq: int | None = None,
        attempt: int = 1,
    ) -> None:
        if self._already_published(rec):
            self._published.add(rec.record_id)
        else:
            envelope = {
                "report_id": f"rep-{rec.record_id}-inc{self.incarnation}",
                "sent_at": time.time(),
                "attempt": attempt,
                "source": f"worker:{self.worker_id}:incarnation:{self.incarnation}",
                "record": rec.to_dict(),
            }
            atomic_write_json(self._report_path(rec.record_id), envelope)
            self._published.add(rec.record_id)
        self._ev(
            "report_published",
            record_id=rec.record_id,
            version_id=rec.version_id,
            version_seq=rec.seq,
            switched_before_report=switched,
            switch_target_seq=switch_target_seq,
            phase=phase,
        )
        self.injector.maybe_crash(phase, seq=rec.seq, record_id=rec.record_id)

    def replay_pending(self) -> None:
        """Re-publish fixed-but-unacked records (idempotent replay)."""
        for scanned in self.store.pending_records():
            rec = scanned.record
            if rec is None:
                continue
            if not scanned.valid:
                self._ev("wal_record_invalid_skip", record_id=rec.record_id, errors=scanned.errors)
                continue
            rule = self.fault_plan.delay_for(self.worker_id, rec.seq)
            if rule is not None:
                # The report is deliberately held until the matching
                # shard-switch control is *processed*; the switch handler is
                # the designated flush point (the "switch shard first, report
                # the previous round afterwards" ordering).  A crash between
                # flush and control-consume leaves the control in place for
                # the next incarnation to reprocess idempotently.
                done_switch = (
                    self.layout.worker_controls_done_dir(self.worker_id)
                    / f"switch-r{rule.until_switch_seq:04d}.json"
                )
                if not done_switch.exists():
                    continue
            spool_copy = self._report_path(rec.record_id)
            coord_copy = (
                self.layout.round_reports_dir(rec.version_id) / f"{rec.record_id}.report.json"
            )
            # Already durably published (spool waiting for the pump, or the
            # coordinator already copied it): do not rewrite / re-log.
            if spool_copy.exists() or coord_copy.exists():
                continue
            self._publish_record(rec, phase="replay_publish", attempt=self.incarnation)

    # ---- one iteration ---------------------------------------------------
    def tick(self) -> None:
        self.reconcile_inbox()
        self.process_controls()
        self.claim_and_process_task()
        self.replay_pending()
        self.reconcile_inbox()


def worker_main(
    worker_id: str,
    root: str | Path,
    fault_plan_path: str | Path | None,
    incarnation: int = 1,
    *,
    poll_interval: float = 0.02,
) -> None:
    """Process entry point (must be module-level for multiprocessing pickling)."""
    layout = Layout(root).ensure()
    event_log = DrillEventLog(layout.drill_events_path)
    store = LocalRecordStore(layout.worker_dir(worker_id))
    store.write_incarnation(incarnation)
    event_log.append(
        "worker_started", worker=worker_id, incarnation=incarnation, pid=os.getpid()
    )
    fault_plan = FaultPlan.load(fault_plan_path) if fault_plan_path else FaultPlan()
    agent = WorkerAgent(
        worker_id, layout, fault_plan=fault_plan, incarnation=incarnation, event_log=event_log
    )
    try:
        while not agent.stop_requested:
            agent.tick()
            time.sleep(poll_interval)
    except WorkerCrash:  # pragma: no cover - real mode uses SIGKILL
        raise
    except Exception as exc:  # pragma: no cover - worker must be visible in logs
        event_log.append("worker_error", worker=worker_id, incarnation=incarnation, error=repr(exc))
        raise
    event_log.append("worker_stopped", worker=worker_id, incarnation=incarnation, pid=os.getpid())
