"""Filesystem layout for a training workdir.

Everything in the protocol is file-backed (the same machine stands in for a
cluster shared filesystem; the transport boundary is the spool directory and
the report/receipt message types).  The layout is intentionally inspectable:
a crashed run can be reconstructed entirely from these files.

::

    <workdir>/
      config.json                     # run configuration
      data/shards/shard-XX.json       # immutable fingerprinted shards
      coord/
        plans/<plan_digest>.json      # immutable VersionedPlan
        commit.log                    # append-only commit chain
        commits/<seq>_<version>.commit.json / .params.json
        rounds/<version_id>/
          state.json                  # OPEN / COLLECTING / COMMITTED
          reports/<record_id>.report.json
          receipts/<record_id>.rcpt.json
        snapshots/snap-<seq>-<digest>/manifest.json + params.json
        snapshot.log
        delivery.log                  # receipt delivery attempts (drop evidence)
        recovery/decision-<version>.json + pins/<version>.pin
        gc/decisions.jsonl + batches/gc-*.json
        audit/audit-*.json
      spool/reports/*.report.json     # worker -> coordinator ingress
      spool/rejected/                 # invalid reports quarantined
      worker_dirs/<worker_id>/
        incarnation
        wal/records/*.rec.json        # fixed local contributions
        wal/acks/*.ack.json
        wal/events.jsonl
        tasks/*.assign.json + claimed/ + done/
        controls/*.json + done/
        inbox/*.rcpt.json             # delivered receipts
      drill/events.jsonl              # ordered fault/protocol timeline
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .canon import atomic_write_json


class Layout:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        # top level
        self.config_path = self.root / "config.json"
        self.data_dir = self.root / "data" / "shards"
        self.drill_dir = self.root / "drill"
        self.drill_events_path = self.drill_dir / "events.jsonl"
        # coordinator
        self.coord_dir = self.root / "coord"
        self.plans_dir = self.coord_dir / "plans"
        self.rounds_dir = self.coord_dir / "rounds"
        self.commits_dir = self.coord_dir / "commits"
        self.snapshots_dir = self.coord_dir / "snapshots"
        self.gc_dir = self.coord_dir / "gc"
        self.gc_batches_dir = self.gc_dir / "batches"
        self.gc_decisions_log = self.gc_dir / "decisions.jsonl"
        self.recovery_dir = self.coord_dir / "recovery"
        self.recovery_pins_dir = self.recovery_dir / "pins"
        self.audit_dir = self.coord_dir / "audit"
        self.commit_log = self.coord_dir / "commit.log"
        self.snapshot_log = self.coord_dir / "snapshot.log"
        self.delivery_log = self.coord_dir / "delivery.log"
        # spool
        self.spool_dir = self.root / "spool"
        self.spool_reports_dir = self.spool_dir / "reports"
        self.spool_rejected_dir = self.spool_dir / "rejected"
        # workers
        self.workers_dir = self.root / "worker_dirs"

    def ensure(self) -> "Layout":
        for p in [
            self.data_dir,
            self.drill_dir,
            self.plans_dir,
            self.rounds_dir,
            self.commits_dir,
            self.snapshots_dir,
            self.gc_batches_dir,
            self.recovery_pins_dir,
            self.audit_dir,
            self.spool_reports_dir,
            self.spool_rejected_dir,
            self.workers_dir,
        ]:
            p.mkdir(parents=True, exist_ok=True)
        return self

    # ---- per-version / per-worker paths ------------------------------
    def round_dir(self, version_id: str) -> Path:
        return self.rounds_dir / version_id

    def round_state_path(self, version_id: str) -> Path:
        return self.round_dir(version_id) / "state.json"

    def round_reports_dir(self, version_id: str) -> Path:
        return self.round_dir(version_id) / "reports"

    def round_receipts_dir(self, version_id: str) -> Path:
        return self.round_dir(version_id) / "receipts"

    def plan_path(self, plan_digest: str) -> Path:
        digest_id = plan_digest.split(":", 1)[1]
        return self.plans_dir / f"plan-{digest_id[:24]}.json"

    def commit_path(self, seq: int, version_id: str) -> Path:
        return self.commits_dir / f"{seq:06d}_{version_id}.commit.json"

    def params_path(self, seq: int, version_id: str) -> Path:
        return self.commits_dir / f"{seq:06d}_{version_id}.params.json"

    def genesis_commit_path(self) -> Path:
        return self.commits_dir / "000000_genesis.commit.json"

    def genesis_params_path(self) -> Path:
        return self.commits_dir / "000000_genesis.params.json"

    def worker_dir(self, worker_id: str) -> Path:
        return self.workers_dir / worker_id

    def worker_inbox_dir(self, worker_id: str) -> Path:
        return self.worker_dir(worker_id) / "inbox"

    def worker_tasks_dir(self, worker_id: str) -> Path:
        return self.worker_dir(worker_id) / "tasks"

    def worker_claimed_dir(self, worker_id: str) -> Path:
        return self.worker_tasks_dir(worker_id) / "claimed"

    def worker_done_dir(self, worker_id: str) -> Path:
        return self.worker_tasks_dir(worker_id) / "done"

    def worker_controls_dir(self, worker_id: str) -> Path:
        return self.worker_dir(worker_id) / "controls"

    def worker_controls_done_dir(self, worker_id: str) -> Path:
        return self.worker_controls_dir(worker_id) / "done"

    def assignment_path(self, worker_id: str, version_id: str) -> Path:
        return self.worker_tasks_dir(worker_id) / f"assign-{version_id}.json"

    def switch_control_path(self, worker_id: str, target_seq: int) -> Path:
        return self.worker_controls_dir(worker_id) / f"switch-r{target_seq:04d}.json"

    def stop_control_path(self, worker_id: str) -> Path:
        return self.worker_controls_dir(worker_id) / "STOP.json"

    def fault_plan_path(self) -> Path:
        return self.root / "fault-plan.json"

    def write_config(self, config: dict[str, Any]) -> None:
        atomic_write_json(self.config_path, config)

    def read_config(self) -> dict[str, Any]:
        from .canon import read_json

        return read_json(self.config_path)
