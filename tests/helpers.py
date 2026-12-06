"""Shared test helpers: build workdirs and drive the protocol in-process."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pointwise.coordinator import Report  # noqa: E402
from pointwise.data import load_shard  # noqa: E402
from pointwise.faults import FaultPlan  # noqa: E402
from pointwise.model import compute_shard_contribution  # noqa: E402
from pointwise.records import LocalRecordStore, build_record  # noqa: E402
from pointwise.runtime import DrillConfig, DrillContext, prepare_workdir, build_round_plan  # noqa: E402
from pointwise.worker import WorkerAgent  # noqa: E402


def make_config(
    tmp: str | Path | None = None,
    *,
    rounds: int = 3,
    workers: int = 4,
    faults: FaultPlan | None = None,
    gc_window: int = 2,
    run_gc: bool = False,
    **kw: Any,
) -> DrillConfig:
    if tmp is None:
        tmp = tempfile.mkdtemp(prefix="pw-test-")
    return DrillConfig(
        workdir=str(tmp),
        n_workers=workers,
        n_shards=workers,
        rounds=rounds,
        gc_window=gc_window,
        run_gc=run_gc,
        fault_plan=faults if faults is not None else FaultPlan(),
        **kw,
    )


def fresh_context(**kw: Any) -> DrillContext:
    return prepare_workdir(make_config(**kw))


def run_plain_round(ctx: DrillContext, seq: int, *, ack: bool = True) -> Any:
    """Execute one clean round through coordinator + real WAL records.

    Mirrors the worker compute→fix→report ordering without processes.
    Returns the committed CommitRecord (or None if not complete).
    """
    plan, _assigned, parent = build_round_plan(ctx, seq)
    parent_params = ctx.coord.load_params(parent)
    last_outcome = None
    for i, wid in enumerate(ctx.worker_ids):
        slot = plan.slots[i]
        shard = load_shard(ctx.layout.data_dir, slot.shard_id)
        contribution = compute_shard_contribution(parent_params, shard.samples)
        record = build_record(plan=plan, slot=slot, contribution=contribution)
        store = LocalRecordStore(ctx.layout.worker_dir(wid))
        store.write_fixed(record)  # local durable record BEFORE report/commit
        outcome = ctx.coord.ingest_report(Report(record=record).to_dict())
        last_outcome = outcome
    ctx.coord.deliver_pending_receipts()
    if last_outcome is not None and last_outcome.committed and last_outcome.commit is not None:
        commit = last_outcome.commit
        params = ctx.coord.load_params(commit)
        ctx.snapshots.take(
            commit, params, model_schema=ctx.spec.schema_digest(), reason="test-round"
        )
        if ack:
            for wid in ctx.worker_ids:
                agent = WorkerAgent(
                    wid, ctx.layout, FaultPlan(), 1, event_log=ctx.event_log, simulate=True
                )
                agent.reconcile_inbox()
    return last_outcome


def run_plain_training(ctx: DrillContext, rounds: int | None = None) -> None:
    rounds = ctx.cfg.rounds if rounds is None else rounds
    for seq in range(1, rounds + 1):
        outcome = run_plain_round(ctx, seq)
        assert outcome is not None and outcome.committed, f"round {seq} did not commit"


def worker_store(ctx: DrillContext, wid: str) -> LocalRecordStore:
    return LocalRecordStore(ctx.layout.worker_dir(wid))
