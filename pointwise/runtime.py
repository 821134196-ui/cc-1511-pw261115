"""Training runtime and the fault-drill orchestration.

Two execution backends share the same script and protocol code:

* :func:`run_drill` — real CPU worker processes via ``multiprocessing``, file
  spool transport, SIGKILL crash injection, supervisor respawn and a simulated
  coordinator restart (coordinator state reconstructed from disk);
* :func:`run_inprocess_drill` — deterministic in-process agents with simulated
  crashes, used by fast tests.

The canonical script (see :func:`pointwise.faults.default_drill_plan`)
exercises, in order: a lost round-1 receipt for w2; w1's first failure right
after fixing its round-2 record; a coordinator restart + version-bound restart
selection + reuse decision; moving w1 onto the round-3 shard; the deferred
round-2 report; w1's second failure immediately after that publish; recovery,
all rounds commit; audit; snapshot-gated GC; post-GC re-audit.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .audit import Auditor, AuditReport
from .canon import read_json
from .coordinator import Coordinator, ProtocolError, Report
from .data import build_dataset, load_shard, shard_assignment_permutation, split_shards, write_shard_files
from .faults import DrillEventLog, FaultPlan, WorkerCrash, default_drill_plan
from .gc import GcExecutor, GcPlanner, GcPolicy
from .model import ModelSpec, init_params
from .records import LocalRecordStore
from .recovery import RecoveryPlanner, select_restart_point
from .snapshot import SnapshotManager
from .store import Layout
from .version import VersionedPlan, build_plan
from .worker import WorkerAgent, publish_assignment, publish_stop, publish_switch_control, worker_main


@dataclass
class DrillConfig:
    workdir: str | Path
    n_workers: int = 4
    n_shards: int = 4
    n_samples: int = 128
    n_features: int = 4
    rounds: int = 5
    seed: int = 26111511
    lr: float = 0.05
    poll_interval: float = 0.02
    deadline_seconds: float = 90.0
    ack_grace_seconds: float = 20.0
    gc_window: int = 1
    run_gc: bool = True
    fresh: bool = True
    fault_plan: FaultPlan | None = field(default_factory=default_drill_plan)


@dataclass
class DrillContext:
    cfg: DrillConfig
    layout: Layout
    spec: ModelSpec
    shards: list[Any]
    samples: list[dict[str, Any]]
    worker_ids: list[str]
    fault_plan: FaultPlan
    event_log: DrillEventLog
    coord: Coordinator
    snapshots: SnapshotManager
    plans_by_seq: dict[int, VersionedPlan] = field(default_factory=dict)
    recovery_decisions: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class DrillResult:
    ok: bool
    workdir: str
    error: str = ""
    audit_ok: bool = False
    post_gc_audit_ok: bool = False
    events: list[dict[str, Any]] = field(default_factory=list)
    event_counts: dict[str, int] = field(default_factory=dict)
    recovery_decisions: list[dict[str, Any]] = field(default_factory=list)
    audit_text: str = ""
    gc_text: str = ""
    gc_batch: dict[str, Any] | None = None
    audit_report: dict[str, Any] | None = None
    post_gc_audit_report: dict[str, Any] | None = None
    restart_selection: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        from dataclasses import asdict

        return asdict(self)


def prepare_workdir(cfg: DrillConfig) -> DrillContext:
    root = Path(cfg.workdir)
    if cfg.fresh and root.exists():
        shutil.rmtree(root)
    layout = Layout(root).ensure()
    if cfg.fault_plan is None:
        fault_plan = FaultPlan()
    else:
        fault_plan = cfg.fault_plan
    fault_plan.save(layout.fault_plan_path())
    layout.write_config(
        {
            "n_workers": cfg.n_workers,
            "n_shards": cfg.n_shards,
            "n_samples": cfg.n_samples,
            "n_features": cfg.n_features,
            "rounds": cfg.rounds,
            "seed": cfg.seed,
            "lr": cfg.lr,
            "gc_window": cfg.gc_window,
        }
    )

    samples = build_dataset(cfg.n_samples, cfg.n_features, cfg.seed)
    shards = write_shard_files(split_shards(samples, cfg.n_shards), layout.data_dir)
    spec = ModelSpec(n_features=cfg.n_features, lr=cfg.lr)

    coord = Coordinator(layout)
    genesis_params = init_params(spec, seed=cfg.seed)
    coord.write_genesis(genesis_params, spec.schema_digest())
    snapshots = SnapshotManager(layout)
    event_log = DrillEventLog(layout.drill_events_path)
    worker_ids = [f"w{i}" for i in range(cfg.n_workers)]

    ctx = DrillContext(
        cfg=cfg,
        layout=layout,
        spec=spec,
        shards=shards,
        samples=samples,
        worker_ids=worker_ids,
        fault_plan=fault_plan,
        event_log=event_log,
        coord=coord,
        snapshots=snapshots,
    )
    event_log.append(
        "drill_prepared",
        workdir=str(root),
        workers=cfg.n_workers,
        shards=cfg.n_shards,
        rounds=cfg.rounds,
        faults=[c.__dict__ for c in fault_plan.crashes],
    )
    return ctx


def build_round_plan(ctx: DrillContext, seq: int) -> tuple[VersionedPlan, list[Any], Any]:
    parent_commit = ctx.coord.load_commit(seq - 1)
    perm = shard_assignment_permutation(seq, ctx.cfg.n_workers, ctx.cfg.n_shards, ctx.cfg.seed)
    assigned = [ctx.shards[i] for i in perm]
    plan = build_plan(
        seq=seq,
        epoch=0,
        base_param_digest=parent_commit.param_digest,
        model_schema=ctx.spec.schema_digest(),
        worker_ids=ctx.worker_ids,
        shards=assigned,
        lr=ctx.spec.lr,
        created_note=f"drill round {seq}",
    )
    ctx.coord.register_plan(plan)
    ctx.plans_by_seq[seq] = plan
    return plan, assigned, parent_commit


# ---------------------------------------------------------------------------
# Shared pump / script
# ---------------------------------------------------------------------------

def pump_reports(ctx: DrillContext) -> list[Any]:
    """Ingest every complete spool report; commit + snapshot on completion."""
    outcomes = []
    for rp in sorted(ctx.layout.spool_reports_dir.glob("*.report.json")):
        report = Report.from_dict(read_json(rp))
        outcome = ctx.coord.ingest_report(report)
        try:
            rp.unlink()
        except FileNotFoundError:
            pass
        outcomes.append(outcome)
        if outcome.committed and outcome.commit is not None:
            commit = outcome.commit
            params = ctx.coord.load_params(commit)
            ctx.snapshots.take(
                commit,
                params,
                model_schema=ctx.spec.schema_digest(),
                reason="after_commit",
            )
            ctx.event_log.append(
                "round_committed",
                seq=commit.seq,
                version_id=commit.version_id,
                plan_digest=commit.plan_digest,
                param_digest=commit.param_digest,
                total_samples=commit.total_samples,
            )
    return outcomes


def ack_count(ctx: DrillContext) -> int:
    total = 0
    for wid in ctx.worker_ids:
        store = LocalRecordStore(ctx.layout.worker_dir(wid))
        total += len(store.acked_ids())
    return total


def drive_script(ctx: DrillContext, state: dict[str, Any]) -> None:
    """Publish chained round assignments and the special shard-switch control."""
    committed = max((c.seq for c in ctx.coord.all_commits()), default=0)
    next_seq = committed + 1
    if next_seq <= ctx.cfg.rounds and next_seq not in state["published"]:
        plan, _assigned, parent = build_round_plan(ctx, next_seq)
        base_file = parent.params_file
        for i, wid in enumerate(ctx.worker_ids):
            doc = _assignment_doc(plan, i, base_params_file=base_file)
            publish_assignment(ctx.layout, wid, doc)
        state["published"].add(next_seq)
        ctx.event_log.append(
            "assignments_published", seq=next_seq, version_id=plan.version_id,
            base_param_digest=parent.param_digest,
        )

    # Special out-of-order control: move the delayed-report worker onto the
    # next round's shard before its previous-round report is flushed.
    if not state["switch_sent"] and ctx.fault_plan.delay_reports:
        rule = ctx.fault_plan.delay_reports[0]
        wid = rule.worker
        target = rule.until_switch_seq
        events = ctx.event_log.read()
        inc2_started = any(
            e.get("event") == "worker_started" and e.get("worker") == wid and e.get("incarnation") == 2
            for e in events
        )
        if inc2_started and rule.version_seq in state["published"] and target <= ctx.cfg.rounds:
            perm = shard_assignment_permutation(
                target, ctx.cfg.n_workers, ctx.cfg.n_shards, ctx.cfg.seed
            )
            wid_index = ctx.worker_ids.index(wid)
            shard = ctx.shards[perm[wid_index]]
            publish_switch_control(
                ctx.layout, wid, target, shard.shard_id, shard.fingerprint
            )
            state["switch_sent"] = True
            ctx.event_log.append(
                "switch_control_published",
                worker=wid,
                target_seq=target,
                shard_id=shard.shard_id,
                data_fingerprint=shard.fingerprint,
            )


def _assignment_doc(plan: VersionedPlan, slot_index: int, *, base_params_file: str) -> dict[str, Any]:
    from .worker import assignment_doc

    return assignment_doc(plan, slot_index, base_params_file=base_params_file)


def simulate_coordinator_restart(ctx: DrillContext, reason: str) -> dict[str, Any]:
    """Reconstruct coordinator + snapshot state from disk (restart binding)."""
    ctx.coord = Coordinator(ctx.layout)
    ctx.snapshots = SnapshotManager(ctx.layout)
    selection = select_restart_point(
        ctx.coord, ctx.snapshots, expected_model_schema=ctx.spec.schema_digest()
    )
    sel = {
        "seq": selection.seq,
        "version_id": selection.version_id,
        "param_digest": selection.param_digest,
        "source": selection.source,
        "snapshot_id": selection.snapshot_id,
        "compatible": selection.compatible,
        "reasons": selection.reasons,
        "rejected": selection.rejected,
    }
    ctx.event_log.append(
        "coordinator_restarted",
        reason=reason,
        restart_seq=selection.seq,
        restart_version=selection.version_id,
        restart_source=selection.source,
        snapshot_id=selection.snapshot_id,
    )
    return sel


def record_recovery_decision(
    ctx: DrillContext, worker_id: str, incarnation: int, *, restart_selection: dict[str, Any] | None = None
) -> dict[str, Any] | None:
    events = ctx.event_log.read()
    crashes = [
        e for e in events
        if e.get("event") == "crash_injected"
        and e.get("worker") == worker_id
        and e.get("incarnation") == incarnation
    ]
    if not crashes:
        return None
    seq = crashes[-1].get("seq")
    if seq is None or seq not in ctx.plans_by_seq:
        return None
    plan = ctx.plans_by_seq[seq]
    stores = {wid: LocalRecordStore(ctx.layout.worker_dir(wid)) for wid in ctx.worker_ids}
    restart_digest = restart_selection["param_digest"] if restart_selection else None
    decision = RecoveryPlanner(ctx.coord, ctx.layout).plan_for_version(
        plan,
        stores,
        shard_resolver=lambda sid: load_shard(ctx.layout.data_dir, sid),
        restart_param_digest=restart_digest,
    )
    doc = decision.to_dict()
    ctx.recovery_decisions.append(doc)
    ctx.event_log.append(
        "recovery_decision",
        worker=worker_id,
        incarnation=incarnation,
        version_id=decision.target_version_id,
        mode=decision.mode,
        reusable=decision.reusable_record_ids,
        recompute_slots=decision.recompute_slots,
    )
    return doc


def finalize_drill(ctx: DrillContext) -> DrillResult:
    events = ctx.event_log.read()
    counts: dict[str, int] = {}
    for e in events:
        counts[e["event"]] = counts.get(e["event"], 0) + 1

    stores = {wid: LocalRecordStore(ctx.layout.worker_dir(wid)) for wid in ctx.worker_ids}
    auditor = Auditor(ctx.layout, ctx.coord)
    report = auditor.run(stores, events, spec=ctx.spec, pooled_samples=ctx.samples)
    audit_path = report.save(ctx.layout, tag="drill")

    policy = GcPolicy(audit_window=ctx.cfg.gc_window)
    planner = GcPlanner(ctx.layout, ctx.coord, ctx.snapshots)
    decisions = planner.explain(policy)
    gc_text = planner.render_text(decisions, policy)

    gc_batch_dict = None
    post_report = None
    post_dict = None
    if ctx.cfg.run_gc:
        batch = GcExecutor(ctx.layout).execute(decisions, policy)
        gc_batch_dict = batch.to_dict()
        post_report = auditor.run(stores, events, spec=ctx.spec, pooled_samples=ctx.samples)
        post_report.save(ctx.layout, tag="post-gc")
        post_dict = post_report.to_dict()

    expected_crashes = sum(
        1 for e in events if e.get("event") == "crash_injected" and e.get("worker") == "w1"
    )
    max_seq = max((c.seq for c in ctx.coord.all_commits()), default=0)
    scenario_ok = max_seq >= ctx.cfg.rounds
    scenario_ok = scenario_ok and expected_crashes >= 2
    scenario_ok = scenario_ok and counts.get("receipt_dropped", 0) >= 1
    scenario_ok = scenario_ok and ack_count(ctx) >= ctx.cfg.rounds * ctx.cfg.n_workers

    ok = bool(report.ok and (post_report.ok if post_report is not None else True) and scenario_ok)
    result = DrillResult(
        ok=ok,
        workdir=str(ctx.layout.root),
        events=events,
        event_counts=counts,
        recovery_decisions=ctx.recovery_decisions,
        audit_text=report.render_text(),
        gc_text=gc_text,
        gc_batch=gc_batch_dict,
        audit_report=report.to_dict(),
        post_gc_audit_report=post_dict,
        audit_ok=report.ok,
        post_gc_audit_ok=post_report.ok if post_report is not None else True,
        restart_selection=getattr(ctx, "_restart_selection", None),
    )
    from .canon import atomic_write_json

    atomic_write_json(ctx.layout.audit_dir / "drill-result.json", result.to_dict())
    return result


# ---------------------------------------------------------------------------
# Real multiprocessing backend
# ---------------------------------------------------------------------------

def run_drill(cfg: DrillConfig) -> DrillResult:
    ctx = prepare_workdir(cfg)
    layout = ctx.layout
    event_log = ctx.event_log
    procs: dict[str, mp.Process] = {}
    incarnations: dict[str, int] = {}
    state = {"published": set(), "switch_sent": False, "stop_requested": False}
    t0 = time.time()
    deadline = t0 + cfg.deadline_seconds
    stop_deadline: float | None = None
    restart_selection: dict[str, Any] | None = None

    ctx._restart_selection = None  # type: ignore[attr-defined]

    def spawn(wid: str, incarnation: int) -> mp.Process:
        store = LocalRecordStore(layout.worker_dir(wid))
        store.write_incarnation(incarnation)
        p = mp.Process(
            target=worker_main,
            args=(wid, str(layout.root), str(layout.fault_plan_path()), incarnation),
            name=f"pointwise-{wid}-inc{incarnation}",
        )
        p.start()
        procs[wid] = p
        incarnations[wid] = incarnation
        return p

    for wid in ctx.worker_ids:
        spawn(wid, 1)

    error = ""
    try:
        while time.time() < deadline:
            # 1) ingress pump + commit side effects
            pump_reports(ctx)
            ctx.coord.deliver_pending_receipts(ctx.fault_plan, event_log)

            # 2) supervise worker processes
            for wid, p in list(procs.items()):
                if p.is_alive():
                    continue
                code = p.exitcode
                event_log.append(
                    "worker_exit", worker=wid, incarnation=incarnations[wid], exitcode=code
                )
                p.join(timeout=2)
                procs.pop(wid, None)
                if state["stop_requested"]:
                    continue
                # First w1 failure in the script: simulate coordinator restart
                # and produce the version-bound recovery decision before respawn.
                if wid == "w1" and incarnations.get(wid) == 1:
                    restart_selection = simulate_coordinator_restart(ctx, reason="w1 first crash")
                    ctx._restart_selection = restart_selection  # type: ignore[attr-defined]
                    record_recovery_decision(
                        ctx, wid, 1, restart_selection=restart_selection
                    )
                inc = incarnations.get(wid, 1) + 1
                event_log.append("worker_restarted", worker=wid, incarnation=inc)
                spawn(wid, inc)

            # 3) scripted progression
            drive_script(ctx, state)
            ctx.coord.deliver_pending_receipts(ctx.fault_plan, event_log)

            # 4) completion -> stop workers
            committed = max((c.seq for c in ctx.coord.all_commits()), default=0)
            if not state["stop_requested"] and committed >= cfg.rounds:
                if ack_count(ctx) >= cfg.rounds * cfg.n_workers:
                    for wid in ctx.worker_ids:
                        publish_stop(layout, wid)
                    state["stop_requested"] = True
                    stop_deadline = time.time() + 10.0
                    event_log.append("drill_stopping", reason="all rounds committed and acked")

            if state["stop_requested"]:
                alive = [wid for wid, p in procs.items() if p.is_alive()]
                if not alive:
                    break
                if stop_deadline is not None and time.time() > stop_deadline:
                    for p in procs.values():
                        if p.is_alive():
                            p.terminate()
                    for p in procs.values():
                        p.join(timeout=3)
                    event_log.append("drill_workers_terminated", reason="stop deadline")
                    break

            time.sleep(cfg.poll_interval)
    except Exception as exc:  # noqa: BLE001
        error = repr(exc)
        event_log.append("drill_error", error=error)
        raise
    finally:
        for p in procs.values():
            if p.is_alive():
                p.terminate()
                p.join(timeout=3)

    if time.time() >= deadline and not state["stop_requested"]:
        error = f"drill deadline {cfg.deadline_seconds}s exceeded"

    result = finalize_drill(ctx)
    result.restart_selection = restart_selection or getattr(ctx, "_restart_selection", None)
    if error:
        result.ok = False
        result.error = error
    if not result.ok and not error:
        result.error = "scenario invariants not satisfied; see audit text/events"
    return result


# ---------------------------------------------------------------------------
# Deterministic in-process backend
# ---------------------------------------------------------------------------

def run_inprocess_drill(cfg: DrillConfig, max_steps: int = 4000) -> DrillResult:
    ctx = prepare_workdir(cfg)
    layout = ctx.layout
    event_log = ctx.event_log
    state = {"published": set(), "switch_sent": False}
    agents: dict[str, WorkerAgent] = {}
    restart_selection: dict[str, Any] | None = None

    for wid in ctx.worker_ids:
        agent = WorkerAgent(
            wid, layout, fault_plan=ctx.fault_plan, incarnation=1,
            event_log=event_log, simulate=True,
        )
        agents[wid] = agent
        event_log.append("worker_started", worker=wid, incarnation=1, pid=os.getpid())

    steps = 0
    while steps < max_steps:
        steps += 1
        pump_reports(ctx)
        ctx.coord.deliver_pending_receipts(ctx.fault_plan, event_log)

        # Tick every agent once; collect crashes and recover after the full
        # sibling round of ticks so the recovery planner sees all fixed
        # contributions that exist at this step.
        crashed: list[tuple[str, int]] = []
        for wid in ctx.worker_ids:
            agent = agents[wid]
            try:
                agent.tick()
            except WorkerCrash:
                crashed.append((wid, agent.incarnation))

        for wid, old_inc in crashed:
            event_log.append(
                "worker_exit", worker=wid, incarnation=old_inc, exitcode="SIM_CRASH"
            )
            if wid == "w1" and old_inc == 1:
                restart_selection = simulate_coordinator_restart(
                    ctx, reason="w1 first crash (in-process)"
                )
                ctx._restart_selection = restart_selection  # type: ignore[attr-defined]
                record_recovery_decision(
                    ctx, wid, old_inc, restart_selection=restart_selection
                )
            new_inc = old_inc + 1
            event_log.append("worker_restarted", worker=wid, incarnation=new_inc)
            agents[wid] = WorkerAgent(
                wid, layout, fault_plan=ctx.fault_plan, incarnation=new_inc,
                event_log=event_log, simulate=True,
            )
            event_log.append("worker_started", worker=wid, incarnation=new_inc)

        drive_script(ctx, state)
        ctx.coord.deliver_pending_receipts(ctx.fault_plan, event_log)

        committed = max((c.seq for c in ctx.coord.all_commits()), default=0)
        if committed >= cfg.rounds and ack_count(ctx) >= cfg.rounds * cfg.n_workers:
            break

    result = finalize_drill(ctx)
    result.restart_selection = restart_selection
    if steps >= max_steps:
        result.ok = False
        result.error = f"in-process drill did not converge within {max_steps} ticks"
    return result
