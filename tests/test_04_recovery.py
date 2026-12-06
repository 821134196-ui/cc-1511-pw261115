"""Recovery planner: reuse vs recompute decisions and version-bound restart."""

import shutil
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from helpers import build_round_plan, fresh_context, run_plain_round, run_plain_training  # noqa: E402
from pointwise.audit import Auditor  # noqa: E402
from pointwise.coordinator import Coordinator  # noqa: E402
from pointwise.data import load_shard  # noqa: E402
from pointwise.model import compute_shard_contribution  # noqa: E402
from pointwise.records import LocalRecordStore, build_record  # noqa: E402
from pointwise.recovery import (  # noqa: E402
    MODE_ALREADY_COMMITTED,
    MODE_REUSE_ALL,
    MODE_REUSE_PARTIAL,
    MODE_RECOMPUTE_ALL,
    RecoveryPlanner,
    pin_version,
    select_restart_point,
)
from pointwise.snapshot import SnapshotManager  # noqa: E402


def write_wal_only(ctx, seq, wids=None):
    """Compute + fix records for a round without sending reports."""
    plan, _assigned, parent = build_round_plan(ctx, seq)
    params = ctx.coord.load_params(parent)
    stores = {}
    for i, wid in enumerate(ctx.worker_ids):
        if wids is not None and wid not in wids:
            continue
        slot = plan.slots[i]
        shard = load_shard(ctx.layout.data_dir, slot.shard_id)
        rec = build_record(
            plan=plan, slot=slot,
            contribution=compute_shard_contribution(params, shard.samples),
        )
        store = LocalRecordStore(ctx.layout.worker_dir(wid))
        store.write_fixed(rec)
        stores[wid] = store
    return plan, stores


def planner_for(ctx):
    return RecoveryPlanner(ctx.coord, ctx.layout)


class TestRecoveryDecisions(unittest.TestCase):
    def test_reuse_all_valid_wal_records(self):
        ctx = fresh_context(rounds=2)
        run_plain_round(ctx, 1)  # commit + snapshot at seq 1
        selection = select_restart_point(ctx.coord, ctx.snapshots, ctx.spec.schema_digest())
        self.assertEqual(selection.seq, 1)
        self.assertEqual(selection.source, "snapshot")
        plan, stores = write_wal_only(ctx, 2)
        decision = planner_for(ctx).plan_for_version(
            plan, stores,
            shard_resolver=lambda sid: load_shard(ctx.layout.data_dir, sid),
            restart_param_digest=selection.param_digest,
        )
        self.assertEqual(decision.mode, MODE_REUSE_ALL)
        self.assertEqual(len(decision.reusable_record_ids), 4)
        self.assertEqual(decision.recompute_slots, [])
        for sd in decision.slot_decisions:
            self.assertEqual(sd.action, "REUSE_FIXED")
            self.assertEqual(sd.source, "worker_wal")

    def test_partial_reuse_when_one_invalid_and_one_missing(self):
        ctx = fresh_context(rounds=2)
        run_plain_round(ctx, 1)
        plan, stores = write_wal_only(ctx, 2)
        # Tamper w1's fixed record -> invalid.
        w1_store = stores["w1"]
        scanned = w1_store.find_for_version_slot(plan.version_id, "w1", 1)
        path = scanned.path
        doc = __import__("json").loads(path.read_text())
        doc["contribution"]["sum_grad"][0] += 9.9
        path.write_text(__import__("json").dumps(doc))
        # Remove w3's record entirely -> no fixed contribution.
        w3_scanned = stores["w3"].find_for_version_slot(plan.version_id, "w3", 3)
        w3_scanned.path.unlink()
        decision = planner_for(ctx).plan_for_version(
            plan, stores,
            shard_resolver=lambda sid: load_shard(ctx.layout.data_dir, sid),
        )
        self.assertEqual(decision.mode, MODE_REUSE_PARTIAL)
        self.assertEqual(sorted(decision.recompute_slots), [1, 3])
        w1_decision = next(sd for sd in decision.slot_decisions if sd.worker_id == "w1")
        w3_decision = next(sd for sd in decision.slot_decisions if sd.worker_id == "w3")
        self.assertEqual(w1_decision.action, "RECOMPUTE")
        self.assertEqual(w3_decision.action, "RECOMPUTE")
        self.assertTrue(any("checksum" in r or "invalid" in r for r in w1_decision.reasons))
        self.assertTrue(any("no fixed local record" in r for r in w3_decision.reasons))
        # Decision persisted for explainability.
        self.assertTrue((ctx.layout.recovery_dir / f"decision-{plan.version_id}.json").exists())

    def test_stale_base_forces_whole_round_recompute(self):
        ctx = fresh_context(rounds=2)
        run_plain_round(ctx, 1)
        plan, stores = write_wal_only(ctx, 2)
        genesis_digest = ctx.coord._genesis_digest()
        decision = planner_for(ctx).plan_for_version(
            plan, stores, restart_param_digest=genesis_digest
        )
        self.assertEqual(decision.mode, MODE_RECOMPUTE_ALL)
        self.assertTrue(decision.force_recompute)
        self.assertEqual(len(decision.recompute_slots), 4)
        self.assertTrue(any("stale" in r for r in decision.rationale))

    def test_force_recompute_policy(self):
        ctx = fresh_context(rounds=2)
        run_plain_round(ctx, 1)
        plan, _stores = write_wal_only(ctx, 2)
        decision = planner_for(ctx).plan_for_version(plan, _stores, force_recompute=True)
        self.assertEqual(decision.mode, MODE_RECOMPUTE_ALL)
        self.assertTrue(decision.force_recompute)

    def test_committed_version_is_no_action(self):
        ctx = fresh_context(rounds=2)
        run_plain_training(ctx, 2)
        plan = ctx.plans_by_seq[2]
        decision = planner_for(ctx).plan_for_version(plan, {})
        self.assertEqual(decision.mode, MODE_ALREADY_COMMITTED)
        self.assertEqual(len(decision.reusable_record_ids), 4)


class TestRestartSelection(unittest.TestCase):
    def test_new_coordinator_instance_selects_latest_snapshot(self):
        ctx = fresh_context(rounds=3)
        run_plain_training(ctx, 3)
        reopened_coord = Coordinator(ctx.layout)
        reopened_snaps = SnapshotManager(ctx.layout)
        selection = select_restart_point(
            reopened_coord, reopened_snaps, ctx.spec.schema_digest()
        )
        self.assertEqual(selection.seq, 3)
        self.assertEqual(selection.source, "snapshot")
        self.assertIsNotNone(selection.snapshot_id)
        self.assertEqual(len(selection.params), ctx.spec.dim)
        # The next plan must bind its base to the selected digest.
        plan, _assigned, parent = build_round_plan(ctx, 4)
        self.assertEqual(plan.base_param_digest, selection.param_digest)
        self.assertEqual(parent.param_digest, selection.param_digest)

    def test_schema_mismatch_is_rejected(self):
        ctx = fresh_context(rounds=2)
        run_plain_training(ctx, 2)
        selection = select_restart_point(
            ctx.coord, ctx.snapshots, expected_model_schema="sha256:totally-different"
        )
        self.assertFalse(selection.compatible)
        self.assertTrue(any("schema mismatch" in r.get("reason", "") for r in selection.rejected))

    def test_chain_gap_stops_selection_at_last_good(self):
        ctx = fresh_context(rounds=3)
        run_plain_training(ctx, 3)
        # Remove the seq-2 commit file to create a chain gap.
        c2 = ctx.coord.load_commit(2)
        ctx.layout.commit_path(2, c2.version_id).unlink()
        selection = select_restart_point(ctx.coord, ctx.snapshots, ctx.spec.schema_digest())
        self.assertEqual(selection.seq, 1)
        self.assertTrue(any("gap" in r["reason"] or "parent" in r["reason"]
                            for r in selection.rejected))

    def test_pin_is_visible_to_gc_inputs(self):
        ctx = fresh_context(rounds=1)
        run_plain_training(ctx, 1)
        pin = pin_version(ctx.layout, ctx.plans_by_seq[1].version_id, "test")
        self.assertTrue(pin.exists())
        from pointwise.recovery import pinned_versions

        self.assertIn(ctx.plans_by_seq[1].version_id, pinned_versions(ctx.layout))


class TestAuditAfterReuse(unittest.TestCase):
    def test_full_plain_training_audits_clean(self):
        ctx = fresh_context(rounds=4)
        run_plain_training(ctx, 4)
        stores = {wid: LocalRecordStore(ctx.layout.worker_dir(wid)) for wid in ctx.worker_ids}
        report = Auditor(ctx.layout, ctx.coord).run(
            stores, events=[], spec=ctx.spec, pooled_samples=ctx.samples
        )
        self.assertTrue(report.ok, msg=report.render_text())
        names = {c.name: c.ok for c in report.checks}
        self.assertTrue(names["commit_chain"])
        self.assertTrue(names["parameter_recomputation"])
        self.assertTrue(names["participation_provenance"])


if __name__ == "__main__":
    unittest.main()
