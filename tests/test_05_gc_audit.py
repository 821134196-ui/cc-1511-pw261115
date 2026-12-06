"""Explainable GC gates, auditor tamper detection and fault reconciliation."""

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from helpers import make_config, fresh_context, prepare_workdir, run_plain_round, run_plain_training  # noqa: E402
from pointwise.audit import Auditor  # noqa: E402
from pointwise.canon import read_json  # noqa: E402
from pointwise.coordinator import Report  # noqa: E402
from pointwise.data import load_shard  # noqa: E402
from pointwise.faults import (  # noqa: E402
    DropReceiptRule,
    FaultPlan,
    default_drill_plan,
)
from pointwise.gc import GcExecutor, GcPlanner, GcPolicy  # noqa: E402
from pointwise.model import compute_shard_contribution  # noqa: E402
from pointwise.records import LocalRecordStore, build_record  # noqa: E402
from pointwise.recovery import pin_version  # noqa: E402
from pointwise.runtime import build_round_plan, run_inprocess_drill  # noqa: E402
from pointwise.worker import WorkerAgent  # noqa: E402


def check_map(report_dict: dict) -> dict[str, bool]:
    return {c["name"]: c["ok"] for c in report_dict["checks"]}


def stores_for(ctx):
    return {wid: LocalRecordStore(ctx.layout.worker_dir(wid)) for wid in ctx.worker_ids}


class TestGcPolicy(unittest.TestCase):
    def _trained(self, rounds=4, window=1):
        ctx = fresh_context(rounds=rounds, gc_window=window)
        run_plain_training(ctx, rounds)
        return ctx

    def test_four_gates_select_old_payloads_only(self):
        ctx = self._trained(4, window=1)
        policy = GcPolicy(audit_window=1)
        decisions = GcPlanner(ctx.layout, ctx.coord, ctx.snapshots).explain(policy)
        by_seq = {d.seq: d for d in decisions}
        self.assertEqual(set(by_seq), {1, 2, 3, 4})
        # Window=1 keeps the newest committed version (seq 4) payloads.
        self.assertTrue(by_seq[1].eligible)
        self.assertTrue(by_seq[2].eligible)
        self.assertTrue(by_seq[3].eligible)
        self.assertFalse(by_seq[4].eligible)
        self.assertTrue(by_seq[4].gate["inside_audit_window"])
        self.assertFalse(by_seq[3].gate["inside_audit_window"])
        # Every gate is populated and the rationale is human-readable Chinese.
        for d in decisions:
            self.assertIn("commit_ok", d.gate)
            self.assertIn("snapshot_cover", d.gate)
            self.assertIn("pinned", d.gate)
            self.assertTrue(d.explanation)
        text = GcPlanner(ctx.layout, ctx.coord, ctx.snapshots).render_text(decisions, policy)
        self.assertIn("快照", text)
        self.assertIn("审计窗口", text)
        self.assertIn("回收", text)
        self.assertIn("永久保留", policy.rule_text())

    def test_execute_deletes_payloads_but_keeps_metadata_and_wal(self):
        ctx = self._trained(4, window=1)
        policy = GcPolicy(audit_window=1)
        planner = GcPlanner(ctx.layout, ctx.coord, ctx.snapshots)
        decisions = planner.explain(policy)
        batch = GcExecutor(ctx.layout).execute(decisions, policy)
        # 3 eligible versions x 4 report payloads.
        self.assertEqual(batch.reclaimed_files, 12)
        self.assertGreater(batch.reclaimed_bytes, 0)

        for seq in (1, 2, 3):
            vid = ctx.plans_by_seq[seq].version_id
            reports_dir = ctx.layout.round_reports_dir(vid)
            self.assertFalse(reports_dir.exists(), "empty report dir should be removed")
            # Commit + commit log + receipts + round state survive.
            self.assertTrue(ctx.layout.commit_path(seq, vid).exists())
            self.assertTrue(ctx.layout.round_state_path(vid).exists())
            self.assertEqual(
                len(list(ctx.layout.round_receipts_dir(vid).glob("*.rcpt.json"))), 4
            )
        # Seq 4 payloads untouched.
        vid4 = ctx.plans_by_seq[4].version_id
        self.assertEqual(
            len(list(ctx.layout.round_reports_dir(vid4).glob("*.report.json"))), 4
        )
        self.assertEqual(len(ctx.coord.commit_log_entries()), 5)  # genesis + 4

        # GC ledger: one reclaim line per file + one batch_complete line.
        ledger = read_jsonl_safe(ctx.layout.gc_decisions_log)
        reclaims = [e for e in ledger if e.get("action") == "reclaim"]
        completes = [e for e in ledger if e.get("action") == "batch_complete"]
        self.assertEqual(len(reclaims), 12)
        self.assertEqual(len(completes), 1)
        for e in reclaims:
            self.assertTrue(e["sha256"].startswith("sha256:"))
            self.assertIn("gate", e)
            self.assertIn("rationale", e)
        self.assertTrue((ctx.layout.gc_batches_dir / f"{batch.batch_id}.json").exists())

        # All 16 worker WAL records (4 rounds x 4 workers) survive and scan valid.
        total_valid = 0
        for wid in ctx.worker_ids:
            scanned = LocalRecordStore(ctx.layout.worker_dir(wid)).scan()
            self.assertEqual(len(scanned), 4)
            total_valid += sum(1 for s in scanned if s.valid)
        self.assertEqual(total_valid, 16)

        # Post-GC audit recomputes every parameter from worker WAL fallbacks.
        report = Auditor(ctx.layout, ctx.coord).run(
            stores_for(ctx), ctx.event_log.read(), spec=ctx.spec, pooled_samples=ctx.samples
        )
        self.assertTrue(report.ok, msg=report.render_text())
        self.assertTrue(check_map(report.to_dict())["parameter_recomputation"])

    def test_gc_blocked_without_verified_snapshot(self):
        ctx = self._trained(2, window=2)
        # Remove all snapshots: the snapshot-coverage gate must block reclaim.
        import shutil

        shutil.rmtree(ctx.layout.snapshots_dir)
        decisions = GcPlanner(ctx.layout, ctx.coord, ctx.snapshots).explain(GcPolicy(audit_window=2))
        self.assertTrue(all(d.action == "RETAIN" for d in decisions))
        self.assertTrue(all(d.gate["snapshot_cover"] is None for d in decisions))
        self.assertTrue(any("快照是回收旧归约数据的前置条件" in r for d in decisions for r in d.reasons))
        # Payloads are still on disk.
        vid1 = ctx.plans_by_seq[1].version_id
        self.assertEqual(
            len(list(ctx.layout.round_reports_dir(vid1).glob("*.report.json"))), 4
        )

    def test_recovery_pin_blocks_reclaim(self):
        ctx = self._trained(4, window=1)
        vid1 = ctx.plans_by_seq[1].version_id
        pin_version(ctx.layout, vid1, "open recovery decision for r2 drill")
        decisions = GcPlanner(ctx.layout, ctx.coord, ctx.snapshots).explain(GcPolicy(audit_window=1))
        by_seq = {d.seq: d for d in decisions}
        self.assertFalse(by_seq[1].eligible)
        self.assertTrue(by_seq[1].gate["pinned"])
        self.assertTrue(any("pin" in r for r in by_seq[1].reasons))
        # Unpinned old versions remain reclaimable.
        self.assertTrue(by_seq[2].eligible)
        self.assertTrue(by_seq[3].eligible)

    def test_explain_is_idempotent_after_reclaim(self):
        ctx = self._trained(3, window=1)
        policy = GcPolicy(audit_window=1)
        planner = GcPlanner(ctx.layout, ctx.coord, ctx.snapshots)
        GcExecutor(ctx.layout).execute(planner.explain(policy), policy)
        again = planner.explain(policy)
        self.assertTrue(all(d.action == "RETAIN" for d in again))
        self.assertTrue(any("暂无可回收载荷" in d.explanation for d in again))


class TestAuditTamperDetection(unittest.TestCase):
    def _audited_ctx(self, rounds=2):
        ctx = fresh_context(rounds=rounds)
        run_plain_training(ctx, rounds)
        return ctx

    def test_audit_detects_committed_params_tamper(self):
        ctx = self._audited_ctx(2)
        c2 = ctx.coord.load_commit(2)
        p = ctx.layout.root / c2.params_file
        doc = read_json(p)
        doc["params"][0] += 0.012345
        from pointwise.canon import atomic_write_json

        atomic_write_json(p, doc)
        report = Auditor(ctx.layout, ctx.coord).run(
            stores_for(ctx), [], spec=ctx.spec, pooled_samples=ctx.samples
        )
        self.assertFalse(report.ok)
        cm = check_map(report.to_dict())
        self.assertFalse(cm["commit_chain"])
        self.assertFalse(cm["parameter_recomputation"])

    def test_audit_detects_shard_content_tamper(self):
        ctx = self._audited_ctx(2)
        shard_path = ctx.layout.data_dir / "shard-00.json"
        doc = read_json(shard_path)
        doc["samples"][0]["y"] += 50.0  # actual participating data changed
        from pointwise.canon import atomic_write_json

        atomic_write_json(shard_path, doc)
        report = Auditor(ctx.layout, ctx.coord).run(
            stores_for(ctx), [], spec=ctx.spec, pooled_samples=ctx.samples
        )
        self.assertFalse(report.ok)
        cm = check_map(report.to_dict())
        self.assertFalse(cm["participation_provenance"])

    def test_audit_detects_receipt_tamper(self):
        ctx = self._audited_ctx(1)
        rcpt = next(ctx.layout.rounds_dir.glob("*/receipts/*.rcpt.json"))
        doc = read_json(rcpt)
        doc["param_digest"] = "sha256:deadbeef-tampered"
        rcpt.write_text(json.dumps(doc), encoding="utf-8")
        report = Auditor(ctx.layout, ctx.coord).run(stores_for(ctx), [])
        self.assertFalse(report.ok)
        self.assertFalse(check_map(report.to_dict())["receipt_reconciliation"])


class TestLostReceiptCrossCheck(unittest.TestCase):
    def test_dropped_receipt_without_redelivery_fails_then_passes(self):
        faults = FaultPlan(drop_receipts=[DropReceiptRule(times=10, worker="w0", version_seq=1)])
        cfg = make_config(rounds=1, workers=4, faults=faults, run_gc=False)
        ctx = prepare_workdir(cfg)

        # Drive round 1 to commit with real WAL records, but skip the helper's
        # automatic receipt delivery.
        plan, _assigned, parent = build_round_plan(ctx, 1)
        parent_params = ctx.coord.load_params(parent)
        w0_rid = plan.record_id_for(plan.slots[0])
        for i, wid in enumerate(ctx.worker_ids):
            slot = plan.slots[i]
            shard = load_shard(ctx.layout.data_dir, slot.shard_id)
            rec = build_record(
                plan=plan, slot=slot,
                contribution=compute_shard_contribution(parent_params, shard.samples),
            )
            LocalRecordStore(ctx.layout.worker_dir(wid)).write_fixed(rec)
            outcome = ctx.coord.ingest_report(Report(record=rec).to_dict())
        self.assertTrue(outcome.committed)

        # First delivery scan: w0's receipt is dropped in transit (10 attempts).
        ctx.coord.deliver_pending_receipts(ctx.fault_plan)
        entries = read_jsonl_safe(ctx.layout.delivery_log)
        dropped = [e for e in entries if e.get("result") == "DROPPED"]
        self.assertEqual(len(dropped), 1)
        self.assertEqual(dropped[0]["record_id"], w0_rid)
        self.assertFalse((ctx.layout.worker_inbox_dir("w0") / f"{w0_rid}.rcpt.json").exists())
        # Other workers got theirs.
        self.assertEqual(len(list(ctx.layout.worker_inbox_dir("w1").glob("*.rcpt.json"))), 1)

        auditor = Auditor(ctx.layout, ctx.coord)
        report_bad = auditor.run(stores_for(ctx), [], spec=ctx.spec, pooled_samples=ctx.samples)
        self.assertFalse(report_bad.ok)
        receipt_check = next(c for c in report_bad.checks if c.name == "receipt_reconciliation")
        self.assertFalse(receipt_check.ok)
        self.assertTrue(
            any("never re-delivered after drop" in e for e in receipt_check.evidence["errors"])
        )

        # Later scan without the drop rule redelivers; w0 reconciles + acks.
        ctx.coord.deliver_pending_receipts(FaultPlan())
        self.assertTrue((ctx.layout.worker_inbox_dir("w0") / f"{w0_rid}.rcpt.json").exists())
        agent = WorkerAgent("w0", ctx.layout, FaultPlan(), 1, event_log=ctx.event_log, simulate=True)
        agent.reconcile_inbox()
        self.assertTrue(LocalRecordStore(ctx.layout.worker_dir("w0")).is_acked(w0_rid))

        report_good = auditor.run(stores_for(ctx), ctx.event_log.read(),
                                   spec=ctx.spec, pooled_samples=ctx.samples)
        self.assertTrue(report_good.ok, msg=report_good.render_text())


class TestCanonicalInprocessDrill(unittest.TestCase):
    def test_full_fault_script_converges_and_audits(self):
        cfg = make_config(
            rounds=4, workers=4, faults=default_drill_plan(), gc_window=1, run_gc=True
        )
        result = run_inprocess_drill(cfg)
        self.assertTrue(result.ok, msg=(result.error or "") + "\n" + result.audit_text)
        counts = result.event_counts
        self.assertEqual(counts.get("crash_injected", 0), 2)
        self.assertEqual(counts.get("receipt_dropped", 0), 1)
        self.assertGreaterEqual(counts.get("shard_switch_loaded", 0), 1)
        self.assertGreaterEqual(counts.get("recovery_decision", 0), 1)

        # Restart selection is bound to the version chain and prefers snapshot.
        sel = result.restart_selection
        self.assertIsNotNone(sel)
        self.assertEqual(sel["seq"], 1)
        self.assertEqual(sel["source"], "snapshot")
        self.assertTrue(sel["compatible"])

        # The r2 recovery decision chose REUSE_ALL from fixed WAL records.
        r2_decisions = [d for d in result.recovery_decisions if d["target_seq"] == 2]
        self.assertEqual(len(r2_decisions), 1)
        self.assertEqual(r2_decisions[0]["mode"], "REUSE_ALL")
        self.assertEqual(len(r2_decisions[0]["reusable_record_ids"]), 4)
        self.assertEqual(r2_decisions[0]["recompute_slots"], [])

        cm = check_map(result.audit_report)
        for name in (
            "commit_chain",
            "parameter_recomputation",
            "participation_provenance",
            "receipt_reconciliation",
            "late_report_after_shard_switch",
            "second_failure_reconciled",
        ):
            self.assertTrue(cm[name], msg=f"hard check {name} failed")
        self.assertTrue(result.audit_ok)
        self.assertTrue(result.post_gc_audit_ok)
        self.assertIsNotNone(result.gc_batch)
        self.assertEqual(result.gc_batch["reclaimed_files"], 12)  # seqs 1..3 x 4, window=1

        # Result artifact persisted by finalize.
        self.assertTrue(Path(result.workdir, "coord", "audit", "drill-result.json").exists())


def read_jsonl_safe(path: Path):
    from pointwise.canon import read_jsonl

    return read_jsonl(path)


if __name__ == "__main__":
    unittest.main()
