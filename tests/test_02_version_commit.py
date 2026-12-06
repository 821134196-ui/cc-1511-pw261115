"""Version binding and coordinator commit/idempotency semantics."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from helpers import build_round_plan, fresh_context, run_plain_round  # noqa: E402
from pointwise.canon import digest  # noqa: E402
from pointwise.coordinator import (  # noqa: E402
    ALREADY_COMMITTED,
    COMMITTED,
    WAITING,
    Coordinator,
    ProtocolError,
    Report,
)
from pointwise.data import load_shard  # noqa: E402
from pointwise.model import compute_shard_contribution  # noqa: E402
from pointwise.records import LocalRecordStore, build_record  # noqa: E402
from pointwise.version import build_plan  # noqa: E402


class TestVersionBinding(unittest.TestCase):
    def test_plan_digest_binds_everything(self):
        ctx = fresh_context(rounds=1)
        shards = ctx.shards[:4]
        base = ctx.coord._genesis_digest()
        kw = dict(seq=1, base_param_digest=base, model_schema=ctx.spec.schema_digest(),
                  worker_ids=ctx.worker_ids, shards=shards, lr=ctx.spec.lr)
        p1 = build_plan(**kw)
        p2 = build_plan(**kw)
        self.assertEqual(p1.plan_digest, p2.plan_digest)
        self.assertEqual(p1.version_id, p2.version_id)

        # Different base params -> different version identity.
        p_base = build_plan(**{**kw, "base_param_digest": "sha256:deadbeef"})
        self.assertNotEqual(p_base.plan_digest, p1.plan_digest)

        # Different worker->shard composition -> different version.
        swapped = list(reversed(shards))
        p_comp = build_plan(**{**kw, "shards": swapped})
        self.assertNotEqual(p_comp.plan_digest, p1.plan_digest)

        # Different shard content fingerprint (different data) -> different.
        from pointwise.data import Shard

        tampered = [
            Shard(s.shard_id, "sha256:0" + s.fingerprint[7:], s.n_samples, s.samples)
            for s in shards
        ]
        p_data = build_plan(**{**kw, "shards": tampered})
        self.assertNotEqual(p_data.plan_digest, p1.plan_digest)

        # Different lr / schema -> different.
        self.assertNotEqual(build_plan(**{**kw, "lr": 0.1}).plan_digest, p1.plan_digest)
        self.assertNotEqual(
            build_plan(**{**kw, "model_schema": "sha256:other"}).plan_digest, p1.plan_digest
        )

    def test_record_id_stable_across_recompute(self):
        ctx = fresh_context(rounds=1)
        outcome = run_plain_round(ctx, 1)
        self.assertTrue(outcome.committed)
        plan = ctx.plans_by_seq[1]
        slot = plan.slots[0]
        rid = plan.record_id_for(slot)
        store = LocalRecordStore(ctx.layout.worker_dir("w0"))
        scanned = store.find_for_version_slot(plan.version_id, "w0", 0)
        self.assertIsNotNone(scanned)
        self.assertEqual(scanned.record.record_id, rid)
        # Rebuilding the same contribution yields the same sealed record id.
        shard = load_shard(ctx.layout.data_dir, slot.shard_id)
        params = ctx.coord.load_params(ctx.coord.load_commit(0))
        contrib = compute_shard_contribution(params, shard.samples)
        rec2 = build_record(plan=plan, slot=slot, contribution=contrib)
        self.assertEqual(rec2.record_id, rid)
        self.assertEqual(rec2.contribution_digest, scanned.record.contribution_digest)


class TestCoordinatorCommit(unittest.TestCase):
    def test_round_transitions_waiting_then_committed_and_chain(self):
        ctx = fresh_context(rounds=2)
        plan, _assigned, parent = build_round_plan(ctx, 1)
        parent_params = ctx.coord.load_params(parent)
        outcomes = []
        for i, wid in enumerate(ctx.worker_ids):
            slot = plan.slots[i]
            shard = load_shard(ctx.layout.data_dir, slot.shard_id)
            contrib = compute_shard_contribution(parent_params, shard.samples)
            rec = build_record(plan=plan, slot=slot, contribution=contrib)
            LocalRecordStore(ctx.layout.worker_dir(wid)).write_fixed(rec)
            out = ctx.coord.ingest_report(Report(record=rec).to_dict())
            outcomes.append(out)
            if i < len(ctx.worker_ids) - 1:
                self.assertEqual(out.status, WAITING)
                self.assertEqual(len(out.missing_slots), len(ctx.worker_ids) - i - 1)
            else:
                self.assertEqual(out.status, COMMITTED)
                self.assertIsNotNone(out.commit)
        commit = outcomes[-1].commit
        self.assertEqual(commit.seq, 1)
        self.assertEqual(len(commit.manifest), 4)
        self.assertTrue(commit.verify_checksum())
        # Commit chain file has genesis + round 1.
        entries = ctx.coord.commit_log_entries()
        self.assertEqual([e["seq"] for e in entries], [0, 1])
        # Receipts durable for every record.
        for ref in commit.manifest:
            rp = ctx.layout.round_receipts_dir(plan.version_id) / f"{ref['record_id']}.rcpt.json"
            self.assertTrue(rp.exists())

    def test_duplicate_and_late_report_after_commit_idempotent(self):
        ctx = fresh_context(rounds=1)
        outcome = run_plain_round(ctx, 1)
        commit = outcome.commit
        plan = ctx.plans_by_seq[1]
        rid = commit.manifest[0]["record_id"]
        rec = LocalRecordStore(ctx.layout.worker_dir("w0")).load(rid)
        # Re-deliver the same report after commit (e.g. late after shard switch).
        again = ctx.coord.ingest_report(Report(record=rec, attempt=2, source="late").to_dict())
        self.assertEqual(again.status, ALREADY_COMMITTED)
        self.assertEqual(again.commit.commit_checksum, commit.commit_checksum)
        # Duplicate during collection is accepted as duplicate without re-commit.
        ctx2 = fresh_context(rounds=1)
        p2, _, parent2 = build_round_plan(ctx2, 1)
        params2 = ctx2.coord.load_params(parent2)
        slot = p2.slots[0]
        shard = load_shard(ctx2.layout.data_dir, slot.shard_id)
        rec2 = build_record(
            plan=p2, slot=slot,
            contribution=compute_shard_contribution(params2, shard.samples),
        )
        ctx2.coord.ingest_report(Report(record=rec2).to_dict())
        dup = ctx2.coord.ingest_report(Report(record=rec2, attempt=2).to_dict())
        self.assertIn(dup.status, {"DUPLICATE", "WAITING"})

    def test_reject_wrong_version_binding(self):
        ctx = fresh_context(rounds=1)
        plan, _assigned, parent = build_round_plan(ctx, 1)
        params = ctx.coord.load_params(parent)
        slot = plan.slots[0]
        shard = load_shard(ctx.layout.data_dir, slot.shard_id)
        rec = build_record(
            plan=plan, slot=slot,
            contribution=compute_shard_contribution(params, shard.samples),
        )
        # Tamper the shard fingerprint carried by the record -> rejected.
        import dataclasses

        bad = dataclasses.replace(rec, data_fingerprint="sha256:tampered",
                                  checksum="")
        bad = bad.sealed()
        with self.assertRaises(ProtocolError):
            ctx.coord.ingest_report(Report(record=bad).to_dict())

        # Unknown version entirely.
        bad_version = dataclasses.replace(rec, version_id="r9999-deadbeef",
                                         plan_digest="sha256:" + "a" * 64,
                                         checksum="").sealed()
        with self.assertRaises(ProtocolError):
            ctx.coord.ingest_report(Report(record=bad_version).to_dict())

    def test_coordinator_reopen_reconstructs_chain(self):
        ctx = fresh_context(rounds=2)
        run_plain_round(ctx, 1)
        run_plain_round(ctx, 2)
        # Simulate coordinator process restart: new instance over same files.
        reopened = Coordinator(ctx.layout)
        commits = reopened.all_commits()
        self.assertEqual([c.seq for c in commits], [0, 1, 2])
        for c in commits:
            self.assertTrue(c.verify_checksum())
        params = reopened.load_params(reopened.load_commit(2))
        self.assertEqual(digest({"params": [float(v) for v in params]}),
                         reopened.load_commit(2).param_digest)


if __name__ == "__main__":
    unittest.main()
