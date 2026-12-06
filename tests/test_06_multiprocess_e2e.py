"""Real CPU multi-process end-to-end drill (forked OS workers + SIGKILL).

This test is the strongest acceptance check: it launches genuine worker
processes via multiprocessing, injects the canonical fault script (lost receipt,
w1 killed twice, coordinator restart reconstructed from disk, shard switch
before the late r2 report), and then independently re-derives the final
parameters with a plain naive reference loop over the deterministic round
permutations and the immutable shard files.
"""

import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pointwise.audit import Auditor  # noqa: E402
from pointwise.canon import read_jsonl  # noqa: E402
from pointwise.coordinator import Coordinator  # noqa: E402
from pointwise.data import load_shard, shard_assignment_permutation  # noqa: E402
from pointwise.model import ModelSpec, init_params  # noqa: E402
from pointwise.records import LocalRecordStore  # noqa: E402
from pointwise.runtime import DrillConfig, run_drill  # noqa: E402
from pointwise.store import Layout  # noqa: E402


def naive_reference_final_params(root: str | Path) -> list[float]:
    """Independent plain-Python SGD replay over the versioned permutations.

    Deliberately does NOT call the production reducer: it walks the shard
    files through each round's deterministic worker->shard permutation and
    accumulates the raw SSE gradient with ordinary nested loops.
    """
    layout = Layout(root)
    cfg = layout.read_config()
    seed = int(cfg["seed"])
    n_features = int(cfg["n_features"])
    lr = float(cfg["lr"])
    rounds = int(cfg["rounds"])
    n_workers = int(cfg["n_workers"])
    n_shards = int(cfg["n_shards"])
    dim = n_features + 1

    params = init_params(ModelSpec(n_features=n_features, lr=lr), seed=seed)
    for seq in range(1, rounds + 1):
        perm = shard_assignment_permutation(seq, n_workers, n_shards, seed)
        grad = [0.0] * dim
        total = 0
        for shard_idx in perm:  # slot order == worker index order
            shard = load_shard(layout.data_dir, f"shard-{shard_idx:02d}")
            for sample in shard.samples:
                x = [float(v) for v in sample["x"]]
                y = float(sample["y"])
                pred = sum(params[j] * x[j] for j in range(n_features)) + params[n_features]
                err = pred - y
                for j in range(n_features):
                    grad[j] += 2.0 * err * x[j]
                grad[n_features] += 2.0 * err
                total += 1
        params = [p - lr * (g / total) for p, g in zip(params, grad)]
    return params


class TestRealMultiprocessDrill(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.workdir = tempfile.mkdtemp(prefix="pw-mp-e2e-")
        cfg = DrillConfig(
            workdir=cls.workdir,
            n_workers=4,
            n_shards=4,
            rounds=4,
            gc_window=1,
            run_gc=True,
            deadline_seconds=150.0,
        )
        cls.result = run_drill(cfg)

    def test_drill_result_ok(self):
        self.assertTrue(
            self.result.ok,
            msg=f"error={self.result.error!r}\n{self.result.audit_text[-4000:]}",
        )
        self.assertEqual(self.result.error, "")

    def test_two_second_failures_and_lost_receipt(self):
        counts = self.result.event_counts
        self.assertEqual(counts.get("crash_injected", 0), 2)
        w1_crashes = [
            e for e in self.result.events
            if e.get("event") == "crash_injected" and e.get("worker") == "w1"
        ]
        self.assertEqual([e.get("incarnation") for e in w1_crashes], [1, 2])
        self.assertGreaterEqual(counts.get("receipt_dropped", 0), 1)
        # Real processes actually ran (worker_started carries OS pids).
        starts = [e for e in self.result.events if e.get("event") == "worker_started"]
        self.assertGreaterEqual(len(starts), 6)  # 4 inc1 + w1 inc2 + w1 inc3
        self.assertTrue(all(isinstance(e.get("pid"), int) for e in starts))
        # No drill-level error event.
        self.assertNotIn("drill_error", self.result.event_counts)

    def test_restart_selection_bound_to_version(self):
        sel = self.result.restart_selection
        self.assertIsNotNone(sel)
        self.assertEqual(sel["seq"], 1)
        self.assertEqual(sel["source"], "snapshot")
        self.assertTrue(sel["compatible"])
        self.assertTrue(sel["snapshot_id"].startswith("snap-000001-"))

    def test_r2_recovery_chose_reuse_all(self):
        r2 = [d for d in self.result.recovery_decisions if d["target_seq"] == 2]
        self.assertEqual(len(r2), 1)
        self.assertEqual(r2[0]["mode"], "REUSE_ALL")
        self.assertEqual(len(r2[0]["reusable_record_ids"]), 4)
        self.assertEqual(r2[0]["recompute_slots"], [])
        # Every slot reuses a fixed contribution. In the real backend the parent
        # pump may already have ingested the three healthy siblings' reports,
        # while the crashed w1 slot is only in its worker WAL — both sources
        # are trustworthy and explicitly recorded per slot.
        self.assertTrue(all(sd["action"] == "REUSE_FIXED" for sd in r2[0]["slot_decisions"]))
        sources = {sd["source"] for sd in r2[0]["slot_decisions"]}
        self.assertTrue(sources <= {"coordinator_report", "worker_wal"})
        w1_slot = next(sd for sd in r2[0]["slot_decisions"] if sd["worker_id"] == "w1")
        self.assertEqual(w1_slot["source"], "worker_wal")

    def test_all_hard_audits_pass_after_gc(self):
        cm = {c["name"]: c["ok"] for c in self.result.audit_report["checks"]}
        for name in (
            "commit_chain",
            "parameter_recomputation",
            "participation_provenance",
            "receipt_reconciliation",
            "late_report_after_shard_switch",
            "second_failure_reconciled",
        ):
            self.assertTrue(cm.get(name), msg=f"{name} failed: {self.result.audit_text}")
        self.assertTrue(self.result.audit_ok)
        self.assertTrue(self.result.post_gc_audit_ok)
        post_cm = {c["name"]: c["ok"] for c in self.result.post_gc_audit_report["checks"]}
        self.assertTrue(post_cm["parameter_recomputation"])
        self.assertTrue(post_cm["participation_provenance"])

    def test_gc_ledger_and_result_artifacts(self):
        root = Path(self.workdir)
        self.assertTrue((root / "coord" / "audit" / "drill-result.json").exists())
        ledger = root / "coord" / "gc" / "decisions.jsonl"
        self.assertTrue(ledger.exists())
        ledger_entries = read_jsonl(ledger)
        reclaim = [e for e in ledger_entries if e.get("action") == "reclaim"]
        self.assertEqual(len(reclaim), 12)  # seq 1..3 x 4 payloads, window=1
        self.assertTrue(all(e.get("sha256", "").startswith("sha256:") for e in reclaim))
        batch = self.result.gc_batch
        self.assertEqual(batch["reclaimed_files"], 12)
        self.assertTrue((root / "coord" / "gc" / "batches" / f"{batch['batch_id']}.json").exists())
        # Permanent metadata survived.
        coord = Coordinator(Layout(root))
        self.assertEqual([c.seq for c in coord.all_commits()], [0, 1, 2, 3, 4])
        for wid in ("w0", "w1", "w2", "w3"):
            scanned = LocalRecordStore(root / "worker_dirs" / wid).scan()
            self.assertEqual(len(scanned), 4)
            self.assertTrue(all(s.valid for s in scanned))

    def test_committed_params_match_independent_naive_reference(self):
        root = Path(self.workdir)
        coord = Coordinator(Layout(root))
        final_commit = coord.load_commit(4)
        committed = [float(v) for v in coord.load_params(final_commit)]
        reference = naive_reference_final_params(root)
        self.assertEqual(len(committed), len(reference))
        max_diff = max(abs(a - b) for a, b in zip(committed, reference))
        self.assertLess(max_diff, 1e-9, msg=f"max param diff vs naive reference = {max_diff:.3e}")

    def test_cli_audit_command_passes_on_real_workdir(self):
        # The standalone auditor (fresh process, reconstructing everything from
        # disk) must also reconcile the real drill workdir after GC.
        import subprocess

        env = os.environ.copy()
        env["PYTHONPATH"] = "/workspace" + os.pathsep + env.get("PYTHONPATH", "")
        proc = subprocess.run(
            [sys.executable, "-m", "pointwise", "audit", self.workdir],
            cwd="/workspace", env=env, capture_output=True, text=True, timeout=120,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
        self.assertIn("全部硬性核对通过", proc.stdout)


if __name__ == "__main__":
    unittest.main()
