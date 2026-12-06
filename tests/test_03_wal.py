"""Worker local record WAL: durability ordering, checksums, scan and acks."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pointwise.canon import read_json  # noqa: E402
from pointwise.records import LocalRecordStore, build_record  # noqa: E402
from helpers import fresh_context  # noqa: E402
from pointwise.data import load_shard  # noqa: E402
from pointwise.model import compute_shard_contribution  # noqa: E402
from helpers import build_round_plan  # noqa: E402


class TestLocalRecordStore(unittest.TestCase):
    def _fixed_record(self, ctx, seq=1, wid="w0"):
        plan, _assigned, parent = build_round_plan(ctx, seq)
        i = ctx.worker_ids.index(wid)
        slot = plan.slots[i]
        params = ctx.coord.load_params(parent)
        shard = load_shard(ctx.layout.data_dir, slot.shard_id)
        contrib = compute_shard_contribution(params, shard.samples)
        return plan, slot, build_record(plan=plan, slot=slot, contribution=contrib)

    def test_fixed_record_is_durable_and_sealed(self):
        ctx = fresh_context(rounds=1)
        plan, slot, rec = self._fixed_record(ctx)
        store = LocalRecordStore(ctx.layout.worker_dir("w0"))
        path = store.write_fixed(rec)
        self.assertTrue(path.exists())
        on_disk = read_json(path)
        self.assertEqual(on_disk["record_id"], rec.record_id)
        self.assertTrue(rec.verify_checksum())
        scanned = store.scan()
        self.assertEqual(len(scanned), 1)
        self.assertTrue(scanned[0].valid)

    def test_tampered_record_detected_by_scan(self):
        ctx = fresh_context(rounds=1)
        _plan, _slot, rec = self._fixed_record(ctx)
        store = LocalRecordStore(ctx.layout.worker_dir("w0"))
        path = store.write_fixed(rec)
        # Corrupt the contribution payload on disk (simulate torn write / bit rot).
        doc = read_json(path)
        doc["contribution"]["sum_grad"][0] += 1.0
        path.write_text(json.dumps(doc), encoding="utf-8")
        scanned = store.scan()
        self.assertEqual(len(scanned), 1)
        self.assertFalse(scanned[0].valid)
        self.assertTrue(any("checksum" in e or "digest" in e for e in scanned[0].errors))
        # Quarantine keeps evidence.
        q = store.quarantine(scanned[0], "test tamper")
        self.assertTrue(q.exists())

    def test_ack_and_pending_lifecycle(self):
        ctx = fresh_context(rounds=1)
        _plan, _slot, rec = self._fixed_record(ctx)
        store = LocalRecordStore(ctx.layout.worker_dir("w0"))
        store.write_fixed(rec)
        self.assertEqual(len(store.pending_records()), 1)
        fake_receipt = {"record_id": rec.record_id, "commit_checksum": "sha256:x"}
        store.mark_acked(rec.record_id, fake_receipt)
        self.assertTrue(store.is_acked(rec.record_id))
        self.assertEqual(store.pending_records(), [])
        self.assertIn(rec.record_id, store.acked_ids())

    def test_unsealed_record_refused(self):
        ctx = fresh_context(rounds=1)
        plan, slot, rec = self._fixed_record(ctx)
        unsealed = type(rec)(**{**rec.to_dict(), "checksum": ""})
        store = LocalRecordStore(ctx.layout.worker_dir("w0"))
        with self.assertRaises(ValueError):
            store.write_fixed(unsealed)

    def test_incarnation_persistence(self):
        with tempfile.TemporaryDirectory() as td:
            store = LocalRecordStore(Path(td) / "w9")
            self.assertEqual(store.read_incarnation(), 1)
            store.write_incarnation(3)
            self.assertEqual(store.read_incarnation(), 3)


if __name__ == "__main__":
    unittest.main()
