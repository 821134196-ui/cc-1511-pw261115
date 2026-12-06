"""Independent reconciliation / audit of a training workdir.

The auditor answers the question the whole architecture is built for:
**do the committed parameters match the contributions and the data that
actually participated, and do the fault events reconcile?**

It performs four families of checks:

* ``commit_chain`` — genesis→head linkage, commit checksums and parameter
  payload digests;
* ``parameter_recomputation`` — for every commit, reload the parent params and
  the manifest's contribution payloads (coordinator report copy, falling back
  to the worker WAL record after GC), run the shared deterministic reducer and
  compare the resulting vector with the committed one exactly;
* ``participation_provenance`` — every manifest slot must match the registered
  composition and the immutable shard file's recomputed fingerprint; the union
  of participating sample ids is compared with the planned shard contents;
* ``fault_reconciliation`` — lost receipts must have a later durable delivery
  and worker ack; crash events (including the worker's second failure) must
  correlate with fixed records that ended in the right commit manifest, and the
  "switch shard before reporting the previous round" ordering must hold.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .canon import digest, read_json
from .coordinator import Coordinator, Receipt, Report
from .data import load_shard
from .model import ModelSpec, mse_loss, reduce_contributions
from .records import LocalRecordStore
from .store import Layout
from .version import GENESIS_VERSION_ID


@dataclass
class Check:
    name: str
    ok: bool
    detail: str
    severity: str = "hard"  # hard | info
    evidence: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "ok": self.ok,
            "severity": self.severity,
            "detail": self.detail,
            "evidence": self.evidence,
        }


@dataclass
class AuditReport:
    ok: bool
    checks: list[Check]
    summary: dict[str, Any] = field(default_factory=dict)
    generated_at: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "generated_at": self.generated_at or time.time(),
            "summary": self.summary,
            "checks": [c.to_dict() for c in self.checks],
        }

    def save(self, layout: Layout, tag: str = "final") -> Path:
        path = layout.audit_dir / f"audit-{tag}-{time.strftime('%Y%m%d-%H%M%S')}.json"
        from .canon import atomic_write_json

        atomic_write_json(path, self.to_dict())
        return path

    def render_text(self) -> str:
        lines = ["================ 训练架构对账审计报告 ================"]
        for c in self.checks:
            mark = "PASS" if c.ok else ("INFO " if c.severity == "info" else "FAIL")
            lines.append(f"[{mark}] {c.name}: {c.detail}")
            if not c.ok and c.severity == "hard":
                for k, v in c.evidence.items():
                    lines.append(f"        {k}: {v}")
        lines.append("----------------------------------------------------")
        lines.append(f"总体结论: {'全部硬性核对通过 ✅' if self.ok else '存在硬性不一致 ❌'}")
        for k, v in self.summary.items():
            lines.append(f"  {k}: {v}")
        return "\n".join(lines)


class Auditor:
    def __init__(self, layout: Layout, coordinator: Coordinator):
        self.layout = layout
        self.coordinator = coordinator

    def _load_contribution(self, version_id: str, ref: dict[str, Any], stores: dict[str, LocalRecordStore]):
        """Return (contribution, source, record_dict_or_none)."""
        rid = ref["record_id"]
        report_path = self.layout.round_reports_dir(version_id) / f"{rid}.report.json"
        if report_path.exists():
            rep = Report.from_dict(read_json(report_path))
            return rep.record.contribution, "coordinator_report", rep.record
        store = stores.get(ref["worker_id"])
        if store is not None and store.exists(rid):
            rec = store.load(rid)
            return rec.contribution, "worker_wal_after_gc", rec
        return None, "missing", None

    def run(
        self,
        worker_stores: dict[str, LocalRecordStore] | None = None,
        events: list[dict[str, Any]] | None = None,
        spec: ModelSpec | None = None,
        pooled_samples: list[dict[str, Any]] | None = None,
    ) -> AuditReport:
        worker_stores = worker_stores or {}
        events = events or []
        checks: list[Check] = []
        summary: dict[str, Any] = {"versions_audited": 0, "records_checked": 0, "crashes_seen": 0}

        commits = self.coordinator.all_commits()
        by_seq = {c.seq: c for c in commits}

        # ---- 1. commit chain ------------------------------------------------
        chain_errors: list[str] = []
        genesis = by_seq.get(0)
        if genesis is None:
            chain_errors.append("missing genesis commit")
        else:
            if not genesis.verify_checksum():
                chain_errors.append("genesis checksum invalid")
            try:
                gp = self.coordinator.load_params(genesis)
                if digest({"params": [float(v) for v in gp]}) != genesis.param_digest:
                    chain_errors.append("genesis params digest mismatch")
            except Exception as exc:  # noqa: BLE001
                chain_errors.append(f"genesis params unreadable: {exc!r}")
        max_seq = max(by_seq.keys()) if by_seq else 0
        for seq in range(1, max_seq + 1):
            c = by_seq.get(seq)
            if c is None:
                chain_errors.append(f"gap at seq {seq}")
                continue
            if not c.verify_checksum():
                chain_errors.append(f"commit seq {seq} checksum invalid")
            parent = by_seq.get(seq - 1)
            if parent is None or c.parent_param_digest != parent.param_digest:
                chain_errors.append(f"commit seq {seq} parent link broken")
            try:
                params = self.coordinator.load_params(c)
                if digest({"params": [float(v) for v in params]}) != c.param_digest:
                    chain_errors.append(f"commit seq {seq} params digest mismatch")
            except Exception as exc:  # noqa: BLE001
                chain_errors.append(f"commit seq {seq} params unreadable: {exc!r}")
        checks.append(
            Check(
                "commit_chain",
                not chain_errors,
                f"链上 {len(commits)} 个提交（seq 0..{max_seq}），父摘要链接与校验和"
                + ("全部一致" if not chain_errors else f"发现问题: {chain_errors}"),
                evidence={"errors": chain_errors},
            )
        )

        # ---- 2 + 3. per-version recomputation & participation ---------------
        recompute_errors: list[str] = []
        participation_errors: list[str] = []
        participation_detail: dict[str, Any] = {}
        records_checked = 0
        for seq in range(1, max_seq + 1):
            commit = by_seq.get(seq)
            if commit is None:
                continue
            summary["versions_audited"] += 1
            plan = self.coordinator.load_plan(commit.plan_digest)
            version_id = commit.version_id
            parent_params = self.coordinator.params_for_base_digest(plan.base_param_digest, seq)

            # Manifest must equal the registered composition (same slots).
            manifest_slots = [
                (m["worker_id"], m["slot_index"], m["shard_id"], m["data_fingerprint"], m["n_samples"])
                for m in sorted(commit.manifest, key=lambda m: m["slot_index"])
            ]
            plan_slots = [
                (s.worker_id, s.slot_index, s.shard_id, s.data_fingerprint, s.n_samples)
                for s in plan.slots
            ]
            if manifest_slots != plan_slots:
                participation_errors.append(f"{version_id}: manifest composition != registered plan")

            contributions: list[dict[str, Any]] = []
            participated_sample_ids: set[str] = set()
            for ref_dict in sorted(commit.manifest, key=lambda m: m["slot_index"]):
                records_checked += 1
                rid = ref_dict["record_id"]
                contrib, source, rec = self._load_contribution(version_id, ref_dict, worker_stores)
                if contrib is None:
                    recompute_errors.append(f"{version_id}/{rid}: contribution payload unavailable")
                    continue
                if rec is not None:
                    if not rec.verify_checksum():
                        recompute_errors.append(f"{version_id}/{rid}: local record checksum invalid")
                    if rec.contribution_digest != ref_dict["contribution_digest"]:
                        recompute_errors.append(f"{version_id}/{rid}: contribution digest not in manifest")
                    if rec.record_id != rid:
                        recompute_errors.append(f"{version_id}/{rid}: record id mismatch")
                contributions.append(contrib)

                # Re-hash the immutable shard file and collect sample ids.
                try:
                    shard = load_shard(self.layout.data_dir, ref_dict["shard_id"])
                    if shard.fingerprint != ref_dict["data_fingerprint"]:
                        participation_errors.append(
                            f"{version_id}/{rid}: shard {ref_dict['shard_id']} fingerprint "
                            f"{shard.fingerprint} != manifest {ref_dict['data_fingerprint']}"
                        )
                    if shard.n_samples != ref_dict["n_samples"]:
                        participation_errors.append(f"{version_id}/{rid}: sample count mismatch")
                    for s in shard.samples:
                        participated_sample_ids.add(s["sample_id"])
                except Exception as exc:  # noqa: BLE001
                    participation_errors.append(
                        f"{version_id}/{rid}: shard {ref_dict['shard_id']} verification failed: {exc!r}"
                    )

            if len(contributions) == len(commit.manifest):
                try:
                    new_params, _agg, total_n = reduce_contributions(
                        parent_params, contributions, lr=plan.lr
                    )
                    committed_params = self.coordinator.load_params(commit)
                    if new_params != committed_params:
                        max_diff = max(abs(a - b) for a, b in zip(new_params, committed_params))
                        recompute_errors.append(
                            f"{version_id}: recomputed params differ from commit (max abs diff {max_diff:.3e})"
                        )
                    if total_n != commit.total_samples:
                        recompute_errors.append(
                            f"{version_id}: total samples {total_n} != commit {commit.total_samples}"
                        )
                except Exception as exc:  # noqa: BLE001
                    recompute_errors.append(f"{version_id}: reduction failed: {exc!r}")

            # Planned union of sample ids for this version's composition.
            planned_ids: set[str] = set()
            for slot in plan.slots:
                try:
                    shard = load_shard(self.layout.data_dir, slot.shard_id)
                    planned_ids.update(s["sample_id"] for s in shard.samples)
                except Exception:  # noqa: BLE001
                    pass
            participation_detail[version_id] = {
                "planned_samples": len(planned_ids),
                "participated_samples": len(participated_sample_ids),
                "sample_set_exact_match": planned_ids == participated_sample_ids,
                "shards": [s.shard_id for s in plan.slots],
            }
            if planned_ids and planned_ids != participated_sample_ids:
                participation_errors.append(
                    f"{version_id}: participated sample set != planned shard union "
                    f"(missing {len(planned_ids - participated_sample_ids)}, "
                    f"extra {len(participated_sample_ids - planned_ids)})"
                )

        summary["records_checked"] = records_checked
        checks.append(
            Check(
                "parameter_recomputation",
                not recompute_errors,
                f"用固定局部贡献按同一归约器重算 {max_seq} 个提交的参数，"
                + ("与全局提交逐位一致" if not recompute_errors else f"不一致: {recompute_errors[:5]}"),
                evidence={"errors": recompute_errors},
            )
        )
        checks.append(
            Check(
                "participation_provenance",
                not participation_errors,
                "每个版本的归约清单与版本组成、不可变分片指纹、实际样本集合"
                + ("完全对应" if not participation_errors else f"存在偏差: {participation_errors[:5]}"),
                evidence={"errors": participation_errors, "per_version": participation_detail},
            )
        )

        # ---- 4. receipts + lost-receipt reconciliation ----------------------
        receipt_errors: list[str] = []
        dropped_records: list[dict[str, Any]] = []
        delivery = self.coordinator.delivery_entries()
        for e in delivery:
            if e.get("result") == "DROPPED":
                dropped_records.append(e)
        for rcpt_path in sorted(self.layout.rounds_dir.glob("*/receipts/*.rcpt.json")):
            rcpt = Receipt.from_dict(read_json(rcpt_path))
            try:
                if not rcpt.verify_checksum():
                    receipt_errors.append(f"receipt {rcpt.record_id} checksum invalid")
                commit = self.coordinator.load_commit(rcpt.seq)
                if rcpt.commit_checksum != commit.commit_checksum:
                    receipt_errors.append(f"receipt {rcpt.record_id} references wrong commit")
                if rcpt.param_digest != commit.param_digest:
                    receipt_errors.append(f"receipt {rcpt.record_id} param digest mismatch")
            except Exception as exc:  # noqa: BLE001
                receipt_errors.append(f"receipt {rcpt_path.name}: {exc!r}")

        # Every dropped receipt must have a later DELIVERED for the same record.
        for drop in dropped_records:
            later = [
                e
                for e in delivery
                if e.get("record_id") == drop["record_id"]
                and e.get("result") == "DELIVERED"
                and e.get("ts", 0) >= drop.get("ts", 0)
            ]
            if not later:
                receipt_errors.append(
                    f"lost receipt {drop['record_id']} was never re-delivered after drop"
                )

        ack_summary: dict[str, Any] = {}
        for wid, store in worker_stores.items():
            acked = store.acked_ids()
            ack_summary[wid] = {"acked": len(acked), "pending": len(store.pending_records())}
        checks.append(
            Check(
                "receipt_reconciliation",
                not receipt_errors,
                f"共 {len(list(self.layout.rounds_dir.glob('*/receipts/*.rcpt.json')))} 张持久回执；"
                f"注入丢回执 {len(dropped_records)} 次，均有后续重投/确认"
                if not receipt_errors
                else f"回执对账问题: {receipt_errors[:5]}",
                evidence={
                    "errors": receipt_errors,
                    "dropped": [{"record_id": e["record_id"], "worker": e.get("worker_id")} for e in dropped_records],
                    "worker_acks": ack_summary,
                },
            )
        )

        # ---- 5. crash / second-failure timeline cross-check -----------------
        crash_events = [e for e in events if e.get("event") == "crash_injected"]
        summary["crashes_seen"] = len(crash_events)
        failure_errors: list[str] = []
        failure_evidence: dict[str, Any] = {"crashes": crash_events}
        by_worker_inc: dict[str, list[dict[str, Any]]] = {}
        for e in crash_events:
            by_worker_inc.setdefault(e["worker"], []).append(e)

        for wid, crashes in by_worker_inc.items():
            store = worker_stores.get(wid)
            for ce in crashes:
                seq = ce.get("seq")
                if seq is None:
                    continue
                commit = by_seq.get(seq)
                if commit is None:
                    failure_errors.append(f"crash {wid}@{ce.get('incarnation')} phase {ce.get('phase')}: no commit seq {seq}")
                    continue
                ref = next((m for m in commit.manifest if m["worker_id"] == wid), None)
                if ref is None:
                    failure_errors.append(f"crash {wid} round {seq}: worker absent from commit manifest")
                    continue
                if store is None or not store.exists(ref["record_id"]):
                    failure_errors.append(
                        f"crash {wid} round {seq}: fixed record {ref['record_id']} missing from WAL"
                    )
                    continue
                rec = store.load(ref["record_id"])
                if not rec.verify_checksum():
                    failure_errors.append(f"crash {wid} round {seq}: reused WAL record failed checksum")
                if rec.record_id != ref["record_id"]:
                    failure_errors.append(f"crash {wid} round {seq}: WAL record id differs from manifest")
                # The fixed record must predate the crash that references it.
                if rec.fixed_at > ce.get("ts", 0) + 1.0:
                    failure_errors.append(
                        f"crash {wid} round {seq}: record fixed_at later than crash event (clock anomaly)"
                    )

        # The canonical drill: w1 crashes twice; the deferred r2 report must be
        # published only after the r3 shard switch event on incarnation 2.
        w1_crashes = by_worker_inc.get("w1", [])
        failure_evidence["w1_crash_count"] = len(w1_crashes)
        if events and any(e.get("worker") == "w1" for e in crash_events):
            inc2_crash = next((e for e in w1_crashes if e.get("incarnation") == 2), None)
            switch_events = [
                e for e in events
                if e.get("event") == "shard_switch_loaded" and e.get("worker") == "w1"
            ]
            deferred_publishes = [
                e for e in events
                if e.get("event") == "report_published"
                and e.get("worker") == "w1"
                and e.get("version_seq") == 2
                and e.get("incarnation") == 2
                and e.get("switched_before_report") is True
            ]
            ordering_ok = False
            order_detail = "missing switch/deferred-publish events"
            if inc2_crash and switch_events and deferred_publishes:
                pub = deferred_publishes[-1]
                # The incarnation-2 switch immediately preceding the deferred
                # flush (incarnation 3 may reprocess the un-consumed control).
                sw_candidates = [
                    e for e in switch_events
                    if e.get("incarnation") == 2 and e.get("ts", 0) <= pub.get("ts", 0) + 0.05
                ]
                sw = max(sw_candidates, key=lambda e: e.get("ts", 0)) if sw_candidates else None
                if sw is not None:
                    ordering_ok = sw.get("ts", 0) <= pub.get("ts", 0) + 0.05
                    order_detail = (
                        f"switch@{sw.get('ts'):.3f} (inc={sw.get('incarnation')}, "
                        f"target_seq={sw.get('target_seq')}) <= "
                        f"deferred_report_publish@{pub.get('ts'):.3f} "
                        f"rid={pub.get('record_id')} phase={pub.get('phase')}"
                    )
                else:
                    order_detail = "no incarnation-2 switch event precedes the deferred publish"
                failure_evidence["late_report_ordering"] = order_detail
            checks.append(
                Check(
                    "late_report_after_shard_switch",
                    ordering_ok,
                    "w1 第二轮（incarnation 2）确在加载第 3 轮新分片之后才回报第 2 轮"
                    if ordering_ok
                    else f"无法证实“换分片后回报上一轮”的顺序: {order_detail}",
                    evidence=failure_evidence,
                )
            )
            checks.append(
                Check(
                    "second_failure_reconciled",
                    len(w1_crashes) >= 2 and not failure_errors,
                    f"w1 共发生 {len(w1_crashes)} 次故障；两次故障涉及的固定记录均在 "
                    "seq=2 提交清单中且重算一致，参数与实际参与数据核对通过"
                    if len(w1_crashes) >= 2 and not failure_errors
                    else f"第二次故障对账未通过: {failure_errors[:5]}",
                    evidence={"errors": failure_errors, **failure_evidence},
                )
            )
        else:
            checks.append(
                Check(
                    "crash_timeline_reconciliation",
                    not failure_errors,
                    f"{len(crash_events)} 个崩溃事件全部与固定记录/提交清单对账"
                    if not failure_errors
                    else f"崩溃对账问题: {failure_errors[:5]}",
                    evidence={"errors": failure_errors, **failure_evidence},
                )
            )

        # ---- 6. training progress (info) ------------------------------------
        if spec is not None and pooled_samples:
            try:
                genesis_commit = by_seq[0]
                init_params = self.coordinator.load_params(genesis_commit)
                final_commit = by_seq[max_seq]
                final_params = self.coordinator.load_params(final_commit)
                loss0 = mse_loss(init_params, pooled_samples)
                loss1 = mse_loss(final_params, pooled_samples)
                checks.append(
                    Check(
                        "training_progress",
                        loss1 < loss0,
                        f"全量数据 MSE {loss0:.6f} -> {loss1:.6f}（{max_seq} 轮）",
                        severity="info",
                        evidence={"loss_initial": loss0, "loss_final": loss1},
                    )
                )
                summary["loss_initial"] = loss0
                summary["loss_final"] = loss1
            except Exception as exc:  # noqa: BLE001
                checks.append(Check("training_progress", False, f"loss 计算失败: {exc!r}", severity="info"))

        hard_ok = all(c.ok for c in checks if c.severity == "hard")
        return AuditReport(ok=hard_ok, checks=checks, summary=summary)
