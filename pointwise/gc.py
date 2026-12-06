"""Explainable reclamation of old reduction data after snapshots.

The rule is deliberately conservative and every decision is ledgered.  For a
committed training version ``v`` whose heavy reduction artifacts are the
collected report payloads under ``coord/rounds/<v>/reports/``, reclamation is
allowed only when *all* of the following hold:

1. **Commit durable** — the version has a checksum-valid commit record on the
   contiguous commit chain (the global parameter commit happened).
2. **Snapshot coverage + verification** — a snapshot at sequence ``s >= v``
   exists, its manifest/payload verify, and its commit reference checks out.
   Restart can therefore resume from the snapshot without replaying ``v``.
   The snapshot is the explicit precondition the prompt asks for: reduction
   data is never reclaimed before a covering snapshot is durably verified.
3. **No recovery pin** — no open reconciliation / recovery decision pins the
   version (a crash drill or incomplete reuse decision may still need it).
4. **Outside the audit window** — ``v.seq <= latest_verified_snapshot.seq -
   audit_window``.  The newest ``audit_window`` committed rounds keep their
   coordinator-side payloads for direct cross-checking; older payloads may be
   reclaimed because the immutable worker WAL records + the permanent commit
   manifest (record ids, shard fingerprints, contribution digests) still
   support audit verification.

Metadata — commit records, commit logs, round state, receipts, manifests,
GC ledger and all worker WAL records — is never reclaimed by this policy.
Each reclaim records path/size/sha256 in ``gc/decisions.jsonl`` and a full
batch explanation under ``gc/batches/``.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .canon import append_jsonl, atomic_write_json, read_json, sha256_file
from .coordinator import Coordinator
from .recovery import pinned_versions
from .snapshot import SnapshotManager
from .store import Layout


@dataclass(frozen=True)
class GcPolicy:
    audit_window: int = 2
    reclaim_report_payloads: bool = True

    def rule_text(self) -> str:
        return (
            "回收旧归约数据必须同时满足：(1) 该版本已有校验通过的全局提交；"
            "(2) 存在序号不小于该版本且校验通过的快照（快照覆盖是回收前置条件）；"
            "(3) 该版本未被恢复流程 pin；(4) 该版本已超出审计窗口"
            f"（保留最新 {self.audit_window} 个已提交版本的归约载荷）。"
            "提交记录、清单、回执、状态与工作进程本地 WAL 永久保留。"
        )


@dataclass
class ArtifactInfo:
    path: str
    kind: str
    exists: bool
    size: int
    sha256: str | None

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__


@dataclass
class RetentionDecision:
    version_id: str
    seq: int
    status: str
    action: str  # RECLAIM | RETAIN
    eligible: bool
    artifacts: list[ArtifactInfo] = field(default_factory=list)
    gate: dict[str, Any] = field(default_factory=dict)
    reasons: list[str] = field(default_factory=list)
    explanation: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "version_id": self.version_id,
            "seq": self.seq,
            "status": self.status,
            "action": self.action,
            "eligible": self.eligible,
            "artifacts": [a.to_dict() for a in self.artifacts],
            "gate": self.gate,
            "reasons": self.reasons,
            "explanation": self.explanation,
        }


@dataclass
class GcBatch:
    batch_id: str
    started_at: float
    policy: dict[str, Any]
    decisions: list[RetentionDecision]
    reclaimed_files: int = 0
    reclaimed_bytes: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_id": self.batch_id,
            "started_at": self.started_at,
            "policy": self.policy,
            "reclaimed_files": self.reclaimed_files,
            "reclaimed_bytes": self.reclaimed_bytes,
            "decisions": [d.to_dict() for d in self.decisions],
        }


class GcPlanner:
    def __init__(self, layout: Layout, coordinator: Coordinator, snapshots: SnapshotManager):
        self.layout = layout
        self.coordinator = coordinator
        self.snapshots = snapshots

    def explain(self, policy: GcPolicy | None = None) -> list[RetentionDecision]:
        policy = policy or GcPolicy()
        pins = pinned_versions(self.layout)
        verified_snaps = [
            h
            for h in self.snapshots.list_handles()
            if self.snapshots.verify(h, self.coordinator)["ok"]
        ]
        latest_snap_seq = max((h.seq for h in verified_snaps), default=0)

        decisions: list[RetentionDecision] = []
        for round_dir in sorted(self.layout.rounds_dir.glob("r*")):
            version_id = round_dir.name
            state_path = self.layout.round_state_path(version_id)
            state = read_json(state_path) if state_path.exists() else {"status": "UNKNOWN"}
            seq = int(state.get("seq", version_id.split("-")[0][1:]))
            status = state.get("status", "UNKNOWN")

            artifacts: list[ArtifactInfo] = []
            reports_dir = self.layout.round_reports_dir(version_id)
            if policy.reclaim_report_payloads and reports_dir.exists():
                for f in sorted(reports_dir.glob("*.report.json")):
                    artifacts.append(
                        ArtifactInfo(
                            path=str(f.relative_to(self.layout.root)),
                            kind="report_payload",
                            exists=f.exists(),
                            size=f.stat().st_size if f.exists() else 0,
                            sha256=sha256_file(f) if f.exists() else None,
                        )
                    )

            reasons: list[str] = []
            gate: dict[str, Any] = {}

            # Gate 1: commit durable + valid.
            commit_ok = False
            commit_checksum = None
            try:
                commit = self.coordinator.load_commit(seq)
                commit_ok = commit.verify_checksum() and status == "COMMITTED"
                commit_checksum = commit.commit_checksum
                if not commit.verify_checksum():
                    reasons.append("提交记录校验失败，不能回收")
                elif status != "COMMITTED":
                    reasons.append(f"轮次状态为 {status}（尚未全局提交），归约数据必须保留")
                else:
                    reasons.append(f"版本已提交且提交校验通过（{commit_checksum[:25]}…）")
            except Exception as exc:  # noqa: BLE001
                reasons.append(f"找不到/读不到序号 {seq} 的提交：{exc!r}")
            gate["commit_ok"] = commit_ok
            gate["commit_checksum"] = commit_checksum

            # Gate 2: covering verified snapshot.
            covering = [h for h in verified_snaps if h.seq >= seq]
            cover = covering[-1] if covering else None
            gate["snapshot_cover"] = (
                {"snapshot_id": cover.snapshot_id, "seq": cover.seq} if cover else None
            )
            if cover is None:
                reasons.append(
                    f"尚无序号 ≥ {seq} 且校验通过的快照；快照是回收旧归约数据的前置条件，继续保留"
                )
            else:
                reasons.append(
                    f"快照 {cover.snapshot_id}（序号 {cover.seq}）已校验并覆盖该版本，重启可从快照恢复"
                )

            # Gate 3: recovery pin.
            pinned = version_id in pins
            gate["pinned"] = pinned
            if pinned:
                reasons.append("该版本被恢复/对账流程 pin 住，暂时不能回收")

            # Gate 4: audit window.
            in_window = seq > latest_snap_seq - policy.audit_window
            gate["latest_verified_snapshot_seq"] = latest_snap_seq
            gate["audit_window"] = policy.audit_window
            gate["inside_audit_window"] = in_window
            if in_window:
                reasons.append(
                    f"处于审计窗口内（最新快照序号 {latest_snap_seq}，保留最近 {policy.audit_window} 版），"
                    "协调器侧归约载荷保留以便直接复核"
                )
            else:
                reasons.append(
                    f"已超出审计窗口（seq {seq} ≤ {latest_snap_seq} - {policy.audit_window}）；"
                    "提交清单与工作进程本地 WAL 仍保留全部摘要与原始贡献，审计可继续核对"
                )

            has_payloads = any(a.exists for a in artifacts)
            eligible = (
                commit_ok
                and cover is not None
                and not pinned
                and not in_window
                and has_payloads
            )
            action = "RECLAIM" if eligible else "RETAIN"
            if eligible:
                explanation = (
                    f"版本 {version_id}（seq={seq}）的归约报告载荷满足全部回收闸门："
                    "提交已固定、覆盖快照已校验、无恢复 pin、且超出审计窗口；"
                    f"可在本批次回收 {len(artifacts)} 个载荷文件。回收后提交清单中的 "
                    "record_id/分片指纹/贡献摘要与各工作进程 WAL 记录仍然保留，核对能力不丢失。"
                )
            else:
                blockers = [r for r in reasons if "不能" in r or "尚无" in r or "pin" in r or "窗口内" in r]
                explanation = (
                    f"版本 {version_id}（seq={seq}）本次保留。"
                    + (" 阻挡条件：" + "；".join(blockers) if blockers else "暂无可回收载荷。")
                )

            decisions.append(
                RetentionDecision(
                    version_id=version_id,
                    seq=seq,
                    status=status,
                    action=action,
                    eligible=eligible,
                    artifacts=artifacts,
                    gate=gate,
                    reasons=reasons,
                    explanation=explanation,
                )
            )
        return sorted(decisions, key=lambda d: d.seq)

    def render_text(self, decisions: list[RetentionDecision], policy: GcPolicy) -> str:
        lines = ["=== 旧归约数据回收策略（可解释） ===", policy.rule_text(), ""]
        for d in decisions:
            lines.append(f"[{d.action}] {d.version_id} seq={d.seq} status={d.status}")
            for r in d.reasons:
                lines.append(f"    - {r}")
            for a in d.artifacts:
                lines.append(
                    f"      artifact {a.path} kind={a.kind} bytes={a.size} sha256={a.sha256}"
                )
            lines.append(f"    说明: {d.explanation}")
            lines.append("")
        return "\n".join(lines)


class GcExecutor:
    def __init__(self, layout: Layout):
        self.layout = layout

    def execute(
        self,
        decisions: list[RetentionDecision],
        policy: GcPolicy | None = None,
        *,
        batch_id: str | None = None,
    ) -> GcBatch:
        policy = policy or GcPolicy()
        batch_id = batch_id or f"gc-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}"
        batch = GcBatch(
            batch_id=batch_id,
            started_at=time.time(),
            policy={"audit_window": policy.audit_window, "reclaim_report_payloads": policy.reclaim_report_payloads,
                    "rule": policy.rule_text()},
            decisions=decisions,
        )
        for d in decisions:
            if not d.eligible:
                continue
            for art in d.artifacts:
                if not art.exists:
                    continue
                path = self.layout.root / art.path
                if not path.exists():
                    continue
                sha = sha256_file(path)
                size = path.stat().st_size
                path.unlink()
                batch.reclaimed_files += 1
                batch.reclaimed_bytes += size
                append_jsonl(
                    self.layout.gc_decisions_log,
                    {
                        "batch_id": batch_id,
                        "ts": time.time(),
                        "action": "reclaim",
                        "version_id": d.version_id,
                        "seq": d.seq,
                        "path": art.path,
                        "kind": art.kind,
                        "size": size,
                        "sha256": sha,
                        "gate": d.gate,
                        "rationale": d.explanation,
                    },
                )
            # Remove the now-empty reports directory; state/receipts stay.
            reports_dir = self.layout.round_reports_dir(d.version_id)
            try:
                reports_dir.rmdir()
            except OSError:
                pass
        batch_path = self.layout.gc_batches_dir / f"{batch_id}.json"
        atomic_write_json(batch_path, batch.to_dict())
        append_jsonl(
            self.layout.gc_decisions_log,
            {
                "batch_id": batch_id,
                "ts": time.time(),
                "action": "batch_complete",
                "reclaimed_files": batch.reclaimed_files,
                "reclaimed_bytes": batch.reclaimed_bytes,
                "batch_path": str(batch_path.relative_to(self.layout.root)),
            },
        )
        return batch
