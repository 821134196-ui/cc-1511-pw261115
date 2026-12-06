"""Recovery planning: choose reuse of fixed contributions vs recomputation.

After a crash (coordinator restart, worker kill, lost receipt) the planner
looks at one training version and decides per composition slot whether the
slot's contribution can be safely *reused* from a durable artifact:

* a report already durably copied into the coordinator round directory, or
* a valid, checksummed local record in the worker's WAL whose version / plan /
  shard fingerprint / base-parameter digest all match the composition.

Otherwise that slot must be recomputed by its worker (deterministic inputs
make the recomputed record identical).  The round-level mode is then:

* ``REUSE_ALL`` — every slot has a trustworthy fixed contribution; the
  coordinator can reduce and commit without rerunning any worker;
* ``REUSE_PARTIAL_AND_RECOMPUTE`` — some slots reuse fixed records, the rest
  are recomputed;
* ``RECOMPUTE_ALL`` — no trustworthy contribution exists, or the version's
  binding to the restart head is stale (e.g. the base parameter commit moved
  on), so the whole round must be redone under the current version lineage;
* ``ALREADY_COMMITTED`` — the version has a commit; recovery only reconciles
  late reports and receipts.

Every decision carries machine-readable evidence and human-readable reasons
and is persisted under ``coord/recovery/`` so the choice is explainable
after the fact.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .canon import atomic_write_json, read_json
from .coordinator import Coordinator
from .records import LocalRecordStore
from .store import Layout
from .version import GENESIS_VERSION_ID, VersionedPlan

REUSE = "REUSE_FIXED"
RECOMPUTE = "RECOMPUTE"

MODE_REUSE_ALL = "REUSE_ALL"
MODE_REUSE_PARTIAL = "REUSE_PARTIAL_AND_RECOMPUTE"
MODE_RECOMPUTE_ALL = "RECOMPUTE_ALL"
MODE_ALREADY_COMMITTED = "ALREADY_COMMITTED"


class RestartIncompatible(RuntimeError):
    pass


@dataclass
class RestartSelection:
    seq: int
    version_id: str
    param_digest: str
    params: list[float]
    source: str  # genesis | commit | snapshot
    snapshot_id: str | None = None
    compatible: bool = True
    reasons: list[str] = field(default_factory=list)
    rejected: list[dict[str, Any]] = field(default_factory=list)

    @property
    def next_seq(self) -> int:
        return self.seq + 1


def select_restart_point(
    coordinator: Coordinator,
    snapshot_manager: Any | None = None,
    expected_model_schema: str | None = None,
) -> RestartSelection:
    """Pick the newest contiguous, checksum-valid commit/snapshot.

    The selection is bound to the training-version chain: parent digests must
    link contiguously from genesis and (when known) the model schema must
    match.  A verified snapshot at the head version supplies the parameter
    vector; otherwise the head commit's params file is used.
    """
    commits = [c for c in coordinator.all_commits() if c.seq >= 0]
    by_seq = {c.seq: c for c in commits}
    rejected: list[dict[str, Any]] = []

    # Verify checksums + contiguous parent chain from genesis (seq 0).
    verified_head_seq = 0
    genesis = by_seq.get(0)
    if genesis is None:
        raise RestartIncompatible("no genesis commit found; workdir is not a valid training root")
    if not genesis.verify_checksum():
        raise RestartIncompatible("genesis commit checksum invalid")
    reasons = ["genesis commit verified"]
    for seq in range(1, max(by_seq.keys()) + 1):
        commit = by_seq.get(seq)
        if commit is None:
            rejected.append({"seq": seq, "reason": "missing commit in chain (gap)"})
            break
        if not commit.verify_checksum():
            rejected.append({"seq": seq, "version_id": commit.version_id, "reason": "commit checksum invalid"})
            break
        parent = by_seq.get(seq - 1)
        if parent is None or commit.parent_param_digest != parent.param_digest:
            rejected.append(
                {
                    "seq": seq,
                    "version_id": commit.version_id,
                    "reason": "parent parameter digest does not link to previous commit",
                }
            )
            break
        # Schema binding for this version.
        if expected_model_schema is not None:
            try:
                plan = coordinator.load_plan(commit.plan_digest)
                if plan.model_schema != expected_model_schema:
                    rejected.append(
                        {
                            "seq": seq,
                            "version_id": commit.version_id,
                            "reason": "model schema mismatch with current configuration",
                        }
                    )
                    break
            except Exception as exc:  # noqa: BLE001
                rejected.append({"seq": seq, "reason": f"plan unreadable: {exc!r}"})
                break
        verified_head_seq = seq
        reasons.append(f"commit {commit.version_id} chain link + checksum verified")

    head = by_seq[verified_head_seq]

    # Prefer a verified snapshot exactly at the head version.
    snapshot_id = None
    params: list[float] | None = None
    source = "commit" if verified_head_seq > 0 else "genesis"
    if snapshot_manager is not None:
        for handle in reversed(snapshot_manager.list_handles()):
            if handle.seq != verified_head_seq:
                continue
            verification = snapshot_manager.verify(handle, coordinator)
            if verification["ok"]:
                doc = read_json(handle.path / handle.manifest["params_file"])
                params = [float(v) for v in doc["params"]]
                snapshot_id = handle.snapshot_id
                source = "snapshot"
                reasons.append(f"verified snapshot {snapshot_id} at head version")
                break
            rejected.append(
                {"snapshot_id": handle.snapshot_id, "reason": "; ".join(verification["errors"])}
            )
    if params is None:
        params = coordinator.load_params(head)
        if verified_head_seq == 0:
            source = "genesis"
            reasons.append("loaded genesis parameters")
        else:
            reasons.append(f"loaded parameters from commit {head.version_id} params file")

    compatible = not any(r.get("reason", "").startswith("model schema mismatch") for r in rejected)
    return RestartSelection(
        seq=verified_head_seq,
        version_id=head.version_id,
        param_digest=head.param_digest,
        params=params,
        source=source,
        snapshot_id=snapshot_id,
        compatible=compatible,
        reasons=reasons,
        rejected=rejected,
    )


@dataclass
class SlotDecision:
    slot_index: int
    worker_id: str
    shard_id: str
    action: str
    record_id: str | None
    source: str | None
    reasons: list[str]
    evidence: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "slot_index": self.slot_index,
            "worker_id": self.worker_id,
            "shard_id": self.shard_id,
            "action": self.action,
            "record_id": self.record_id,
            "source": self.source,
            "reasons": self.reasons,
            "evidence": self.evidence,
        }


@dataclass
class RecoveryDecision:
    target_version_id: str
    target_seq: int
    mode: str
    slot_decisions: list[SlotDecision]
    rationale: list[str]
    reusable_record_ids: list[str]
    recompute_slots: list[int]
    force_recompute: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_version_id": self.target_version_id,
            "target_seq": self.target_seq,
            "mode": self.mode,
            "rationale": self.rationale,
            "reusable_record_ids": self.reusable_record_ids,
            "recompute_slots": self.recompute_slots,
            "force_recompute": self.force_recompute,
            "slot_decisions": [d.to_dict() for d in self.slot_decisions],
        }

    def save(self, layout: Layout) -> Path:
        path = layout.recovery_dir / f"decision-{self.target_version_id}.json"
        atomic_write_json(path, self.to_dict())
        return path


ShardResolver = Callable[[str], Any]


class RecoveryPlanner:
    def __init__(self, coordinator: Coordinator, layout: Layout):
        self.coordinator = coordinator
        self.layout = layout

    def plan_for_version(
        self,
        plan: VersionedPlan,
        worker_stores: dict[str, LocalRecordStore],
        *,
        shard_resolver: ShardResolver | None = None,
        restart_param_digest: str | None = None,
        force_recompute: bool = False,
    ) -> RecoveryDecision:
        state_path = self.layout.round_state_path(plan.version_id)
        state = read_json(state_path) if state_path.exists() else {"status": "MISSING", "received": {}}

        if state.get("status") == "COMMITTED":
            commit = self.coordinator.load_commit(plan.seq)
            decision = RecoveryDecision(
                target_version_id=plan.version_id,
                target_seq=plan.seq,
                mode=MODE_ALREADY_COMMITTED,
                slot_decisions=[],
                rationale=[
                    f"version {plan.version_id} is already committed "
                    f"(checksum {commit.commit_checksum[:25]}…); "
                    "do not reduce again — reconcile late reports against the manifest "
                    "and re-deliver receipts."
                ],
                reusable_record_ids=[m["record_id"] for m in commit.manifest],
                recompute_slots=[],
            )
            decision.save(self.layout)
            return decision

        rationale: list[str] = []
        stale_base = (
            restart_param_digest is not None
            and plan.base_param_digest != restart_param_digest
        )
        if force_recompute:
            rationale.append("operator policy force_recompute=True: recompute the whole round.")
        if stale_base:
            rationale.append(
                f"version base {plan.base_param_digest[:19]} is not the selected restart "
                f"parameter {restart_param_digest[:19]}; this open version is stale relative "
                "to the commit chain and must be redone from the current head."
            )

        if force_recompute or stale_base:
            slots = [
                SlotDecision(
                    slot_index=s.slot_index,
                    worker_id=s.worker_id,
                    shard_id=s.shard_id,
                    action=RECOMPUTE,
                    record_id=None,
                    source=None,
                    reasons=["whole-round recompute mandated by version-binding check"],
                    evidence={"plan_digest": plan.plan_digest},
                )
                for s in plan.slots
            ]
            decision = RecoveryDecision(
                plan.version_id,
                plan.seq,
                MODE_RECOMPUTE_ALL,
                slots,
                rationale,
                [],
                [s.slot_index for s in plan.slots],
                force_recompute=True,
            )
            decision.save(self.layout)
            return decision

        received = state.get("received", {})
        slot_decisions: list[SlotDecision] = []
        reusable: list[str] = []
        recompute_slots: list[int] = []

        for slot in plan.slots:
            rid = plan.record_id_for(slot)
            # 1) Durable report already inside the coordinator round dir?
            report_path = self.layout.round_reports_dir(plan.version_id) / f"{rid}.report.json"
            if rid in received and report_path.exists():
                try:
                    from .coordinator import Report
                    from .model import contribution_digest

                    rep = Report.from_dict(read_json(report_path))
                    if (
                        rep.record.verify_checksum()
                        and rep.record.contribution_digest
                        == contribution_digest(rep.record.contribution)
                    ):
                        slot_decisions.append(
                            SlotDecision(
                                slot.slot_index,
                                slot.worker_id,
                                slot.shard_id,
                                REUSE,
                                rid,
                                "coordinator_report",
                                ["report durably copied and checksum-valid; already in reduction state"],
                                {
                                    "report_path": str(report_path.relative_to(self.layout.root)),
                                    "contribution_digest": rep.record.contribution_digest,
                                },
                            )
                        )
                        reusable.append(rid)
                        continue
                except Exception as exc:  # noqa: BLE001
                    reasons = [f"coordinator report unreadable/invalid: {exc!r}"]
                else:
                    reasons = ["coordinator report failed validation"]
            else:
                reasons = []

            # 2) Worker-local fixed WAL record?
            store = worker_stores.get(slot.worker_id)
            scanned = None
            if store is not None:
                scanned = store.find_for_version_slot(
                    plan.version_id, slot.worker_id, slot.slot_index
                )
            if scanned is None or scanned.record is None:
                slot_decisions.append(
                    SlotDecision(
                        slot.slot_index,
                        slot.worker_id,
                        slot.shard_id,
                        RECOMPUTE,
                        None,
                        None,
                        reasons + ["no fixed local record found in worker WAL; recompute required"],
                        {"worker_dir": str(self.layout.worker_dir(slot.worker_id))},
                    )
                )
                recompute_slots.append(slot.slot_index)
                continue

            rec = scanned.record
            if not scanned.valid:
                slot_decisions.append(
                    SlotDecision(
                        slot.slot_index,
                        slot.worker_id,
                        slot.shard_id,
                        RECOMPUTE,
                        rec.record_id,
                        "worker_wal",
                        reasons + [f"WAL record invalid: {'; '.join(scanned.errors)}"],
                        {"record_path": str(scanned.path), "errors": scanned.errors},
                    )
                )
                recompute_slots.append(slot.slot_index)
                continue

            binding_errors: list[str] = []
            if rec.plan_digest != plan.plan_digest:
                binding_errors.append("plan_digest mismatch")
            if rec.data_fingerprint != slot.data_fingerprint:
                binding_errors.append("data_fingerprint mismatch (different shard content)")
            if rec.base_param_digest != plan.base_param_digest:
                binding_errors.append("base_param_digest mismatch (computed against other params)")
            if rec.shard_id != slot.shard_id:
                binding_errors.append("shard_id mismatch")
            if shard_resolver is not None:
                try:
                    shard = shard_resolver(slot.shard_id)
                    if shard.fingerprint != slot.data_fingerprint:
                        binding_errors.append("immutable shard file fingerprint differs from composition")
                except Exception as exc:  # noqa: BLE001
                    binding_errors.append(f"shard verification failed: {exc!r}")

            if binding_errors:
                slot_decisions.append(
                    SlotDecision(
                        slot.slot_index,
                        slot.worker_id,
                        slot.shard_id,
                        RECOMPUTE,
                        rec.record_id,
                        "worker_wal",
                        reasons + binding_errors,
                        {"record_path": str(scanned.path)},
                    )
                )
                recompute_slots.append(slot.slot_index)
                continue

            slot_decisions.append(
                SlotDecision(
                    slot.slot_index,
                    slot.worker_id,
                    slot.shard_id,
                    REUSE,
                    rec.record_id,
                    "worker_wal",
                    reasons
                    + [
                        "fixed WAL record is checksum-valid and bound to this version, "
                        "composition slot, shard fingerprint and base parameters",
                        f"fixed before global commit at logical time {rec.fixed_at:.6f}",
                    ],
                    {
                        "record_path": str(scanned.path.relative_to(self.layout.root)),
                        "contribution_digest": rec.contribution_digest,
                        "fixed_at": rec.fixed_at,
                    },
                )
            )
            reusable.append(rec.record_id)

        if not recompute_slots:
            mode = MODE_REUSE_ALL
            rationale.append(
                f"All {len(plan.slots)} slots have trustworthy fixed contributions; "
                "reuse them and complete the reduction without rerunning compute."
            )
        elif reusable:
            mode = MODE_REUSE_PARTIAL
            rationale.append(
                f"{len(reusable)} slot(s) reuse fixed contributions; "
                f"slot(s) {recompute_slots} must be recomputed deterministically."
            )
        else:
            mode = MODE_RECOMPUTE_ALL
            rationale.append("No trustworthy fixed contribution exists for any slot; recompute the round.")

        decision = RecoveryDecision(
            target_version_id=plan.version_id,
            target_seq=plan.seq,
            mode=mode,
            slot_decisions=slot_decisions,
            rationale=rationale,
            reusable_record_ids=reusable,
            recompute_slots=recompute_slots,
        )
        decision.save(self.layout)
        return decision


def pin_version(layout: Layout, version_id: str, reason: str) -> Path:
    path = layout.recovery_pins_dir / f"{version_id}.pin"
    atomic_write_json(path, {"version_id": version_id, "reason": reason})
    return path


def unpin_version(layout: Layout, version_id: str) -> None:
    path = layout.recovery_pins_dir / f"{version_id}.pin"
    try:
        path.unlink()
    except FileNotFoundError:
        pass


def pinned_versions(layout: Layout) -> set[str]:
    if not layout.recovery_pins_dir.exists():
        return set()
    return {p.name[: -len(".pin")] for p in layout.recovery_pins_dir.glob("*.pin")}
