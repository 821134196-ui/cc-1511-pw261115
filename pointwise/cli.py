"""Command line interface: run the fault drill, audit a workdir, explain GC."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from .audit import Auditor
from .canon import read_json
from .coordinator import Coordinator
from .data import load_shard
from .gc import GcExecutor, GcPlanner, GcPolicy
from .records import LocalRecordStore
from .runtime import DrillConfig, run_drill, run_inprocess_drill
from .snapshot import SnapshotManager
from .store import Layout


def _load_context_for_readonly(workdir: str) -> tuple[Layout, Coordinator, SnapshotManager, dict[str, Any]]:
    layout = Layout(workdir).ensure()
    coord = Coordinator(layout)
    snaps = SnapshotManager(layout)
    config = layout.read_config() if layout.config_path.exists() else {}
    return layout, coord, snaps, config


def _pooled_samples(layout: Layout) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    for p in sorted(layout.data_dir.glob("shard-*.json")):
        shard = load_shard(layout.data_dir, p.stem)
        samples.extend(shard.samples)
    return samples


def cmd_demo(args: argparse.Namespace) -> int:
    cfg = DrillConfig(
        workdir=args.workdir,
        n_workers=args.workers,
        n_shards=args.workers,  # one shard per worker; every round covers all data
        rounds=args.rounds,
        lr=args.lr,
        gc_window=args.gc_window,
        run_gc=not args.no_gc,
        deadline_seconds=args.deadline,
    )
    print(f"[pointwise] 故障演练开始 workdir={cfg.workdir} workers={cfg.n_workers} rounds={cfg.rounds}")
    if args.inprocess:
        result = run_inprocess_drill(cfg)
        backend = "in-process 模拟"
    else:
        result = run_drill(cfg)
        backend = "真实 multiprocessing 进程"
    print(f"[pointwise] 执行后端: {backend}")
    print("\n--- 关键事件时间线 ---")
    for e in result.events:
        if e.get("event") in {
            "drill_prepared",
            "worker_started",
            "crash_injected",
            "worker_exit",
            "worker_restarted",
            "coordinator_restarted",
            "receipt_dropped",
            "receipt_delivered",
            "switch_control_published",
            "shard_switch_loaded",
            "report_published",
            "record_fixed",
            "recovery_decision",
            "round_committed",
            "receipt_acked",
            "drill_stopping",
            "worker_stopped",
            "drill_error",
        }:
            keep = {k: v for k, v in e.items() if k not in {"ts", "pid"}}
            print("  ", keep)

    if result.restart_selection:
        rs = result.restart_selection
        print("\n--- 重启选择（绑定训练版本） ---")
        print(f"  选中 seq={rs['seq']} version={rs['version_id']} source={rs['source']} "
              f"snapshot={rs.get('snapshot_id')} compatible={rs['compatible']}")
        for r in rs.get("reasons", []):
            print(f"    - {r}")

    if result.recovery_decisions:
        print("\n--- 恢复决策：重用固定贡献 vs 整轮重算 ---")
        for d in result.recovery_decisions:
            print(f"  {d['target_version_id']} -> mode={d['mode']}")
            for r in d["rationale"]:
                print(f"    理由: {r}")
            for sd in d["slot_decisions"]:
                print(f"    slot#{sd['slot_index']} {sd['worker_id']}/{sd['shard_id']}: "
                      f"{sd['action']} record={sd['record_id']} source={sd['source']}")

    print("\n" + result.audit_text)
    if result.post_gc_audit_report is not None:
        post_ok = result.post_gc_audit_report["ok"]
        print(f"\n[GC 后复审] 硬性核对通过={post_ok}（审计在旧归约载荷回收后仍可经工作进程 WAL 复算）")

    print("\n" + result.gc_text)
    if result.gc_batch is not None:
        b = result.gc_batch
        print(f"[GC 批次 {b['batch_id']}] 回收文件 {b['reclaimed_files']} 个，"
              f"释放 {b['reclaimed_bytes']} 字节；明细见 {result.workdir}/coord/gc/")

    print(f"\n[pointwise] 产物目录: {result.workdir}")
    print(f"[pointwise] 完整结果: {Path(result.workdir) / 'coord' / 'audit' / 'drill-result.json'}")
    print(f"[pointwise] DEMO_RESULT ok={result.ok}")
    if not result.ok and result.error:
        print(f"[pointwise] error: {result.error}", file=sys.stderr)
    return 0 if result.ok else 1


def cmd_audit(args: argparse.Namespace) -> int:
    layout, coord, _snaps, config = _load_context_for_readonly(args.workdir)
    events = read_json_log_safe(layout.drill_events_path)
    n_workers = int(config.get("n_workers", 4))
    worker_ids = [f"w{i}" for i in range(n_workers)]
    stores = {wid: LocalRecordStore(layout.worker_dir(wid)) for wid in worker_ids}
    from .model import ModelSpec

    spec = ModelSpec(n_features=int(config.get("n_features", 4)), lr=float(config.get("lr", 0.05)))
    report = Auditor(layout, coord).run(
        stores, events, spec=spec, pooled_samples=_pooled_samples(layout)
    )
    path = report.save(layout, tag="cli")
    print(report.render_text())
    print(f"\n审计报告已保存: {path}")
    return 0 if report.ok else 1


def cmd_gc(args: argparse.Namespace) -> int:
    layout, coord, snaps, config = _load_context_for_readonly(args.workdir)
    window = args.window if args.window is not None else int(config.get("gc_window", 2))
    policy = GcPolicy(audit_window=window)
    planner = GcPlanner(layout, coord, snaps)
    decisions = planner.explain(policy)
    print(planner.render_text(decisions, policy))
    if args.execute:
        batch = GcExecutor(layout).execute(decisions, policy)
        print(f"\n[GC] 已执行批次 {batch.batch_id}: 回收 {batch.reclaimed_files} 个文件 / "
              f"{batch.reclaimed_bytes} 字节")
    else:
        eligible = [d for d in decisions if d.eligible]
        print(f"\n[GC dry-run] {len(eligible)} 个版本的载荷满足回收闸门；加 --execute 实际回收。")
    return 0


def read_json_log_safe(path: Path) -> list[dict[str, Any]]:
    from .canon import read_jsonl

    return read_jsonl(path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pointwise",
        description="CPU 多进程、版本绑定、可恢复的训练交付架构（故障演练 + 对账 + 可解释 GC）",
    )
    sub = parser.add_subparsers(dest="command")

    p_demo = sub.add_parser("demo", help="运行端到端故障演练（默认命令）")
    p_demo.add_argument("--workdir", default="/tmp/pointwise-delivery-drill")
    p_demo.add_argument("--rounds", type=int, default=5)
    p_demo.add_argument("--workers", type=int, default=4)
    p_demo.add_argument("--lr", type=float, default=0.05)
    p_demo.add_argument("--gc-window", type=int, default=1)
    p_demo.add_argument("--deadline", type=float, default=90.0)
    p_demo.add_argument("--inprocess", action="store_true", help="使用确定性进程内模拟后端")
    p_demo.add_argument("--no-gc", action="store_true", help="只解释 GC，不实际回收")
    p_demo.set_defaults(func=cmd_demo)

    p_audit = sub.add_parser("audit", help="对已有 workdir 运行参数/参与数据/回执/故障对账")
    p_audit.add_argument("workdir")
    p_audit.set_defaults(func=cmd_audit)

    p_gc = sub.add_parser("gc-explain", help="解释旧归约数据的保留/回收判定")
    p_gc.add_argument("workdir")
    p_gc.add_argument("--window", type=int, default=None)
    p_gc.add_argument("--execute", action="store_true")
    p_gc.set_defaults(func=cmd_gc)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        argv = ["demo"]
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
