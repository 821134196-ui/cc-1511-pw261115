# Pointwise Delivery —— 版本绑定、WAL 先行、可对账的 CPU 多进程训练架构

一个**只依赖 Python 标准库**、可在 **CPU 上以多个真实操作系统进程**运行的训练交付架构。
它把「参数提交、归约组成、重启选择」全部绑定到不可变的**训练版本（Training Version）**，
要求工作进程在全局提交之前先把局部贡献写成**本地固定记录（WAL）**，
能正确处理「工人已经换到下一轮数据分片后才回报上一轮」的乱序场景，
并对「整轮重算 vs 重用已固定局部贡献」给出**逐槽位、带证据、有人话理由**的恢复决策；
快照之后何时回收旧归约数据由**四道闸门 + 追加式台账**解释；
最后用**丢回执**与**工作进程第二次故障**两类证据，把已提交参数与**实际参与的数据**
（分片指纹 + 固定记录 + 样本集合）逐位交叉核对。

- 运行环境：Python 3.11（3.10+ 即可），Linux（`multiprocessing` fork；已在 WSL2 验证）
- 第三方依赖：**无**（不需要 numpy/torch/pytest；测试用标准库 `unittest`）
- 测试：`./run_tests.sh` —— **47 个用例全部通过**（含真实 fork 进程 + SIGKILL 的端到端演练）

---

## 1. 需求 → 实现对照

| 任务原话的要求 | 实现机制 | 主要代码 | 覆盖测试 |
|---|---|---|---|
| 可在 CPU **多进程**运行 | `multiprocessing.Process`（fork）启动 4 个真实 worker 进程，文件卷上的 spool/收件箱传输；故障用 `os.kill(SIGKILL)` 真杀进程，监督进程按 incarnation 重启 | `pointwise/runtime.py` (`run_drill`)、`pointwise/worker.py` (`worker_main`)、`pointwise/faults.py` | `tests/test_06_multiprocess_e2e.py`、`tests/test_07_cli.py` |
| 工作进程在**全局提交前先写本地记录** | 计算 → 密封 `LocalContributionRecord`（自带 checksum）→ `mkstemp+fsync+os.replace+目录 fsync` 原子落盘到 `worker_dirs/<w>/wal/records/`（**固定屏障**）→ 才写 spool 回报 | `pointwise/records.py` (`LocalRecordStore.write_fixed`)、`pointwise/worker.py` (`_process_assignment`)、`pointwise/canon.py` | `tests/test_03_wal.py`、`test_02` |
| 部分进程**换数据分片后才回报上一轮** | 每轮确定性 Fisher–Yates 重新分配 worker↔shard；回报携带 `version_id/plan_digest/seq`；延迟回报由 `DelayReportRule` 门控：换片控制到达后 `_handle_switch` 先加载并校验新分片、发出 `shard_switch_loaded`，再以 `switched_before_report=true` 冲刷被延迟的上一轮固定记录（冲刷后才消费控制）；周期性 `replay_pending` 路径则要求控制已移入 `controls/done/` 才释放延迟记录，防止重启抢跑；审计按事件时间戳验证 switch ≤ 迟报 | `pointwise/data.py` (`shard_assignment_permutation`)、`pointwise/version.py`、`pointwise/worker.py` (`_handle_switch`/`replay_pending`)、`pointwise/audit.py` (`late_report_after_shard_switch`) | `test_05`  canonical 演练、`test_06` |
| 把**参数提交、归约组成、重启选择**绑定到训练版本 | `VersionedPlan` 的摘要覆盖 `seq/epoch/model_schema/base_param_digest/lr/reduce_op/全部 Slot(worker,shard,指纹,样本数,权重)`；`version_id=r<seq>-<plan_digest 前12位>`；提交记录引用 `plan_digest`、父参数摘要与逐槽位 manifest；重启选择校验 genesis→head 链、提交校验和、父摘要、模型 schema，并优先选用**序号恰在 head 的已验证快照** | `pointwise/version.py`、`pointwise/coordinator.py` (`CommitRecord`/`_commit_round`)、`pointwise/recovery.py` (`select_restart_point`)、`pointwise/snapshot.py` | `test_02`、`test_04` |
| 快照后**何时回收旧归约数据需要能解释** | `GcPlanner` 对每个版本给出四闸门判定（提交有效 / 存在序号≥该版本且校验通过的快照 / 无恢复 pin / 超出审计窗口），输出中文理由；`GcExecutor` 删除报告载荷并逐文件写 `coord/gc/decisions.jsonl`（路径/大小/sha256/闸门/理由）+ 批次 JSON；提交、manifest、回执、状态、GC 台账、**worker WAL 永久保留**；回收后审计经 WAL 复算仍通过 | `pointwise/gc.py`、`pointwise/snapshot.py` | `test_05_gc_audit.py`、`test_06` |
| 选择**整轮重算还是重用已固定局部贡献** | `RecoveryPlanner.plan_for_version` 逐槽位依次查证：协调器持久化报告 → worker WAL 有效固定记录（checksum + 贡献摘要 + plan/分片指纹/基参数四重绑定 + 不可变分片重验）；产出 `REUSE_ALL / REUSE_PARTIAL_AND_RECOMPUTE / RECOMPUTE_ALL / ALREADY_COMMITTED`，每槽 `REUSE_FIXED`（来源 `coordinator_report` 或 `worker_wal`）或 `RECOMPUTE`，决策持久化到 `coord/recovery/decision-<version>.json` | `pointwise/recovery.py` | `test_04_recovery.py`、`test_05/06` 演练断言 `REUSE_ALL` |
| 用**丢回执**和**第二次故障**核对参数与实际参与数据 | `Auditor` 六类硬性检查：提交链、参数重算（用固定贡献跑同一归约器逐位比对）、参与溯源（manifest↔版本组成↔分片重算指纹↔样本集合）、回执对账（每次 DROPPED 必须有更晚 DELIVERED + worker ack）、换片后迟报时序、w1 第二次故障对账（两次崩溃涉及的固定记录都在 seq=2 manifest 中且校验通过） | `pointwise/audit.py`、`pointwise/coordinator.py`（delivery log） | `test_05`（含篡改三类证据 + 丢回执专测）、`test_06` |

---

## 2. 快速开始

```bash
# 1) 跑全部 47 个测试（标准库 unittest，无需安装任何东西）
./run_tests.sh

# 2) 跑默认故障演练：4 个真实 worker 进程 + 全套注入 + GC + 审计
./run_demo.sh                         # 默认 5 轮，工作目录 /tmp/pointwise-delivery-drill

# 3) 快速确定性后端（进程内模拟崩溃，秒级，适合反复观察）
./run_demo.sh --inprocess --rounds 3

# 4) 对任意工作目录做独立审计 / GC 解释
PYTHONPATH=/workspace python3 -m pointwise audit /tmp/pointwise-delivery-drill
PYTHONPATH=/workspace python3 -m pointwise gc-explain /tmp/pointwise-delivery-drill --window 1
PYTHONPATH=/workspace python3 -m pointwise gc-explain /tmp/pointwise-delivery-drill --execute
```

也可以直接用模块方式（注意包未安装，需要 `PYTHONPATH` 指向仓库根，或在仓库根目录执行）：

```bash
PYTHONPATH=/workspace python3 -m pointwise demo --inprocess --rounds 4
```

预期收尾标志：

```
[pointwise] DEMO_RESULT ok=True
================ 训练架构对账审计报告 ================
[PASS] commit_chain ...
[PASS] parameter_recomputation ...
[PASS] participation_provenance ...
[PASS] receipt_reconciliation ...
[PASS] late_report_after_shard_switch ...
[PASS] second_failure_reconciled ...
总体结论: 全部硬性核对通过 ✅
```

---

## 3. 架构与一轮训练的时序

```
                 监督/编排进程 (runtime.run_drill / CLI)
                 ┌──────────────────────────────────────────────┐
                 │ Coordinator（提交/回执/链，状态全部落盘）      │
                 │ SnapshotManager（快照 + 校验）               │
                 │ GcPlanner/GcExecutor（四闸门回收 + 台账）     │
                 │ Auditor（六类交叉核对）                       │
                 └───────────┬───────────────────┬──────────────┘
              任务文件 tasks/assign-<v>.json   spool/ reports/*.json
              控制 controls/switch-r3.json     receipts → worker inbox/
                             ▲                        │
        ┌────────────────────┴──────────┐             ▼
   worker w0 (mp.Process, inc=1..3)  ...  worker w3 (mp.Process)
   WorkerAgent.tick():
     reconcile_inbox → process_controls → claim task → 计算
     → build_record → store.write_fixed  ★WAL 固定屏障（先于提交）
     → spool 回报 → (注入点: after_fix / after_deferred_publish)
```

每一轮（一个 `VersionedPlan`，seq 从 1 开始；seq=0 是 genesis 参数）：

1. **定版本**：协调器取 `seq-1` 提交的参数摘要作为 `base_param_digest`，
   用 `shard_assignment_permutation(seq, workers, shards, seed)` 生成本轮
   worker→shard 的确定性排列，构造 `VersionedPlan` 并注册
   `coord/plans/plan-<digest>.json` 与 `coord/rounds/r<seq>-<digest>/` 状态（OPEN）。
2. **派任务**：把包含完整 plan、slot 体、基参数文件与摘要的 assignment 原子发布到
   `worker_dirs/<w>/tasks/assign-<version>.json`。
3. **WAL 先行**：worker 校验 plan/槽位摘要、从 `base_params_file` 读基参数并核对摘要、
   重新加载不可变分片并验证指纹；计算分片梯度和（SSE 对 `[x,1]` 的梯度，纯 Python 顺序累加）；
   构造并密封 `LocalContributionRecord`（`record_id` 由版本+槽位确定性派生），
   **原子写入本地 WAL 记录目录并 fsync**。这一步完成后，即使进程立刻被 SIGKILL，
   局部贡献也已固定、可被恢复规划器重用。
4. **回报**：记录封装为 `Report` 写入全局 spool（`coord/spool_reports/rep-<rid>-inc<inc>.json`）；
   若该轮被延迟规则命中（演练中 w1 的 r2），记录先留在 WAL：换片控制到达后，
   先加载校验下一轮分片，再在换片屏障处冲刷旧轮报告（精确时序见 §5）；
   崩溃重启后的 `replay_pending` 只在换片控制已被消费（`controls/done/`）时才释放延迟记录。
5. **校验与归约**：协调器对每份报告做记录 checksum、贡献摘要、plan/version 一致性、
   四个绑定（shard_id / data_fingerprint / n_samples / base_param_digest）校验，
   并把报告**持久化复制**到 `coord/rounds/<v>/reports/<rid>.report.json`；
   收齐该版本全部槽位后，按槽位顺序用 `math.fsum` 做样本数加权归约，
   写参数文件与 `CommitRecord`（含 checksum、父摘要、manifest），
   **提交文件原子 rename 是全局提交点**，追加 `coord/commit.log`，
   并为每条 manifest 生成持久 `Receipt`。
6. **快照**：提交后 `SnapshotManager.take` 写 `snapshots/snap-<seq>-<param12>/`
   （先 params 后 manifest，manifest 记录提交校验和与参数校验和），追加 `snapshot.log`。
7. **回执投递与确认**：投递扫描把回执原子写入 `worker_dirs/<w>/inbox/` 并记
   `coord/delivery.log`；worker 校验回执（checksum + 提交存在 + manifest 成员）后
   在本地 `wal/acks/` 写 ack，并把 assignment 从 `claimed/` 移到 `done/`。
   丢回执规则只让前 N 次投递在途失败（记 DROPPED 事件），后续扫描自动重投。

> 关键顺序不变量：**任何全局提交都以全部槽位的本地固定记录（或协调器持久报告）为前提；
> 任何回收都以序号覆盖的已验证快照为前提；任何恢复都以版本链校验后的重启点为前提。**

---

## 4. 三个绑定到训练版本的决策

### 4.1 参数提交绑定版本

`CommitRecord` 的 `commit_checksum` 覆盖 seq、version_id、plan_digest、
parent_param_digest、param_digest、params_file、reduce_op、total_samples 与
manifest（每条含 record_id / worker_id / slot_index / shard_id / data_fingerprint /
n_samples / contribution_digest）。提交是自校验的；篡改任一字段都会让
`verify_checksum()` 失败，审计的 `commit_chain` 会报 FAIL。

### 4.2 归约组成绑定版本

`VersionedPlan.body()` 把所有 `Slot`（worker、shard、指纹、样本数、权重）与
`seq/epoch/model_schema/base_param_digest/lr/reduce_op` 一起取规范 JSON 摘要。
因此：换一个基参数、调换 worker↔shard 组成、换分片内容、改学习率或模型 schema，
都会得到**不同的 plan_digest / version_id / record_id**（`test_02` 逐项断言）。
记录 ID 是纯函数：

```
record_id = "rec-" + sha256(version_id | plan_digest | slot_index |
                            worker_id | shard_id | data_fingerprint |
                            base_param_digest)[:16]
```

同一确定性输入重算会得到同一条记录（`test_02` 验证），这是「重用固定贡献」与
「崩溃后确定性重算」等价的基础。

### 4.3 重启选择绑定版本链

`select_restart_point(coordinator, snapshot_manager, expected_model_schema)`：

- 从 genesis(seq=0) 起逐个验证提交 checksum、`parent_param_digest == 上一提交 param_digest`
  的链接、plan 中的模型 schema；任一断裂即停止并把原因写入 `rejected`；
- 在 head 版本上优先选用**校验通过且序号恰好等于 head** 的快照参数，
  否则用 head 提交的 params 文件；
- 新构造的 `Coordinator`/`SnapshotManager` 实例（模拟协调器进程重启）从同一工作目录
  重建全部状态（`test_04` 验证新实例选中 seq=3 快照，且下一版 plan 的 base 摘要
  正好等于所选摘要）。

---

## 5. 恢复决策：重用固定贡献还是整轮重算

`RecoveryPlanner.plan_for_version(plan, worker_stores, shard_resolver=..., restart_param_digest=...)`
对一个**未提交**版本逐槽位取证：

| 情形 | 槽位判定 | 轮次模式 |
|---|---|---|
| 版本状态已是 COMMITTED | 不重复归约，只对账迟报/回执 | `ALREADY_COMMITTED` |
| `force_recompute=True` 或 plan.base 与所选重启点摘要不一致（版本过期） | 全部槽位 `RECOMPUTE` | `RECOMPUTE_ALL` |
| 协调器 `rounds/<v>/reports/<rid>.report.json` 存在且记录/贡献摘要有效 | `REUSE_FIXED`，来源 `coordinator_report` | 视其余槽位 |
| 否则 worker WAL 中找到 checksum 有效、scan 通过，且 plan_digest / 分片指纹 / 基参数摘要 / shard_id 全部匹配、不可变分片重验一致 | `REUSE_FIXED`，来源 `worker_wal` | — |
| WAL 记录损坏（checksum/贡献摘要错误）、绑定不符、分片文件漂移、或根本没有记录 | `RECOMPUTE`（附具体原因） | — |
| 所有槽位可重用 | — | `REUSE_ALL` |
| 部分可重用、部分需重算 | — | `REUSE_PARTIAL_AND_RECOMPUTE` |
| 没有任何可信固定贡献 | — | `RECOMPUTE_ALL` |

决策文档（含每槽 evidence 与中文 reasons/rationale）原子写入
`coord/recovery/decision-<version_id>.json`；`coord/recovery/pins/<version_id>.pin`
还可把版本钉住，使 GC 不得回收其载荷。

###  canonical 故障脚本的恢复轨迹（`pointwise/faults.py: default_drill_plan`）

脚本被 `test_05/test_06/test_07` 反复执行并断言，时间线（真实进程运行的事件，
详见 `coord/drill-events.jsonl` 与 CLI 时间线输出）：

1. **r1**：w0–w3 正常固定/回报/提交/快照；w2 的 r1 回执第 1 次投递被丢
   （`receipt_dropped`），后续投递扫描重投成功，w2 最终 ack。
2. **r2**：w1（incarnation 1）在 `after_fix` 阶段、刚把 r2 记录
   `rec-…` 写入 WAL 后被 **SIGKILL（第一次故障）**。
3. 监督进程 reap 到退出码 -9 → 用新 `Coordinator`/`SnapshotManager` 模拟协调器重启
   → `select_restart_point` 选中 **seq=1 的已验证快照**（source=snapshot）
   → `RecoveryPlanner` 对 r2 出决策：**`REUSE_ALL`**
   （真实后端中健康兄弟的报告可能已被 pump 摄入，故 3 槽来源 `coordinator_report`、
   崩溃的 w1 槽来源 `worker_wal`；进程内批量 tick 下 4 槽均为 `worker_wal`——两种都被测试接受）。
   → w1 以 incarnation 2 在同一 WAL 目录重启（incarnation 文件持久化）。
4. 编排器检测到 w1 inc2 已启动且 r2 已发布，发布 `controls/switch-r0003.json`
   （目标分片由 seq=3 的确定性排列算出）。
5. w1 inc2 的 tick 先处理换片控制：加载并校验 r3 新分片（`shard_switch_loaded`），
   然后才冲刷被延迟的 r2 固定记录，发出
   `report_published(phase=after_deferred_publish, switched_before_report=true)`，
   随即在 `after_deferred_publish` 相位被 **SIGKILL（第二次故障）**。
   审计用事件时间戳证明 `switch@ts ≤ deferred_publish@ts`。
6. w1 incarnation 3 重启；inc2 死于消费控制之前，故 inc3 会再次处理同一换片控制
   （产生第二条 `shard_switch_loaded inc=3`，但记录已发布/协调器已有副本，去重跳过冲刷并消费控制）；
   下一次 pump 摄入迟到的 r2 报告 → r2 提交 + 快照；
   r2 回执投递，w1 inc3 校验并 ack（`receipt_acked`），claimed assignment 归档。
7. r3、r4 链式发布并全部提交、全部 16 张回执 ack；编排器发布 STOP，
   各 worker 消费 `controls/STOP.json` 后干净退出（exit 0）。
8. `finalize_drill` 跑审计 → 四闸门 GC（window=1，回收 seq1–3 共 12 个报告载荷）
   → **GC 后第二次审计**（贡献改从 worker WAL 加载）仍全部硬性通过 →
   写 `coord/audit/drill-result.json`。

---

## 6. 快照后的旧归约数据回收（可解释 GC）

回收对象仅为协调器侧的**报告载荷** `coord/rounds/<v>/reports/*.report.json`
（归约时的重负载）。对每个版本，`GcPlanner.explain(GcPolicy(audit_window=N))`
计算四道闸门，全部满足才 `eligible=True / action=RECLAIM`：

1. **提交持久且有效**：`load_commit(seq)` 校验和通过且轮次状态为 `COMMITTED`；
2. **快照覆盖并验证**：存在 `snapshots/snap-<s>-*`，`s >= v.seq`，
   且 `SnapshotManager.verify` 校验参数摘要、提交校验和与链接通过
   —— 快照覆盖是回收的**显式前置条件**，重启可直接从快照恢复而无需重放该版本；
3. **无恢复 pin**：`coord/recovery/pins/<version>.pin` 不存在；
4. **超出审计窗口**：`v.seq <= latest_verified_snapshot.seq - audit_window`
   （默认保留最新 `N=1` 个已提交版本的协调器载荷供直接复核）。

每个判定都带 `gate` 机器字段与中文 `reasons/explanation`，`render_text` 输出
完整可读策略（`GcPolicy.rule_text()`）。执行时 `GcExecutor.execute`：

- 删除前对每个文件记录 `path / size / sha256`；
- 向 `coord/gc/decisions.jsonl` 追加 `action=reclaim` 台账行（含 batch_id、gate、rationale），
  空报告目录 `rmdir`；
- 写批次说明 `coord/gc/batches/gc-<id>.json`（完整 decisions + 统计）并追加 `batch_complete`。

**永不回收**：genesis/提交记录与 `commit.log`、`rounds/<v>/state.json`、
`receipts/`、plans、snapshots、`delivery.log`、recovery 决策与 pin、GC 台账、
以及全部 `worker_dirs/<w>/wal/`（固定记录、acks、事件）。
因此 GC 后审计的 `_load_contribution` 自动回退到 worker WAL，参数仍可逐位重算
（`test_05::test_execute_deletes_payloads_but_keeps_metadata_and_wal` 与
`test_06::test_gc_ledger_and_result_artifacts` 断言 12 个文件回收、16 条 WAL
全部有效、GC 后审计通过）。重复执行 explain 是幂等的：载荷已无时该版本为 RETAIN，
说明为「暂无可回收载荷」。

---

## 7. 审计：用两类故障证据核对参数与实际参与数据

`Auditor(layout, coordinator).run(worker_stores, events, spec, pooled_samples)`
产出 `AuditReport`（硬检查任一失败则 `ok=False`）：

| 检查 | 核对内容 |
|---|---|
| `commit_chain` | genesis→head 每个提交的 checksum、父摘要链接、params 文件摘要 |
| `parameter_recomputation` | 对每个提交：取父参数 + manifest 引用的贡献（协调器报告，GC 后回退 WAL），用同一确定性归约器重算，与提交参数**逐位相等**；样本总数一致；记录 checksum/贡献摘要/record_id 与 manifest 一致 |
| `participation_provenance` | manifest 槽位 == 注册 plan 槽位；每个分片文件重新计算指纹并与 manifest 比对；本轮实际参与样本 id 集合 == plan 各槽分片样本并集 |
| `receipt_reconciliation` | 每张持久回执 checksum 有效、引用的提交/参数摘要正确；`delivery.log` 中每条 DROPPED 必须有同 record_id 且时间不更早的 DELIVERED；汇总各 worker ack/pending |
| `late_report_after_shard_switch` | 仅 canonical 脚本：w1 inc2 的 `shard_switch_loaded` 时间 ≤ 带 `switched_before_report=true` 的 r2 `report_published` 时间 |
| `second_failure_reconciled` | w1 至少两次 `crash_injected`，且每次崩溃对应 seq 的提交 manifest 中有该 worker、其 WAL 固定记录存在、checksum/record_id 一致、`fixed_at` 不晚于崩溃事件（时钟容差 1s） |
| `crash_timeline_reconciliation` | 无 w1 双故障脚本时的通用崩溃对账 |
| `training_progress`（info） | 全量 MSE 从 genesis 到最终轮下降 |

篡改检测均有测试：改最终参数文件 → `commit_chain`/`parameter_recomputation` FAIL；
改分片样本内容 → `participation_provenance` FAIL（`load_shard` 重算指纹即报错）；
改回执字段 → `receipt_reconciliation` FAIL；人为制造「DROPPED 后无重投」→ 审计失败，
随后无丢包规则重投 + worker ack → 审计转绿
（`tests/test_05_gc_audit.py::TestLostReceiptCrossCheck`）。

此外 `test_06` 用一个**独立的朴素参考实现**（不调用生产归约器，直接按确定性排列
遍历分片样本、累加 SSE 梯度）重放 4 轮，与真实多进程演练的最终提交参数比较，
最大绝对误差 < `1e-9`。

---

## 8. 工作目录与包结构

运行后工作目录（默认 `/tmp/pointwise-delivery-drill`，测试用 `tempfile`）：

```
<workdir>/
├── config.json                     # 演练配置（workers/shards/rounds/seed/lr/gc_window）
├── fault-plan.json                 # 注入脚本（崩溃/丢回执/延迟回报规则）
├── drill-events.jsonl              # 共享事件流（所有进程追加，O_APPEND + fsync）
├── data/shards/shard-00..03.json   # 不可变、带 sha256 指纹的分片
├── coord/
│   ├── plans/plan-<digest>.json    # 不可变 VersionedPlan
│   ├── commits/000000_genesis.* / 000001_r0001-<v>.commit.json + params
│   ├── commit.log / snapshot.log / delivery.log
│   ├── rounds/r0001-<digest>/
│   │   ├── state.json              # OPEN/COMMITTED + received 槽位
│   │   ├── reports/<rid>.report.json   # 协调器持久报告（GC 唯一回收对象）
│   │   └── receipts/<rid>.rcpt.json    # 持久回执
│   ├── snapshots/snap-000001-<param12>/{params.json,manifest.json}
│   ├── recovery/decision-<version>.json + pins/<version>.pin
│   ├── gc/decisions.jsonl + batches/gc-<id>.json
│   ├── spool_reports/              # worker→协调器 文件传输缓冲
│   ├── spool_rejected/
│   └── audit/audit-drill-*.json、audit-cli-*.json、drill-result.json
└── worker_dirs/w0..w3/
    ├── incarnation                  # 当前 incarnation
    ├── wal/records/rec-*.json      # ★ 本地固定贡献记录（永久保留）
    ├── wal/acks/<rid>.ack.json     # 回执确认
    ├── wal/invalid/                # 损坏记录隔离区
    ├── wal/events.jsonl
    ├── tasks/                      # 待领 assignment
    ├── claimed/                    # 已领取（完成后归档 done/）
    ├── done/
    ├── controls/switch-r0003.json + controls/done/、STOP.json
    └── inbox/<rid>.rcpt.json       # 投递到 worker 的回执
```

Python 包 `pointwise/`（全部标准库）：

| 模块 | 职责 |
|---|---|
| `canon.py` | 规范 JSON、sha256、原子写（temp+fsync+rename+目录 fsync）、JSONL 追加/读取 |
| `data.py` | 数据集生成、连续分片、分片指纹、确定性轮次排列、分片加载验指纹 |
| `model.py` | `ModelSpec`、确定性初始化、分片梯度和、样本加权归约（`math.fsum`）、MSE、参考轮 |
| `version.py` | `Slot` / `VersionedPlan`（摘要、version_id、record_id）、`build_plan` |
| `records.py` | `LocalContributionRecord` 密封/校验、`LocalRecordStore`（WAL/scan/quarantine/ack/incarnation） |
| `coordinator.py` | `Report/Receipt/CommitRecord`、`Coordinator`（注册计划、摄入校验、提交、回执投递、delivery 日志） |
| `snapshot.py` | 快照创建与校验、`latest_verified` |
| `recovery.py` | `select_restart_point`、`RecoveryPlanner`、决策/ pin |
| `gc.py` | `GcPolicy/GcPlanner/GcExecutor` 四闸门解释、台账与批次 |
| `audit.py` | 六类对账检查与中文报告 |
| `faults.py` | 崩溃/丢回执/延迟规则、`default_drill_plan`、`FaultInjector`（模拟异常或真 SIGKILL）、事件日志 |
| `worker.py` | `WorkerAgent` 状态机与可 pickle 的 `worker_main` 进程入口 |
| `runtime.py` | `DrillConfig/DrillContext/DrillResult`、`run_drill`（真实多进程）、`run_inprocess_drill`（确定性模拟）、剧本驱动、重启/恢复决策、finalize（审计+GC+复审） |
| `cli.py` / `__main__.py` | `demo` / `audit` / `gc-explain` 命令行 |

测试 `tests/`：

| 文件 | 用例数 | 覆盖 |
|---|---|---|
| `test_01_core.py` | 6 | 规范摘要、数据/指纹/排列、分片归约==池化梯度、损失下降 |
| `test_02_version_commit.py` | 6 | 版本摘要对各绑定敏感、record_id 稳定、WAITING→COMMITTED 链、回执、幂等重复/迟报、错误绑定拒绝、新实例重开链 |
| `test_03_wal.py` | 5 | WAL 密封持久化、篡改检出+隔离、ack/pending 生命周期、拒绝未密封记录、incarnation 持久化 |
| `test_04_recovery.py` | 10 | REUSE_ALL / 部分重用 / 损坏+缺失 / 过期基参数 / force / 已提交；重启选快照、schema 拒绝、链缺口止步、pin；纯训练审计 |
| `test_05_gc_audit.py` | 10 | 四闸门选择、执行回收+元数据/WAL 存活+GC 后审计、无快照阻挡、pin 阻挡、幂等；参数/分片/回执篡改检出；丢回执专测；进程内 canonical 全剧本 |
| `test_06_multiprocess_e2e.py` | 8 | **真实 fork 进程 + 2 次 SIGKILL + 丢回执**：结果 ok、事件计数、重启选择、r2 REUSE_ALL、全部硬检查（含 GC 后）、GC 台账 12 文件、WAL 16 条有效、朴素参考参数误差 <1e-9、子进程 `audit` |
| `test_07_cli.py` | 2 | 子进程 `python -m pointwise demo --inprocess`（+ audit/gc-explain）与**默认真实多进程** CLI 冒烟 |

合计 **47 个用例**（6+6+5+10+10+8+2），`./run_tests.sh` 约 30 秒（WSL2 上含真实进程演练）。

---

## 9. 设计说明与扩展边界

- **为什么用文件卷而不是队列/RPC**：任务要求的核心是「本地记录先于全局提交」与
  「崩溃/重启后可从磁盘解释一切」。文件 + 原子 rename + 追加日志让每个状态转换都有
  可审计的持久物证，且多进程通过 `O_APPEND` 小写与原子 rename 安全协作；
  协议不依赖网络或第三方中间件，便于在受限 CPU 环境评审。
- **模型是确定性纯 Python 线性回归**：这是有意的——架构验证的是**交付协议与对账逻辑**，
  确定性算子保证审计能把提交参数逐位重算。把 `model.py` 中的贡献计算替换为真实
  框架的梯度（只要贡献载荷是带摘要的可序列化结构、归约满足样本加权语义），
  版本绑定、WAL、恢复、GC、审计流程无需改动。
- **进程模型**：协调器逻辑运行在编排/监督进程内（演练中它本身就是恢复决策者），
  训练工作在独立 OS 进程；`WorkerAgent` 同时有 `simulate=True` 的进程内后端，
  用于快速确定性测试，两条后端共用同一套协议代码与磁盘布局。
- **平台**：崩溃注入在真实后端调用 `os.kill(os.getpid(), SIGKILL)`；
  fork 启动方式在 Linux/macOS 可用，Windows 上请使用 WSL2 或在 Linux 容器中运行
  （测试与脚本按 Linux 编写）。
- 本仓库不包含 git 提交；如需提交，建议 `git add pointwise tests run_tests.sh run_demo.sh README.md`。
