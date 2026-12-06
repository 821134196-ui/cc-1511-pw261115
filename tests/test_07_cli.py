"""CLI acceptance: ``python -m pointwise demo|audit|gc-explain`` as subprocesses."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run_cli(*args: str, workdir: str | None = None, timeout: int = 240):
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    cmd = [sys.executable, "-m", "pointwise", *args]
    return subprocess.run(
        cmd,
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
        # The demo may spawn no children in --inprocess mode; keep stdin closed.
        stdin=subprocess.DEVNULL,
    )


class TestCli(unittest.TestCase):
    def test_demo_inprocess_full_script(self):
        with tempfile.TemporaryDirectory(prefix="pw-cli-demo-") as td:
            proc = run_cli(
                "demo", "--inprocess", "--rounds", "3", "--workers", "4",
                "--gc-window", "1", "--workdir", td,
            )
            self.assertEqual(
                proc.returncode, 0,
                msg=f"STDOUT:\n{proc.stdout[-6000:]}\nSTDERR:\n{proc.stderr[-4000:]}",
            )
            self.assertIn("DEMO_RESULT ok=True", proc.stdout)
            self.assertIn("in-process 模拟", proc.stdout)
            # The canonical narrative is printed.
            self.assertIn("重启选择（绑定训练版本）", proc.stdout)
            self.assertIn("REUSE_ALL", proc.stdout)
            self.assertIn("late_report_after_shard_switch", proc.stdout)
            self.assertIn("全部硬性核对通过", proc.stdout)
            self.assertIn("GC 后复审", proc.stdout)
            # Result artifact on disk.
            self.assertTrue((Path(td) / "coord" / "audit" / "drill-result.json").exists())

            # The audit subcommand reconstructs and re-checks the same workdir.
            audit = run_cli("audit", td, timeout=120)
            self.assertEqual(audit.returncode, 0, msg=audit.stdout + audit.stderr)
            self.assertIn("全部硬性核对通过", audit.stdout)

            # GC explain is deterministic and mentions the four gates.
            gc = run_cli("gc-explain", td, "--window", "1", timeout=60)
            self.assertEqual(gc.returncode, 0, msg=gc.stdout + gc.stderr)
            self.assertIn("旧归约数据回收策略（可解释）", gc.stdout)
            self.assertIn("快照覆盖是回收前置条件", gc.stdout)
            self.assertIn("dry-run", gc.stdout)

    def test_demo_real_multiprocess_backend_smoke(self):
        # The default backend (no --inprocess) must drive real OS processes
        # and still report success end-to-end. The canonical script switches
        # w1 onto the round-3 shard, so it needs at least 4 rounds.
        with tempfile.TemporaryDirectory(prefix="pw-cli-real-") as td:
            proc = run_cli(
                "demo", "--rounds", "4", "--workers", "4",
                "--gc-window", "1", "--deadline", "150", "--workdir", td,
                timeout=360,
            )
            self.assertEqual(
                proc.returncode, 0,
                msg=f"STDOUT:\n{proc.stdout[-6000:]}\nSTDERR:\n{proc.stderr[-4000:]}",
            )
            self.assertIn("DEMO_RESULT ok=True", proc.stdout)
            self.assertIn("真实 multiprocessing 进程", proc.stdout)
            self.assertIn("crash_injected", proc.stdout)


if __name__ == "__main__":
    unittest.main()
