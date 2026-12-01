"""Run offline in the Modal SDK environment with unittest; no GPU calls."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

try:
    import cloud.modal.gemnet_support as launcher
except ModuleNotFoundError as exc:
    if exc.name != "modal":
        raise
    launcher = None


@unittest.skipIf(launcher is None, "Modal SDK not installed")
class LauncherTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.volume = SimpleNamespace(commit=MagicMock(), reload=MagicMock())
        p = patch.object(launcher, "volume", self.volume)
        p.start()
        self.addCleanup(p.stop)

    def test_execution_is_write_once_and_records_completion(self):
        out = self.root / "job"
        command = [sys.executable, "-c", "import os; print(os.environ['NVIDIA_TF32_OVERRIDE'])"]
        launcher.execute(command, out, 0.1, self.root)
        self.assertEqual(json.loads((out / "job.json").read_text())["status"], "completed")
        self.assertEqual((out / "stdout.log").read_text().strip(), "0")
        with self.assertRaises(FileExistsError):
            launcher.execute(command, out, 0.1, self.root)

    def test_timeout_records_failure_and_propagates(self):
        out = self.root / "job"
        with self.assertRaises(subprocess.TimeoutExpired):
            launcher.execute([sys.executable, "-c", "import time; time.sleep(1)"], out, 0.00001, self.root)
        self.assertEqual(json.loads((out / "job.json").read_text())["status"], "failed")

    def fixture(self):
        repository = self.root / "repo"
        repository.mkdir()
        volume = self.root / "volume"
        volume.mkdir()
        (repository / "results").symlink_to(volume)
        out = repository / "results/gemnet_support/test"
        out.mkdir(parents=True)
        manifest = {"molecule": "naphthalene", "stage_a": {"model_dir": str(volume / "stage_a")},
                    "replicas": [{"seed": 123 + i, "init_idx": i} for i in range(5)]}
        cfg = {"systems": {"naphthalene_gemnet_t": {}}}
        campaign = SimpleNamespace(load_campaign=lambda attempt: (out, manifest, cfg))
        sweep = SimpleNamespace()
        md = SimpleNamespace(starmap=MagicMock(return_value=[]))
        for p in (patch.dict(sys.modules, {"scripts.gemnet_support": campaign, "sweep_lambda": sweep}),
                  patch.object(launcher, "train_job", SimpleNamespace(remote=MagicMock())),
                  patch.object(launcher, "ROOT", str(repository)), patch.object(launcher, "md_job", md)):
            p.start()
            self.addCleanup(p.stop)
        return out, cfg, sweep, md

    def test_stage_a_paths_resolve_to_shared_volume_and_use_five_replicas(self):
        out, _, _, md = self.fixture()
        launcher.run_phase("stage-a", "naphthalene", "test", 6)
        jobs = md.starmap.call_args.args[0]
        self.assertEqual(len(jobs), 5)
        for cmd, record, hours in jobs:
            self.assertIn(str(self.root / "volume"), cmd[4])
            self.assertIn(str(self.root / "volume"), record)
            self.assertEqual(cmd[-1], "300.0")
            self.assertEqual(hours, 6)
        with self.assertRaises(FileExistsError):
            launcher.run_phase("stage-a", "naphthalene", "test", 6)

    def test_final_control_winner_is_not_duplicated(self):
        out, _, sweep, md = self.fixture()
        ckpt = self.root / "control.pt"
        ckpt.touch()
        sweep.lock_final = lambda cfg, include_control: {"naphthalene_gemnet_t": 0.0}
        sweep.ckpt_path = lambda *args: ckpt
        launcher.run_phase("final", "naphthalene", "test", 6)
        jobs = md.starmap.call_args.args[0]
        self.assertEqual(len(jobs), 10)  # Stage A plus control, each evaluated once
        self.assertEqual(sum(j[0][-1] == str(ckpt.resolve()) for j in jobs), 5)

    def test_tune_is_blocked_until_smoke_finishes(self):
        out, _, _, _ = self.fixture()
        with self.assertRaises(FileNotFoundError):
            launcher.run_phase("tune", "naphthalene", "test", 6)
        self.assertFalse((out / "phase_tune").exists())

    def test_tune_waits_for_healthy_siblings_before_reporting_failure(self):
        out, _, sweep, _ = self.fixture()
        (out / "smoke_passed.json").write_text("{}")
        for name in ("backend_check", "smoke_lam0", "smoke_lam0.1"):
            job = out / "jobs" / name
            job.mkdir(parents=True)
            (job / "job.json").write_text(json.dumps({"status": "completed"}))
        sweep.jobs = lambda *args: [["run-one", "--lam", "0"], ["run-one", "--lam", "1"]]
        sweep.select = MagicMock()
        completed = []

        def results(jobs, *, return_exceptions):
            self.assertTrue(return_exceptions)
            yield FileExistsError("preempted worker retry")
            completed.append("healthy sibling")
            yield None

        with patch.object(launcher, "train_job", SimpleNamespace(starmap=results)):
            with self.assertRaisesRegex(RuntimeError, "1 tune jobs failed"):
                launcher.run_phase("tune", "naphthalene", "test", 6)
        self.assertEqual(completed, ["healthy sibling"])
        sweep.select.assert_not_called()

    def test_chain_advances_only_after_success(self):
        out, _, _, _ = self.fixture()
        raw = launcher.driver.get_raw_f()
        spawn = MagicMock(return_value=SimpleNamespace(object_id="next-call"))
        with patch.object(launcher, "run_phase"), patch.object(launcher, "driver", SimpleNamespace(spawn=spawn)):
            raw("prepare", "naphthalene", "test", 6, True)
        spawn.assert_called_once_with("smoke", "naphthalene", "test", 6, True)
        spawn.reset_mock()
        with patch.object(launcher, "run_phase", side_effect=ValueError("bad smoke")), \
             patch.object(launcher, "driver", SimpleNamespace(spawn=spawn)):
            with self.assertRaises(ValueError):
                raw("smoke", "naphthalene", "test", 6, True)
        spawn.assert_not_called()
        self.assertEqual(json.loads((out / "phase_smoke.json").read_text())["status"], "failed")


if __name__ == "__main__":
    unittest.main()
