"""Offline Modal orchestration tests: subprocesses, volume calls and spawning mocked.

Also runnable in the SDK environment without pytest:
python -m unittest discover -s tests -p test_fane_launcher.py
"""

import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

try:
    import cloud.modal.fane_training as launcher
except ModuleNotFoundError as exc:
    if exc.name != 'modal':
        raise
    launcher = None


@unittest.skipIf(launcher is None, 'Modal SDK not installed in this test interpreter')
class LauncherTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.run_segment = launcher.segment.get_raw_f()
        self.prepare = launcher.prepare_run.get_raw_f()
        self.spawn = MagicMock(return_value=SimpleNamespace(object_id='mock-call'))
        self.volume = SimpleNamespace(reload=MagicMock(), commit=MagicMock())
        for name, value in (('RUN', self.root), ('volume', self.volume),
                            ('segment', SimpleNamespace(spawn=self.spawn))):
            patcher = patch.object(launcher, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.ledger = {'budget_s': 72 * 3600, 'charged_s': 0.,
                       'next_segment': 0, 'status': 'prepared'}
        launcher.write_json(self.root / 'budget.json', self.ledger)

    def result(self, reason='segment_complete'):
        launcher.write_json(self.root / 'segment_result.json',
                            {'stop_reason': reason, 'epoch_allowance_s': 3600.})

    def process(self, returncode=0):
        process = MagicMock()
        process.__enter__.return_value = process
        process.returncode = returncode
        process.poll.return_value = returncode
        return process

    def test_flat_container_entrypoint_has_its_package_imports(self):
        root = Path(__file__).resolve().parents[1]
        for source, destination in (
                ('cloud/modal/fane_training.py', 'fane_training.py'),
                ('cloud/modal/fane_pilot.py', 'cloud/modal/fane_pilot.py'),
                ('scripts/fane_training.py', 'scripts/fane_training.py')):
            target = self.root / destination
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(root / source, target)
        subprocess.run([sys.executable, '-c',
                        'import modal; modal.is_local=lambda: False; import fane_training'],
                       cwd=self.root, check=True)

    def test_success_chains_without_resetting_budget(self):
        self.result()
        reservations = []
        self.volume.commit.side_effect = lambda: reservations.append(
            json.loads((self.root / 'budget.json').read_text())['charged_s'])
        with patch.object(launcher.subprocess, 'Popen', return_value=self.process()), \
                patch.object(launcher.time, 'monotonic', return_value=1000.):
            result = self.run_segment(0)
        self.assertEqual(reservations[0], 23 * 3600)
        self.assertEqual(result['charged_s'], 120)
        self.assertEqual(result['next_segment'], 1)
        self.assertEqual(result['status'], 'queued')
        self.spawn.assert_called_once_with(1, molecule="naphthalene")

    def test_aspirin_segment_keeps_config_output_and_continuation_separate(self):
        self.result()
        with patch.object(launcher, 'run_paths', return_value=(self.root, Path('/opt/train_aspirin.yml'))), \
                patch.object(launcher.subprocess, 'Popen', return_value=self.process()) as popen:
            result = self.run_segment(0, molecule='aspirin')
        command = popen.call_args.args[0]
        self.assertEqual(command[command.index('--config') + 1], '/opt/train_aspirin.yml')
        self.assertEqual(command[command.index('--run-dir') + 1], str(self.root))
        self.assertEqual(result['status'], 'queued')
        self.spawn.assert_called_once_with(1, molecule='aspirin')

    def test_aspirin_prepare_validates_data_before_creating_run(self):
        run = self.root / 'aspirin'
        with patch.object(launcher, 'run_paths', return_value=(run, Path('/opt/train_aspirin.yml'))), \
                patch.object(launcher.subprocess, 'check_output', side_effect=['{}', 'packages']), \
                patch.object(launcher.subprocess, 'run') as prepare:
            self.assertEqual(self.prepare(7200, False, molecule='aspirin'), 0)
        prepare.assert_called_once_with([launcher.PYTHON, '/opt/fane_prepare_aspirin.py'], check=True)
        self.assertTrue((run / 'provenance.json').exists())
        with patch.object(launcher, 'run_paths', return_value=(run, Path('/opt/train_aspirin.yml'))):
            with self.assertRaises(FileExistsError):
                self.prepare(7200, False, molecule='aspirin')
        self.assertEqual(json.loads((self.root / 'budget.json').read_text()), self.ledger)

    def test_aspirin_recipe_changes_only_molecule(self):
        root = Path(__file__).resolve().parents[1] / 'configs/reproduce'
        naphthalene = (root / 'fane_gemnet_t_naphthalene/train.yml').read_text()
        aspirin = (root / 'fane_gemnet_t_aspirin/train.yml').read_text()
        self.assertIn('molecule: aspirin', aspirin)
        aspirin = aspirin.replace('molecule: aspirin', 'molecule: naphthalene')
        self.assertEqual(aspirin, naphthalene)
        self.assertNotEqual(launcher.run_paths('aspirin')[0], launcher.run_paths('naphthalene')[0])
        with self.assertRaises(ValueError):
            launcher.run_paths('ethanol')

    def extension_fixture(self):
        ledger = dict(self.ledger, budget_s=86400., charged_s=82850.,
                      next_segment=2, status='budget_exhausted')
        launcher.write_json(self.root / 'budget.json', ledger)
        raw, ema = self.root / 'resume.pt', self.root / 'ema.pt'
        raw.touch()
        ema.touch()
        progress = {'epoch': 90, 'identity': {'source': 'unchanged'},
                    'resume': str(raw), 'best': {'ema': str(ema)}}
        launcher.write_json(self.root / 'progress.json', progress)
        return ledger, progress

    def test_extension_adds_only_requested_time_and_preserves_checkpoint(self):
        ledger, progress = self.extension_fixture()
        extend = launcher.extend_run.get_raw_f()
        with patch.object(launcher.subprocess, 'check_output', return_value=json.dumps(progress['identity'])):
            self.assertEqual(extend(43200, 90, 'naphthalene'), 2)
        updated = json.loads((self.root / 'budget.json').read_text())
        self.assertEqual(updated['budget_s'], ledger['charged_s'] + 43200)
        self.assertEqual(updated['charged_s'], ledger['charged_s'])
        self.assertEqual(updated['status'], 'prepared')
        self.assertEqual(updated['extensions'][0]['previous_budget_s'], 86400)
        self.assertEqual(json.loads((self.root / 'progress.json').read_text()), progress)
        with self.assertRaisesRegex(ValueError, 'budget-exhausted'):
            extend(43200, 90, 'naphthalene')
        self.spawn.assert_not_called()

    def test_extension_rejects_wrong_epoch_identity_missing_checkpoint_and_overspend(self):
        ledger, progress = self.extension_fixture()
        extend = launcher.extend_run.get_raw_f()
        with self.assertRaisesRegex(ValueError, 'authorized epoch'):
            extend(43200, 89, 'naphthalene')
        with self.assertRaisesRegex(ValueError, 'cumulative cap'):
            extend(launcher.MAX_BUDGET_S, 90, 'naphthalene')
        with patch.object(launcher.subprocess, 'check_output', return_value='{}'):
            with self.assertRaisesRegex(ValueError, 'identity'):
                extend(43200, 90, 'naphthalene')
        Path(progress['resume']).unlink()
        with patch.object(launcher.subprocess, 'check_output', return_value=json.dumps(progress['identity'])):
            with self.assertRaises(FileNotFoundError):
                extend(43200, 90, 'naphthalene')
        self.assertEqual(json.loads((self.root / 'budget.json').read_text()), ledger)
        self.volume.commit.assert_not_called()

    def test_scientific_stop_does_not_spawn_training_or_evaluation(self):
        self.result('lr_floor')
        with patch.object(launcher.subprocess, 'Popen', return_value=self.process()):
            result = self.run_segment(0)
        self.assertEqual(result['status'], 'completed')
        self.spawn.assert_not_called()

    def test_failed_attempt_retains_charge_and_does_not_retry(self):
        with patch.object(launcher.subprocess, 'Popen', return_value=self.process(1)):
            with self.assertRaises(launcher.subprocess.CalledProcessError):
                self.run_segment(0)
        result = json.loads((self.root / 'budget.json').read_text())
        self.assertEqual(result['charged_s'], 23 * 3600)
        self.assertEqual(result['status'], 'failed')
        self.spawn.assert_not_called()
        self.assertEqual(self.prepare(72 * 3600, True), 1)
        with self.assertRaisesRegex(ValueError, 'original cumulative budget'):
            self.prepare(168 * 3600, True)

    def test_stale_dispatch_is_rejected_before_starting_subprocess(self):
        with patch.object(launcher.subprocess, 'Popen') as popen:
            with self.assertRaisesRegex(ValueError, 'Stale or duplicate'):
                self.run_segment(9)
        popen.assert_not_called()

    def test_wall_timeout_kills_process_group_and_retains_reservation(self):
        process = self.process()
        process.poll.return_value = None
        process.pid = 12345
        with patch.object(launcher.subprocess, 'Popen', return_value=process), \
                patch.object(launcher.time, 'monotonic', side_effect=[0., 90000.]), \
                patch.object(launcher.os, 'killpg') as kill:
            with self.assertRaises(TimeoutError):
                self.run_segment(0)
        kill.assert_called_once_with(12345, launcher.signal.SIGKILL)
        result = json.loads((self.root / 'budget.json').read_text())
        self.assertEqual(result['charged_s'], 23 * 3600)
        self.spawn.assert_not_called()


if __name__ == '__main__':
    unittest.main()
