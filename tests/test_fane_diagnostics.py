import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('fane_diagnostics', ROOT / 'scripts/fane_diagnostics.py')
diagnostics = importlib.util.module_from_spec(spec)
spec.loader.exec_module(diagnostics)
sys.modules['fane_diagnostics'] = diagnostics


def test_threshold_reports_outlier_without_changing_rule():
    positions = np.zeros((1001, 2, 3))
    positions[:, 1, 0] = 1.01
    positions[-1, 1, 0] = 1.46
    result = diagnostics.threshold_summary(positions, np.array([[0, 1]]), np.array([1.]))
    assert result['p99_9_frame_max_deviation_A'] == pytest.approx(0.01)
    assert result['max_deviation_A'] == pytest.approx(0.46)
    assert result['collection_threshold_A'] == pytest.approx(0.51)
    assert result['collection_at_or_above_evaluation']
    assert result['max_frame_index'] == 1000


def test_preparation_uses_effective_training_records_only(tmp_path):
    data = tmp_path / 'data'
    validation = {'splits': {}}
    for split, count in (('train', 9499), ('val', 499), ('test', 9999)):
        (data / split).mkdir(parents=True)
        (data / split / 'data.lmdb').touch()
        (data / split / 'nequip_npz.npz').touch()
        validation['splits'][split] = {'upstream_loader': count}
    (data / 'validation.json').write_text(json.dumps(validation))
    positions = np.zeros((9500, 2, 3))
    positions[:, 1, 0] = 1.
    positions[-1, 1, 0] = 3.  # The upstream loader does not train on this record.
    np.savez(data / 'train/nequip_npz.npz', R=positions, z=np.array([6, 1]))
    summary = diagnostics.prepare_threshold(data, tmp_path / 'diagnostics')
    assert summary['frames'] == 9499
    assert summary['stored_train_frames'] == 9500
    assert summary['collection_threshold_A'] == pytest.approx(0.05)


@pytest.fixture
def harmonic_atoms():
    ase = pytest.importorskip('ase')
    from ase.calculators.calculator import Calculator, all_changes

    class Harmonic(Calculator):
        implemented_properties = ['energy', 'forces']

        def __init__(self):
            super().__init__()
            self.calls = 0

        def calculate(self, atoms=None, properties=('energy', 'forces'), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            self.calls += 1
            delta = atoms.positions[1] - atoms.positions[0]
            length = np.linalg.norm(delta)
            slope = 20. * (length - 1.)
            self.results = {'energy': 10. * (length - 1.) ** 2,
                            'forces': np.array([slope * delta / length, -slope * delta / length])}

    def create():
        atoms = ase.Atoms('CH', positions=[[0, 0, 0], [1.01, 0, 0]], cell=[30, 30, 30], pbc=True)
        atoms.calc = Harmonic()
        atoms.set_velocities([[0., 0., 0.], [0.5, 0., 0.]])
        return atoms

    return create


def test_window_eviction_first_event_force_sign_and_cache(harmonic_atoms, tmp_path):
    atoms = harmonic_atoms()
    bonds, means = np.array([[0, 1]]), np.array([1.])
    window = diagnostics.FailureWindow(tmp_path, bonds, means,
                                      {'bonds': bonds, 'means_A': means, 'threshold_A': 0.2})
    for step in range(62):
        atoms.positions[1, 0] = 1.01 if step < 60 else 1.6
        atoms.get_forces()  # The integrator's required model evaluation.
        calls = atoms.calc.calls
        window.observe(atoms, step)
        assert atoms.calc.calls == calls
    with np.load(tmp_path / 'bond_failure_full_step_window.npz') as saved:
        np.testing.assert_array_equal(saved['step'], np.arange(10, 61))
        assert saved['bond_length_A'][-1] == pytest.approx(1.6)
        assert saved['inward_force_projection_eV_A'][-1] == pytest.approx(24.)
        assert saved['max_force_eV_A'][-1] == pytest.approx(12.)
        assert saved['energy_eV'][-1] == pytest.approx(3.6)
    events = json.loads((tmp_path / 'window_events.json').read_text())
    assert events['collection']['step'] == events['bond_failure_full_step']['step'] == 60


def test_recording_does_not_change_native_nosehoover_trajectory(harmonic_atoms, tmp_path):
    from ase import units
    upstream = Path('/tmp/fane-upstream-pilot') / 'mdsim/md/integrator.py'
    if not upstream.exists():
        pytest.skip('Pinned MDsim source required')
    spec = importlib.util.spec_from_file_location('pinned_integrator', upstream)
    integrators = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(integrators)
    outcomes = []
    for record in (False, True):
        atoms = harmonic_atoms()
        engine = integrators.NoseHoover(atoms, timestep=0.5 * units.fs,
                                        temperature=500 * units.kB, ttime=20.)
        if record:
            bonds, means = np.array([[0, 1]]), np.array([1.])
            window = diagnostics.FailureWindow(tmp_path, bonds, means,
                                              {'bonds': bonds, 'means_A': means, 'threshold_A': 0.2})
            engine.attach(lambda: window.observe(atoms, engine.nsteps), interval=1)
        engine.run(80)
        outcomes.append((atoms.positions.copy(), atoms.get_momenta(), engine.zeta, atoms.calc.calls))
    for plain, recorded in zip(*outcomes):
        np.testing.assert_array_equal(plain, recorded)
