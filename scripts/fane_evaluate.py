"""One of five predeclared 300 ps baseline trajectories; training never invokes this."""

import json
import sys

import fane_md_smoke as md
from fane_training import RUN

STARTS = [(123, 857), (124, 4385), (125, 1428), (126, 6672), (127, 4367)]


def main(index):
    if index not in range(len(STARTS)):
        raise ValueError("Trajectory index must be 0 through 4")
    ledger = json.loads((RUN / 'budget.json').read_text())
    if ledger['status'] not in ('completed', 'budget_exhausted', 'paused'):
        raise ValueError('Finish or budget-stop baseline training before final evaluation')
    progress = json.loads((RUN / 'progress.json').read_text())
    # Freeze the checkpoint for the full five-trajectory set on its first call.
    selection_path = RUN / 'evaluation_selection.json'
    selection = {'best': progress['best'], 'training_status': ledger['status'],
                 'training_stop_reason': ledger.get('stop_reason'), 'starts': STARTS}
    if selection_path.exists():
        if json.loads(selection_path.read_text())['best'] != selection['best']:
            raise ValueError('Selected checkpoint changed during evaluation')
    else:
        selection_path.write_text(json.dumps(selection, indent=2) + '\n')
    from pathlib import Path
    md.CHECKPOINT = Path(selection['best']['ema'])
    md.MODEL = md.CHECKPOINT.parents[2]
    md.SEED, md.INIT_IDX = STARTS[index]
    md.OUT = RUN / f'eval_seed{md.SEED}_init{md.INIT_IDX}'
    if md.OUT.exists():
        raise FileExistsError(f'Evaluation already attempted: {md.OUT}')
    md.MAX_STEPS = 600000
    md.WALL_STOP_S, md.GPU_HARD_CAP_S = 21000, 21600
    md.REFERENCE = RUN / 'diagnostics' / f'paper_reference_init{md.INIT_IDX}.npz'
    md.COLLECTION_REFERENCE = RUN / 'diagnostics/collection_reference.npz'
    # No downloads during evaluation; these artifacts were checked in preparation.
    if not md.RAW.exists() or not md.COLLECTION_REFERENCE.exists():
        raise FileNotFoundError('Prepare original-MD17 reference and collection calibration first')
    md.prepare_reference()  # Topology comes from this trajectory's own initial frame.
    md.run_md()
    md.audit()


if __name__ == '__main__':
    main(int(sys.argv[1]))
