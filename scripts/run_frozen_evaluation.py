"""Run the frozen notebook evaluation, preserving its first-attempt journals."""
import fcntl
import json
import os
import sys
from pathlib import Path
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import frozen_source  # noqa: E402
os.chdir(ROOT)
os.environ['MA_STAGE'] = 'prepare'
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
os.environ.setdefault('MPLBACKEND', 'Agg')
control = ROOT / 'runs/server_setup'
control.mkdir(parents=True, exist_ok=True)

with (control / 'final_evaluation.lock').open('a') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    # Frozen notebook code, now kept verbatim in chapter4_frozen.py and verified on load.
    ns, _, _ = frozen_source.load(ROOT, stage='prepare')
    assert ns['RUN_GPT_6_1_SOL'] is False
    protocol = ns['verify_frozen']()
    import torch
    assert torch.cuda.is_available(), 'CUDA unavailable; do not silently benchmark on CPU.'
    assert torch.cuda.device_count() == 1
    state = {'pid': os.getpid(), 'started_at': ns['now'](), 'status': 'running',
             'protocol_sha256': ns['sha_file'](ROOT / 'runs' / protocol['study_id'] / 'protocol.json'),
             'commercial_api_enabled': False, 'physical_gpu': 0,
             'cuda_device': torch.cuda.get_device_name(0)}
    state_path = control / 'final_evaluation_state.json'
    ns['save_json'](state_path, state)
    print('Frozen protocol verified; starting final evaluation on physical GPU0.', flush=True)
    try:
        ns['evaluate_all']()
        ns['verify_frozen']()
    except BaseException as error:
        state.update(status='failed', ended_at=ns['now'](), exception_type=type(error).__name__,
                     exception=str(error))
        ns['save_json'](state_path, state)
        traceback.print_exc()
        raise
    else:
        state.update(status='completed', ended_at=ns['now']())
        ns['save_json'](state_path, state)
