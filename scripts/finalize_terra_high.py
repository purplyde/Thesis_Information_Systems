"""Wait for high execution to finish, then audit saved evidence offline."""
import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

try:
    from scripts import audit_terra_high_evaluation as audit
except ModuleNotFoundError:
    import audit_terra_high_evaluation as audit

runner = audit.runner
FOLDER = runner.ROOT / 'runs/api_extension/banking77_main_v1_terra_high_v1'


def save_status(state, **extra):
    value = {'state': state, 'updated_at': datetime.now(timezone.utc).isoformat(),
             'inference_requests_sent': 0, **extra}
    path = FOLDER / 'evaluation_finalization_status.json'
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def main():
    while True:
        status = runner.read(FOLDER / 'evaluation_supervisor_status.json')
        if status.get('state') == 'completed':
            break
        if status.get('state') in ('stopped_for_inspection', 'supervisor_error'):
            save_status('awaiting_manual_inspection', supervisor_state=status['state'],
                        reason='Execution stopped; offline completion audit has not run. Relaunch finalizer after inspected execution resumes.')
            return
        save_status('waiting_for_execution', supervisor_state=status.get('state'))
        time.sleep(30)
    # Verify the frozen sources before executing an offline audit. Network is
    # additionally blocked in-process: this worker cannot submit model requests.
    # Sources edited after the run was archived are allowed and disclosed; changes before it are not.
    setup = runner.read(FOLDER / 'setup_verification.json')
    later = runner.frozen_source.changed_after_archive(runner.ROOT, setup['source_sha256'],
                                                       FOLDER / 'evaluation_completion.json')
    save_status('auditing_saved_results', sources_changed_after_archive=later)
    with patch.object(runner.requests.sessions.Session, 'request',
                      side_effect=RuntimeError('Network forbidden during offline finalization')):
        audit.audit_evaluation()
    shutil.copyfile(__file__, FOLDER / 'archive/finalize_terra_high.py')
    save_status('completed', completion_report='EVALUATION_REPORT.md',
                note='Execution and offline audit complete. Paired comparison export and final Git archive remain separate steps.')
    # The finalizer's own log can still be open; explicitly exclude it rather
    # than record a misleading checksum for a growing file.
    exclude = {'evaluation_artifact_checksums.json', 'evaluation_finalizer.log'}
    (FOLDER / 'evaluation_artifact_checksums.json').write_text(json.dumps({
        'captured_at': datetime.now(timezone.utc).isoformat(),
        'phase': 'completed execution and offline audit',
        'excluded_growing_files': ['evaluation_finalizer.log'],
        'files': {str(p.relative_to(FOLDER)): runner.sha(p) for p in sorted(FOLDER.rglob('*'))
                  if p.is_file() and p.name not in exclude}}, indent=2) + '\n')


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        save_status('audit_failed', reason=str(error))
        raise
