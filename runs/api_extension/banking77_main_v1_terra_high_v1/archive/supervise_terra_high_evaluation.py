"""Resume the unchanged Terra runner after bounded transient service-error waits.

No failed case is retried. This supervisor only schedules new runner processes;
the frozen runner retains authority over case order, journals and first attempts.
"""
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / 'runs/api_extension/banking77_main_v1_terra_high_v1'
BASE_DELAY_S = 60
MAX_LAUNCHES = 10
MAX_CONSECUTIVE_SERVICE_ERRORS = 3


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def append(path, value):
    with path.open('a') as stream:
        stream.write(json.dumps(value) + '\n')
        stream.flush()
        os.fsync(stream.fileno())


def checkpoint(folder, manifest):
    result = {'recorded': 0, 'provider_completed': 0, 'profiles': {}, 'latest_failure': None}
    for entry in manifest['api_profiles']:
        directory = folder / 'test' / manifest['extension_id'] / entry['key'].replace(':', '__')
        ids, submitted = set(), set()
        completed = 0
        for filename, seen in (('responses.jsonl', ids), ('submissions.jsonl', submitted)):
            path = directory / filename
            if not path.exists():
                continue
            with path.open() as stream:
                for line in stream:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    if row['sample_id'] in seen:
                        raise RuntimeError('Duplicate first-attempt journal record.')
                    seen.add(row['sample_id'])
                    if filename == 'responses.jsonl':
                        completed += row.get('provider_status') == 'completed'
                        if row.get('failure_category') == 'transport_failure':
                            event = {k: row.get(k) for k in ('profile', 'sample_id', 'http_status', 'ended_at', 'payload')}
                            event['ended_at'] = row.get('ended_at') or row['started_at']
                            previous = result['latest_failure']
                            if previous is None or event['ended_at'] > previous['ended_at']:
                                result['latest_failure'] = event
        expected = set(manifest['test_case_order'])
        if not ids <= submitted <= expected:
            raise RuntimeError('Submission/response IDs differ from the frozen cases.')
        result['profiles'][entry['key']] = {'recorded': len(ids), 'submitted': len(submitted),
                                           'provider_completed': completed, 'planned': len(expected)}
        result['recorded'] += len(ids)
        result['provider_completed'] += completed
    return result


def is_transient_service_error(error):
    if error is None:
        return False
    if error.get('http_status') == 503:
        return True
    payload = error.get('payload')
    detail = payload.get('error') if isinstance(payload, dict) else None
    return (error.get('http_status') == 500 and isinstance(detail, dict)
            and detail.get('type') == 'server_error')


def recovery_decision(before, after, launches, streak):
    """Only a new saved 503 or confirmed 500 server_error can allow recovery."""
    error = after['latest_failure']
    if not is_transient_service_error(error) or error == before['latest_failure']:
        return {'continue': False, 'reason': 'No new recognized transient service error; inspect the stopped runner.'}
    streak = 1 if after['provider_completed'] > before['provider_completed'] else streak + 1
    if streak >= MAX_CONSECUTIVE_SERVICE_ERRORS or launches >= MAX_LAUNCHES:
        return {'continue': False, 'reason': 'Bounded service-error recovery limit reached.', 'streak': streak}
    return {'continue': True, 'delay_s': BASE_DELAY_S * 2 ** (streak - 1), 'streak': streak}


def run():
    folder = FOLDER
    hold = read(folder / 'execution_hold.json')
    if (hold.get('hold') is not False or 'evaluate' not in hold.get('authorized_stages', [])
            or not hold.get('direct_user_authorization')):
        raise RuntimeError('Terra-high execution is on hold; waiting for the user go.')
    manifest = read(folder / 'manifest.json')
    runner = ROOT / 'scripts/run_terra_high_api.py'
    expected_sha = manifest['runner_sha256']
    status_path = folder / 'evaluation_supervisor_status.json'
    status = {'supervisor_pid': os.getpid(), 'started_at': now(), 'launches': 0,
              'policy': {'base_delay_s': BASE_DELAY_S, 'max_launches': MAX_LAUNCHES,
                         'max_consecutive_transient_stops_without_success': MAX_CONSECUTIVE_SERVICE_ERRORS,
                         'recognized_errors': ['HTTP 503', 'HTTP 500 with error.type=server_error'],
                         'failed_case_retries': 0}, 'state': 'starting'}
    with (folder / 'evaluation_supervisor.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # Do not overlap a manually launched worker.
        with (folder / 'runner.lock').open('a') as runtime_lock:
            fcntl.flock(runtime_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(runtime_lock, fcntl.LOCK_UN)
        before = checkpoint(folder, manifest)
        status['checkpoint_captured_at'] = now()
        streak = 1
        initial_error = before['latest_failure']
        delay = 0
        if initial_error is not None:
            if not is_transient_service_error(initial_error):
                raise RuntimeError('Latest failure is not a recognized transient service error; manual inspection required.')
            age = (datetime.now(timezone.utc) - datetime.fromisoformat(initial_error['ended_at'])).total_seconds()
            delay = max(0, BASE_DELAY_S - age)
        while True:
            if read(folder / 'execution_hold.json').get('hold') is not False:
                raise RuntimeError('Evaluation hold is active.')
            if hashlib.sha256(runner.read_bytes()).hexdigest() != expected_sha:
                raise RuntimeError('Frozen Terra runner changed; refusing to launch.')
            status.update(state='waiting' if delay else 'starting', updated_at=now(),
                          checkpoint=before, next_delay_s=delay)
            save(status_path, status)
            if delay:
                print(f'Supervisor: waiting {delay:.0f}s after recorded service error; failed cases will not be retried.', flush=True)
                # Recheck an explicit stop/hold during long waits.
                until = time.monotonic() + delay
                while time.monotonic() < until:
                    time.sleep(min(5, max(0, until - time.monotonic())))
                    if read(folder / 'execution_hold.json').get('hold') is not False:
                        raise RuntimeError('Evaluation hold activated during recovery wait.')
            command = [str(ROOT / 'ma_env/bin/python'), '-u', str(runner), 'evaluate']
            with (folder / 'evaluation_execution.log').open('ab', buffering=0) as log:
                log.write(f'\nSupervised resume {now()}: {before["recorded"]} first attempts preserved; continue with unsubmitted cases.\n'.encode())
                worker = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL,
                                          stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            status['launches'] += 1
            launch = {'launched_at': now(), 'pid': worker.pid, 'command': command,
                      'cwd': str(ROOT), 'log': 'evaluation_execution.log',
                      'extension_id': manifest['extension_id'], 'planned_requests': len(manifest['test_case_order']) * 3,
                      'resume': True, 'supervisor_pid': os.getpid(),
                      'prior_recorded_attempts': before['recorded'],
                      'record_type': 'Supervised launch event; check evaluation_supervisor_status.json for live state.'}
            append(folder / 'evaluation_launches.jsonl', launch)
            save(folder / 'evaluation_launch.json', launch)
            status.update(state='running', worker_pid=worker.pid, updated_at=now())
            save(status_path, status)
            print(f'Supervisor: worker {worker.pid} running from {before["recorded"]} saved attempts.', flush=True)
            while True:
                try:
                    code = worker.wait(timeout=30)
                    break
                except subprocess.TimeoutExpired:
                    status.update(updated_at=now())
                    save(status_path, status)
            after = checkpoint(folder, manifest)
            status.update(checkpoint=after, checkpoint_captured_at=now(), worker_exit_code=code, updated_at=now())
            if code == 0 and all(p['recorded'] == p['planned'] for p in after['profiles'].values()):
                status.update(state='completed', completed_at=now())
                save(status_path, status)
                print('Supervisor: full evaluation completed; every planned case has a first-attempt record.', flush=True)
                return
            decision = recovery_decision(before, after, status['launches'], streak)
            append(folder / 'evaluation_recovery_events.jsonl', {
                'at': now(), 'worker_exit_code': code, 'before_recorded': before['recorded'],
                'after_recorded': after['recorded'], 'failure': after['latest_failure'], 'decision': decision})
            if not decision['continue']:
                status.update(state='stopped_for_inspection', reason=decision['reason'])
                save(status_path, status)
                print('Supervisor stopped:', decision['reason'], flush=True)
                return
            delay, streak, before = decision['delay_s'], decision['streak'], after


if __name__ == '__main__':
    try:
        run()
    except Exception as error:
        path = FOLDER / 'evaluation_supervisor_status.json'
        status = read(path) if path.exists() else {}
        status.update(state='supervisor_error', updated_at=now(), reason=str(error))
        save(path, status)
        raise
