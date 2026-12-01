"""Watch saved Terra-high journal counts; read-only, no API requests."""
import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / 'runs/api_extension/banking77_main_v1_terra_high_v1'


def read(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


class Journal:
    def __init__(self, path):
        self.path = path
        self.identity = None
        self.offset = 0
        self.ids = set()
        self.valid = 0
        self.completed = 0
        self.http = 0
        self.duplicates = 0

    def update(self):
        if not self.path.exists():
            return
        info = self.path.stat()
        identity = (info.st_dev, info.st_ino)
        if self.identity != identity or info.st_size < self.offset:
            self.__init__(self.path)
            self.identity = identity
        with self.path.open('rb') as stream:
            stream.seek(self.offset)
            while True:
                line = stream.readline()
                # Leave a currently-being-written record for the next refresh.
                if not line or not line.endswith(b'\n'):
                    break
                row = json.loads(line)
                self.offset = stream.tell()
                if row['sample_id'] in self.ids:
                    self.duplicates += 1
                    continue
                self.ids.add(row['sample_id'])
                self.valid += bool(row.get('valid_response'))
                self.completed += row.get('provider_status') == 'completed'
                self.http += bool(row.get('http_status'))


def alive(pid):
    if not pid:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--once', action='store_true')
    parser.add_argument('--interval', type=float, default=5)
    args = parser.parse_args()
    if args.interval <= 0:
        parser.error('--interval must be positive')
    manifest = read(FOLDER / 'manifest.json')
    if not manifest:
        parser.error('Terra-high manifest not found')
    entries = manifest['api_profiles']
    journals = {(phase, e['key']): Journal(FOLDER / phase / manifest['extension_id'] /
                e['key'].replace(':', '__') / 'responses.jsonl')
                for phase in ('pilot', 'test') for e in entries}
    while True:
        for journal in journals.values():
            journal.update()
        status = read(FOLDER / 'evaluation_supervisor_status.json')
        hold = read(FOLDER / 'execution_hold.json')
        pilot = read(FOLDER / 'pilot_launch.json')
        if hold.get('hold') is True:
            state = 'held'
        elif status:
            state = status.get('state', 'unknown supervisor state')
            if state == 'running' and not alive(status.get('worker_pid')):
                state = 'worker exited; awaiting supervisor update'
        elif alive(pilot.get('pid')):
            state = 'technical pilot running'
        else:
            state = 'between stages; see pilot log/review'
        if sys.stdout.isatty():
            print('\033[2J\033[H', end='')
        print('Terra HIGH | ' + datetime.now(ZoneInfo('Europe/Berlin')).strftime('%Y-%m-%d %H:%M:%S %Z'))
        print('State:', state)
        for phase, n in [('pilot', len(manifest['pilot_cases'])), ('test', len(manifest['test_cases']))]:
            total = sum(len(journals[phase, e['key']].ids) for e in entries)
            planned = n * len(entries)
            print(f'{phase.upper()}: {total:,}/{planned:,} first attempts recorded ({100 * total / planned:.2f}%)')
            for e in entries:
                j = journals[phase, e['key']]
                print(f'  {e["condition"]:16s} {len(j.ids):5,d}/{n:,} | valid {j.valid:,} | HTTP failures {j.http}')
                if j.duplicates:
                    print('  WARNING: duplicate journal IDs:', j.duplicates)
        if status.get('state') == 'waiting':
            print('Recovery wait:', status.get('next_delay_s'), 'seconds; failed cases will not be retried.')
        if status.get('reason'):
            print('Supervisor note:', status['reason'])
        print('Counts come from saved response journals. Failed attempts count toward progress.')
        print('Ctrl+C stops this viewer only; the evaluation keeps running.', flush=True)
        if args.once or status.get('state') == 'completed':
            return
        time.sleep(args.interval)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass
