#!/usr/bin/env python3
"""Loopback-only annotation UI; standard library, existing CSVs, atomic saves."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import tempfile
import threading
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
STATIC = Path(__file__).resolve().parent / 'dist'
BERLIN = ZoneInfo('Europe/Berlin')
ANNOTATOR = 'H.A.'
SCOPE = ('clearly_unsupported', 'overlapping_supported', 'ambiguous')
DOMAIN = ('banking', 'unrelated', 'uncertain')
EDIT_FIELDS = ('scope_status', 'domain_relation', 'nearest_intent', 'rationale')
STAMP_FIELDS = ('annotator', 'annotated_at')
SHEETS = {
    'first_pass': ('first_pass.csv', 'First pass'),
    'consistency': ('consistency_blind.csv', 'Blind consistency review'),
    'adjudication': ('adjudication.csv', 'Adjudication'),
}


class AppError(Exception):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


def stamp(instant=None):
    instant = instant or datetime.now(BERLIN)
    if instant.tzinfo is None:
        raise ValueError('Timestamp must be timezone-aware.')
    localized = instant.astimezone(BERLIN)
    return localized.isoformat(timespec='seconds'), localized.tzname()


def row_version(row):
    data = json.dumps(row, sort_keys=True, ensure_ascii=False).encode('utf-8')
    return hashlib.sha256(data).hexdigest()


def atomic_write(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, filename = tempfile.mkstemp(prefix='.' + path.name + '.', dir=path.parent)
    try:
        with os.fdopen(handle, 'w', encoding='utf-8', newline='') as stream:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(filename, path)
    finally:
        if os.path.exists(filename):
            os.unlink(filename)


class AnnotationStore:
    def __init__(self, root=ROOT):
        self.root = Path(root)
        self.folder = self.root / 'data/annotation'
        self.state_dir = self.folder / '.local_ui'
        self.definitions = json.loads((self.root / 'config/intent_definitions.json').read_text())
        self.labels = set(self.definitions)
        self.lock = threading.RLock()
        self.backed_up = set()

    def path(self, dataset):
        if not isinstance(dataset, str) or dataset not in SHEETS:
            raise AppError('Unknown annotation sheet.', 404)
        path = self.folder / SHEETS[dataset][0]
        if not path.exists():
            raise AppError('This sheet is not generated yet. Run the notebook’s prepare stage.', 404)
        return path

    def read(self, dataset):
        path = self.path(dataset)
        with path.open(encoding='utf-8-sig', newline='') as f:
            reader = csv.DictReader(f)
            columns = reader.fieldnames or []
            required = {'sample_id', 'text', *EDIT_FIELDS, *STAMP_FIELDS}
            if not required.issubset(columns):
                raise AppError('Annotation CSV is missing required columns.', 500)
            rows = list(reader)
        if any(None in row or any(value is None for value in row.values()) for row in rows):
            raise AppError('Annotation CSV contains malformed rows; inspect it before editing.', 500)
        if len({row['sample_id'] for row in rows}) != len(rows):
            raise AppError('Annotation CSV contains duplicate sample IDs.', 500)
        return columns, rows

    def complete(self, row):
        nearest = row.get('nearest_intent', '')
        nearest_ok = nearest in self.labels or (
            nearest == 'not_applicable' and row.get('scope_status') == 'clearly_unsupported')
        return (row.get('scope_status') in SCOPE and row.get('domain_relation') in DOMAIN
                and nearest_ok and all(row.get(k, '').strip() for k in ('rationale', *STAMP_FIELDS)))

    def public_row(self, row):
        # Do not expose first-pass judgments in the blind review or adjudication history columns.
        allowed = ('sample_id', 'partition', 'source_partition', 'text', *EDIT_FIELDS, *STAMP_FIELDS)
        return {**{key: row.get(key, '') for key in allowed},
                '_version': row_version(row), '_complete': bool(self.complete(row))}

    def positions(self):
        path = self.state_dir / 'positions.json'
        if path.exists():
            return json.loads(path.read_text())
        return {}

    def bootstrap(self):
        with self.lock:
            sheets = []
            for dataset, (_, title) in SHEETS.items():
                if (self.folder / SHEETS[dataset][0]).exists():
                    _, rows = self.read(dataset)
                    sheets.append({'id': dataset, 'title': title, 'total': len(rows),
                                   'complete': sum(self.complete(row) for row in rows)})
            _, zone = stamp()
            return {'sheets': sheets, 'positions': self.positions(), 'annotator': ANNOTATOR,
                    'timezone': 'Europe/Berlin', 'timezone_label': zone,
                    'scopes': list(SCOPE), 'domains': list(DOMAIN),
                    'intents': [{'value': key, 'definition': value}
                                for key, value in sorted(self.definitions.items())]}

    def rows(self, dataset):
        with self.lock:
            _, rows = self.read(dataset)
            return {'rows': [self.public_row(row) for row in rows]}

    def save(self, payload):
        dataset, sample_id = payload.get('dataset'), payload.get('sample_id')
        fields = payload.get('fields')
        if not isinstance(fields, dict) or set(fields) != set(EDIT_FIELDS):
            raise AppError('Supply exactly the four editable annotation fields.')
        if any(not isinstance(value, str) or len(value) > 10000 for value in fields.values()):
            raise AppError('Annotation fields must be text, at most 10,000 characters each.')
        if fields['scope_status'] not in ('', *SCOPE) or fields['domain_relation'] not in ('', *DOMAIN):
            raise AppError('Choose one of the listed scope/domain values.')
        nearest = fields['nearest_intent']
        if nearest not in ('', 'not_applicable') and nearest not in self.labels:
            raise AppError('Choose a supported intent label or not_applicable.')
        if nearest == 'not_applicable' and not (
                fields['scope_status'] == 'clearly_unsupported'):
            raise AppError('not_applicable is only valid for clearly unsupported queries with no meaningful nearest intent.')
        with self.lock:
            columns, rows = self.read(dataset)
            index = next((i for i, row in enumerate(rows) if row['sample_id'] == sample_id), None)
            if index is None:
                raise AppError('Sample ID was not found in this sheet.', 404)
            old = rows[index]
            if payload.get('version') != row_version(old):
                raise AppError('This annotation changed in another window or program. Your draft is retained; reload the saved entry before editing again.', 409)
            timestamp, zone = stamp()
            updated = {**old, **fields, 'annotator': ANNOTATOR, 'annotated_at': timestamp}
            path = self.path(dataset)
            if dataset not in self.backed_up:
                file_hash = hashlib.sha256(path.read_bytes()).hexdigest()
                backup = self.state_dir / 'backups' / f'{dataset}_{file_hash}.csv'
                backup.parent.mkdir(parents=True, exist_ok=True)
                if not backup.exists():
                    shutil.copy2(path, backup)
                self.backed_up.add(dataset)
            # Preserve every source/history column and all untouched rows exactly as values.
            rows[index] = updated
            def write_csv(f):
                writer = csv.DictWriter(f, fieldnames=columns, lineterminator='\n')
                writer.writeheader()
                writer.writerows(rows)
            atomic_write(path, write_csv)
            self.state_dir.mkdir(parents=True, exist_ok=True)
            event = {'dataset': dataset, 'sample_id': sample_id, 'saved_at': timestamp,
                     'before': {k: old[k] for k in (*EDIT_FIELDS, *STAMP_FIELDS)},
                     'after': {k: updated[k] for k in (*EDIT_FIELDS, *STAMP_FIELDS)}}
            # CSV is the authoritative saved annotation; history is an additional recovery aid.
            history_warning = None
            try:
                with (self.state_dir / 'history.jsonl').open('a', encoding='utf-8') as f:
                    f.write(json.dumps(event, ensure_ascii=False) + '\n')
                    f.flush()
                    os.fsync(f.fileno())
            except OSError:
                history_warning = 'CSV saved, but the optional edit-history log could not be updated.'
            return {'row': self.public_row(updated), 'complete_count': sum(self.complete(r) for r in rows),
                    'timezone_label': zone, 'warning': history_warning}

    def position(self, payload):
        dataset, sample_id = payload.get('dataset'), payload.get('sample_id')
        with self.lock:
            _, rows = self.read(dataset)
            if not any(row['sample_id'] == sample_id for row in rows):
                raise AppError('Sample ID was not found.', 404)
            positions = self.positions()
            positions[dataset] = sample_id
            atomic_write(self.state_dir / 'positions.json', lambda f: json.dump(positions, f))
            return {'saved': True}


class Handler(BaseHTTPRequestHandler):
    def json_response(self, payload, status=200):
        body = json.dumps(payload, ensure_ascii=False).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Length', str(len(body)))
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        try:
            parsed = urlparse(self.path)
            if parsed.path == '/api/bootstrap':
                return self.json_response(self.server.store.bootstrap())
            if parsed.path == '/api/rows':
                return self.json_response(self.server.store.rows(parse_qs(parsed.query).get('dataset', [''])[0]))
            static = {'/': ('index.html', 'text/html'), '/app.js': ('app.js', 'text/javascript'),
                      '/styles.css': ('styles.css', 'text/css')}
            if parsed.path not in static:
                return self.json_response({'error': 'Not found.'}, 404)
            filename, content_type = static[parsed.path]
            body = (STATIC / filename).read_bytes()
            self.send_response(200)
            self.send_header('Content-Type', content_type + '; charset=utf-8')
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Content-Length', str(len(body)))
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('Content-Security-Policy', "default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; object-src 'none'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(body)
        except AppError as error:
            self.json_response({'error': str(error)}, error.status)
        except (OSError, csv.Error, ValueError) as error:
            self.json_response({'error': str(error)}, 500)

    def do_POST(self):
        try:
            host = self.headers.get('Host', '')
            if host not in (f'127.0.0.1:{self.server.server_port}', f'localhost:{self.server.server_port}'):
                raise AppError('Use the local website address.', 403)
            origin = self.headers.get('Origin')
            if origin and origin not in (f'http://127.0.0.1:{self.server.server_port}', f'http://localhost:{self.server.server_port}'):
                raise AppError('Cross-origin changes are not allowed.', 403)
            if self.headers.get('X-Annotation-Client') != 'local-ui' or self.headers.get('Content-Type', '').split(';')[0] != 'application/json':
                raise AppError('Use the annotation website to save changes.', 403)
            length = int(self.headers.get('Content-Length', '0'))
            if not 0 < length <= 65536:
                raise AppError('Invalid request size.', 413)
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise AppError('Invalid JSON request.')
            if self.path == '/api/save':
                return self.json_response(self.server.store.save(payload))
            if self.path == '/api/position':
                return self.json_response(self.server.store.position(payload))
            raise AppError('Not found.', 404)
        except AppError as error:
            self.json_response({'error': str(error)}, error.status)
        except (OSError, csv.Error, ValueError) as error:
            self.json_response({'error': str(error)}, 500)

    def log_message(self, format, *args):
        # Request URLs/statuses only, never query text or annotation bodies.
        print(format % args, flush=True)


def serve(port=8765, root=ROOT, open_browser=False):
    server = ThreadingHTTPServer(('127.0.0.1', port), Handler)
    server.store = AnnotationStore(root)
    address = f'http://127.0.0.1:{server.server_port}'
    print(f'Annotation website: {address}', flush=True)
    print('Saves to data/annotation/*.csv. Press Ctrl+C to stop.', flush=True)
    if open_browser:
        threading.Timer(.3, lambda: webbrowser.open(address)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--open', action='store_true', help='Open the local website in your browser.')
    args = parser.parse_args()
    serve(args.port, open_browser=args.open)
