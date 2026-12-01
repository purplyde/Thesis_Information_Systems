"""Local review website for Claude's first-pass OOS annotation proposals.

Separate from annotation_app (self-annotation without model help). Reads the
proposals CSV read-only and autosaves review decisions to a separate CSV.
"""
from __future__ import annotations

import argparse
import csv
import errno
import json
import os
import re
import tempfile
import threading
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[2]
STATIC = Path(__file__).resolve().parent / 'static'
PROPOSALS = ROOT / 'data/annotation/first_pass_claude_proposals.csv'
INTENTS = ROOT / 'config/banking77_intents.txt'
REVIEW = ROOT / 'data/annotation/first_pass_claude_review.csv'
HISTORY = ROOT / 'data/annotation/first_pass_claude_review_history.jsonl'

SCOPE = ('clearly_unsupported', 'overlapping_supported', 'ambiguous')
DOMAIN = ('banking', 'unrelated', 'uncertain')
STATUS = ('unreviewed', 'approved', 'changed')
FIELDS = ('scope_status', 'domain_relation', 'nearest_intent', 'alternative_intent', 'rationale')
REVIEW_COLUMNS = (['sample_id', 'text', 'review_status']
                  + [f'reviewed_{f}' for f in FIELDS]
                  + ['review_note', 'reviewed_at']
                  + [f'claude_{f}' for f in FIELDS])

LOCK = threading.Lock()


class AppError(Exception):
    pass


def load_intents():
    labels, definitions, current = [], {}, None
    for line in INTENTS.read_text(encoding='utf-8').splitlines():
        m = re.match(r'^\d\d\. (\S+)\s*$', line)
        if m:
            current = m.group(1)
            labels.append(current)
        elif current and line.strip():
            definitions[current] = line.strip()
            current = None
    if len(labels) != 77:
        raise SystemExit(f'Expected 77 intents in {INTENTS}, found {len(labels)}')
    return labels, definitions


def load_proposals():
    with PROPOSALS.open(newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    ids = [r['sample_id'] for r in rows]
    if len(set(ids)) != len(ids):
        raise SystemExit('Duplicate sample_id in proposals file')
    return [{
        'sample_id': r['sample_id'],
        'text': r['text'],
        'partition': r['partition'],
        'source_partition': r['source_partition'],
        'claude': {f: r[f'claude_{f}'] for f in FIELDS},
    } for r in rows]


def load_reviews(proposals):
    reviews = {}
    if REVIEW.exists():
        by_id = {p['sample_id']: p for p in proposals}
        with REVIEW.open(newline='', encoding='utf-8') as f:
            for r in csv.DictReader(f):
                p = by_id.get(r['sample_id'])
                if p is None or p['text'] != r['text']:
                    raise SystemExit(f'Review file does not match proposals at {r["sample_id"]}; not overwriting it.')
                reviews[r['sample_id']] = {
                    'status': r['review_status'],
                    'fields': {f: r[f'reviewed_{f}'] for f in FIELDS},
                    'note': r['review_note'],
                    'reviewed_at': r['reviewed_at'],
                }
    return reviews


def now():
    return datetime.now().astimezone().isoformat(timespec='seconds')


def validate(fields, labels):
    allowed = set(labels)
    if fields['scope_status'] not in SCOPE:
        raise AppError('Choose a scope status.')
    if fields['domain_relation'] not in DOMAIN:
        raise AppError('Choose a domain relation.')
    nearest, alt = fields['nearest_intent'], fields['alternative_intent']
    if nearest not in allowed and nearest != 'not_applicable':
        raise AppError('Nearest intent must be a supported label or not_applicable.')
    if nearest == 'not_applicable' and fields['scope_status'] != 'clearly_unsupported':
        raise AppError('not_applicable is only valid for clearly_unsupported.')
    if alt:
        if alt not in allowed:
            raise AppError('Alternative intent must be empty or a supported label.')
        if alt == nearest:
            raise AppError('Alternative intent must differ from the nearest intent.')
        if nearest == 'not_applicable':
            raise AppError('Leave the alternative empty when the nearest intent is not_applicable.')
    if not fields['rationale'].strip():
        raise AppError('Rationale cannot be empty.')


def write_reviews(proposals, reviews):
    fd, tmp = tempfile.mkstemp(dir=REVIEW.parent, prefix='.review_', suffix='.csv')
    try:
        with os.fdopen(fd, 'w', newline='', encoding='utf-8') as f:
            w = csv.writer(f)
            w.writerow(REVIEW_COLUMNS)
            for p in proposals:
                r = reviews.get(p['sample_id'])
                status = r['status'] if r else 'unreviewed'
                fields = r['fields'] if r else {k: '' for k in FIELDS}
                w.writerow([p['sample_id'], p['text'], status]
                           + [fields[k] for k in FIELDS]
                           + [r['note'] if r else '', r['reviewed_at'] if r else '']
                           + [p['claude'][k] for k in FIELDS])
        os.replace(tmp, REVIEW)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


class App:
    def __init__(self):
        self.labels, self.definitions = load_intents()
        self.proposals = load_proposals()
        self.by_id = {p['sample_id']: p for p in self.proposals}
        self.reviews = load_reviews(self.proposals)

    def data(self):
        return {
            'labels': self.labels,
            'definitions': self.definitions,
            'rows': self.proposals,
            'reviews': self.reviews,
            'review_file': os.path.relpath(REVIEW, ROOT),
        }

    def save(self, payload):
        sid = payload.get('sample_id')
        p = self.by_id.get(sid)
        if p is None:
            raise AppError('Unknown sample_id.')
        status = payload.get('status')
        if status not in STATUS:
            raise AppError('Unknown review status.')
        note = str(payload.get('note', ''))
        with LOCK:
            if status == 'unreviewed':
                record = {'status': 'unreviewed', 'fields': {k: '' for k in FIELDS},
                          'note': note, 'reviewed_at': ''}
            else:
                fields = {k: str(payload.get('fields', {}).get(k, '')).strip() for k in FIELDS}
                validate(fields, self.labels)
                if status == 'approved' and fields != p['claude']:
                    status = 'changed'
                record = {'status': status, 'fields': fields, 'note': note, 'reviewed_at': now()}
            self.reviews[sid] = record
            write_reviews(self.proposals, self.reviews)
            with HISTORY.open('a', encoding='utf-8') as h:
                h.write(json.dumps({'sample_id': sid, 'saved_at': now(), **record}, ensure_ascii=False) + '\n')
        return record


class Handler(BaseHTTPRequestHandler):
    app: App

    def log_message(self, *args):
        pass

    def send_json(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False).encode('utf-8')
        self.send_response(code)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlparse(self.path).path
        if path == '/api/data':
            return self.send_json(self.app.data())
        name = 'index.html' if path == '/' else path.lstrip('/')
        target = (STATIC / name).resolve()
        if STATIC not in target.parents or not target.is_file():
            return self.send_error(404)
        ctype = {'.html': 'text/html', '.css': 'text/css', '.js': 'application/javascript'}.get(target.suffix, 'application/octet-stream')
        body = target.read_bytes()
        self.send_response(200)
        self.send_header('Content-Type', f'{ctype}; charset=utf-8')
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if urlparse(self.path).path != '/api/review':
            return self.send_error(404)
        try:
            length = int(self.headers.get('Content-Length', 0))
            payload = json.loads(self.rfile.read(length) or b'{}')
            self.send_json({'ok': True, 'review': self.app.save(payload)})
        except AppError as e:
            self.send_json({'ok': False, 'error': str(e)}, 400)
        except (ValueError, json.JSONDecodeError):
            self.send_json({'ok': False, 'error': 'Malformed request.'}, 400)


def serve(port=8766, open_browser=False, review_file=None):
    global REVIEW, HISTORY
    if review_file:
        REVIEW = Path(review_file).resolve()
        HISTORY = REVIEW.with_name(REVIEW.stem + '_history.jsonl')
    Handler.app = App()
    url = f'http://127.0.0.1:{port}/'
    try:
        server = ThreadingHTTPServer(('127.0.0.1', port), Handler)
    except OSError as e:
        if e.errno != errno.EADDRINUSE:
            raise
        print(f'Port {port} is already in use - the review site is probably already running at {url}')
        print('Not starting a second copy (two servers would overwrite each other\'s saves).')
        if open_browser:
            webbrowser.open(url)
        raise SystemExit(1)
    print(f'Claude proposal review: {url}  (saving to {REVIEW})')
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8766)
    parser.add_argument('--open', action='store_true')
    parser.add_argument('--review-file', help='Override the review CSV path (e.g. for testing).')
    args = parser.parse_args()
    serve(args.port, args.open, args.review_file)
