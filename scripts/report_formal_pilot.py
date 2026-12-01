"""Summarize saved formal-pilot evidence without running inference or freeze."""
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

config = json.loads((ROOT / 'config/local.json').read_text())
review_path = ROOT / 'runs/pilot' / f"technical_review_{config['pilot_cycle']}.json"
review = json.loads(review_path.read_text())
expected_ids = set(review['cases']['ids'])
assert len(expected_ids) == 20
results = []
for key, item in review['profiles'].items():
    folder = ROOT / 'runs/pilot' / item['fingerprint'] / key.replace(':', '__')
    rows = read_rows(folder / 'responses.jsonl')
    submissions = read_rows(folder / 'submissions.jsonl')
    assert len(rows) == len(expected_ids)
    assert {r['sample_id'] for r in rows} == expected_ids
    assert len({r['sample_id'] for r in rows}) == len(rows)
    assert {r['sample_id'] for r in submissions} == expected_ids
    assert all(r['partition'] == 'validation' and r['phase'] == 'pilot' for r in rows)
    assert all(r['model_id'] != 'api' for r in rows)
    checks = item.get('checks', {})
    results.append({'profile': key, 'requests': len(rows),
                    'valid': sum(r['valid_response'] for r in rows),
                    'correct': sum(r['success'] for r in rows),
                    'outcomes': dict(Counter(r['outcome'] for r in rows)),
                    'technical_checks_passed': len(checks) == 6 and all(checks.values()),
                    'checks': checks})
intended = [f"{m['id']}:{condition}" for m in config['local_models']
            for condition in ['zs_enforced', 'five_enforced', 'zs_prompt_only']]
intended.append('encoder_42:encoder')
missing = sorted(set(intended) - {r['profile'] for r in results})
summary = {'purpose': '20-case validation pilot; not final accuracy estimates',
           'completed_profiles': results, 'pending_profiles': missing,
           'all_local_pilots_reviewed': not missing and all(r['technical_checks_passed'] for r in results),
           'freeze_performed': False, 'test_evaluation_performed': False,
           'api_calls': 0}
destination = ROOT / 'runs/server_setup/formal_pilot_report.json'
destination.write_text(json.dumps(summary, indent=2) + '\n')
lines = ['# Formal validation pilot', '',
         'Twenty distinct validation queries per profile. Repeated conditions are paired requests, not independent examples. No final test inference or commercial API calls.', '',
         '| Profile | Requests | Valid | Correct | Technical checks |',
         '|---|---:|---:|---:|---|']
for r in results:
    lines.append(f"| {r['profile']} | {r['requests']} | {r['valid']} | {r['correct']} | {'pass' if r['technical_checks_passed'] else 'pending/failed'} |")
lines += ['', f'Pending profiles: {len(missing)}.', '',
          'Incorrect classifications and prompt-only contract failures are preserved outcomes. No accuracy-based prompt tuning or model exclusion.', '',
          'Protocol freeze remains pending: finish all technical pilots, verify current settings against archived fingerprints, document shared resource scope, and resolve artifact caching for final evaluation. Banking OOS test evidence remains sparse (24 queries); no final evaluation performed.']
destination.with_suffix('.md').write_text('\n'.join(lines) + '\n')
print(f"Reviewed {len(results)}/28 local pilot profiles; {len(missing)} pending. Saved {destination.with_suffix('.md')}")
