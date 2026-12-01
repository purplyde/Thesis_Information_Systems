"""Export local + Terra results offline using the frozen notebook's analysis.

Original inference and analysis code is never edited/executed as a notebook.
The original local-only exports are archived before a verified combined export
replaces results/chapter4. Temporary links provide a disposable input view.
"""
import ast
import copy
import hashlib
import importlib.metadata
import json
import os
import platform
import random
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import beta, binomtest

try:
    from scripts import run_terra_api as runner
except ModuleNotFoundError:
    import run_terra_api as runner

ROOT = runner.ROOT
OUT = ROOT / 'results/chapter4'
ARCHIVE = ROOT / 'results/archive/chapter4_local_only_banking77_main_v1'
WORK = ROOT / 'tmp/chapter4_terra_export'
TERRA = ROOT / 'runs/api_extension/banking77_main_v1_terra_low_v1'
SOL = ROOT / 'runs/api_extension/banking77_main_v1_sol_v1'
DEFINITIONS = {
    'now', 'sha_file', 'canonical', 'digest', 'save_json', 'load_json', 'table',
    'execution_enabled', 'metric_arrays', 'metrics_from_arrays', 'exact_interval',
    'collect_complete', 'stratified_indices', 'ci', 'holm', 'paired_states',
    'analyse_quality', 'analyse_operations', 'analyse_scenarios', 'error_review', 'sensitivity',
}
ROW_FIELDS = {
    'sample_id', 'scope', 'domain', 'reference', 'text', 'parsed_intent', 'raw',
    'outcome', 'valid_response', 'parse_ok', 'schema_ok', 'success', 'rejected',
    'elapsed_s', 'failure_category', 'latency_censored', 'usage', 'prices',
    'phase', 'run_id', 'profile', 'model_id', 'condition', 'attempt_index', 'request_id',
}


def archive_originals():
    if ARCHIVE.exists():
        saved = runner.read(ARCHIVE / 'archive_manifest.json')
        for name, sha in saved['files'].items():
            runner.require(runner.sha(ARCHIVE / name) == sha, 'Original export archive changed: ' + name)
        return saved
    runner.require(OUT.is_dir(), 'Original Chapter 4 exports are missing.')
    # Do not accidentally label a previously combined export as local-only.
    original = pd.read_csv(OUT / '4_1_in_scope_quality.csv')
    runner.require(len(original) == 30 and not original.profile.str.startswith('api:').any(),
                   'Expected 30 local-only profiles before initial archive.')
    ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(OUT, ARCHIVE)
    saved = {'archived_at': datetime.now(timezone.utc).isoformat(),
             'purpose': 'Byte-identical original local-only Chapter 4 exports before adding Terra.',
             'source_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
             'files': {str(p.relative_to(ARCHIVE)): runner.sha(p)
                       for p in sorted(ARCHIVE.rglob('*')) if p.is_file()}}
    (ARCHIVE / 'archive_manifest.json').write_text(json.dumps(saved, indent=2) + '\n')
    return saved


def project_response(row, retired_sol=False):
    """Drop heavyweight payloads/prompts only; retain every analysis input."""
    slim = {k: v for k, v in row.items() if k in ROW_FIELDS}
    if retired_sol:
        slim['profile'] = 'retired_sol:' + row['condition']
    return slim


def make_namespace(notebook, protocol, virtual_runs, output):
    ns = {'Path': Path, 'json': json, 'hashlib': hashlib, 'datetime': datetime,
          'timezone': timezone, 'random': random, 'np': np, 'pd': pd,
          'plt': plt, 'beta': beta, 'binomtest': binomtest}
    found = set()
    for cell in notebook['cells']:
        if cell['cell_type'] != 'code':
            continue
        for node in ast.parse(''.join(cell['source'])).body:
            if isinstance(node, ast.FunctionDef) and node.name in DEFINITIONS:
                exec(compile(ast.Module(body=[node], type_ignores=[]), '<frozen-analysis>', 'exec'), ns)
                found.add(node.name)
    runner.require(found == DEFINITIONS, 'Missing frozen analysis definitions.')
    labels = protocol['prompts']['schema']['properties']['intent']['enum'][:-1]
    ns.update(ROOT=ROOT, DATA=ROOT / 'data', RUNS=virtual_runs, OUT=output,
              CFG=protocol['config'], LABELS=labels, K=len(labels),
              FALLBACK='None_of_the_above', INVALID='<INVALID>', RUN_GPT_6_1_SOL=True,
              LOCAL_ROSTER={p['id']: p['upstream'] for p in protocol['config']['local_models']},
              FINAL_CASES=pd.DataFrame(protocol['cases']))
    return ns


def link_file(source, target):
    runner.require(source.is_file(), 'Required input missing: ' + str(source))
    target.parent.mkdir(parents=True, exist_ok=True)
    target.symlink_to(os.path.relpath(source, target.parent))


def verify_tables(output, archive, completion, review_source=None):
    quality = pd.read_csv(output / '4_1_in_scope_quality.csv')
    coverage = pd.read_csv(output / 'execution_coverage.csv')
    contrasts = pd.read_csv(output / '4_1_primary_contrasts.csv')
    runner.require(len(quality) == 33 and len(coverage) == 33 and coverage.complete.all(),
                   'Expected 33 complete profiles.')
    runner.require(len(contrasts) == 29 and len(pd.read_csv(output / '4_1_omitted_contrasts.csv')) == 0,
                   'Expected all 29 planned comparisons.')
    # These local values must reproduce the archived exports. Holm adjustments
    # are intentionally recomputed for the now-complete 29-comparison family.
    unchanged_tables = ['4_1_in_scope_quality', '4_1_per_class', '4_1_encoder_seed_summary',
                        '4_2_validity', '4_2_failure_categories', '4_3_oos_rejection',
                        '4_4_latency', '4_4_model_loading', '4_4_training_resources',
                        '4_4_encoder_selection', '4_4_documented_development_effort']
    for name in unchanged_tables:
        old, new = pd.read_csv(archive / (name + '.csv')), pd.read_csv(output / (name + '.csv'))
        if 'profile' in new:
            new = new[~new.profile.str.startswith('api:')].reset_index(drop=True)
        pd.testing.assert_frame_equal(old, new, check_dtype=False, check_exact=False,
                                      rtol=1e-11, atol=1e-12, obj=name)
    for path in archive.glob('confusion_*.csv'):
        pd.testing.assert_frame_equal(pd.read_csv(path), pd.read_csv(output / path.name))
    for key, evidence in completion['profiles'].items():
        row = quality.set_index('profile').loc[key]
        for metric in ('in_accuracy', 'macro_f1', 'false_rejection'):
            runner.require(np.isclose(row[metric], evidence[metric], rtol=0, atol=1e-12),
                           'Terra export differs from full-run audit: ' + metric)
        cm = pd.read_csv(output / ('confusion_' + key.replace(':', '__') + '.csv'), index_col=0)
        runner.require(int(cm.to_numpy().sum()) == 3080, 'Confusion denominator differs.')
    for name, keys in [('4_5_error_review', ['profile', 'sample_id']),
                       ('4_5_discordant_review', ['pair', 'sample_id'])]:
        old = pd.read_csv((review_source or archive) / (name + '.csv'), keep_default_na=False)
        new = pd.read_csv(output / (name + '.csv'), keep_default_na=False).set_index(keys)
        for row in old.to_dict('records'):
            observed = new.loc[tuple(row[k] for k in keys)]
            runner.require(all(observed[c] == row[c] for c in ('tags', 'review_rationale', 'reviewed_by')),
                           'Existing qualitative review fields changed.')
    ledger = pd.read_csv(output / '4_4_api_request_ledger.csv')
    test = ledger[ledger.phase == 'test']
    runner.require(len(test) == 12201 and int((~test.usage_known).sum()) == 4,
                   'API ledger coverage differs from completed run.')
    runner.require(np.isclose(test.calculated_known_cost.sum(),
                             completion['totals']['known_cost_usd_before_tax'], atol=1e-10), 'Test costs differ.')
    runner.require(len(ledger[ledger.model == 'gpt-6.1-sol']) == 60 and
                   len(ledger[(ledger.model == 'gpt-6.1-terra') & (ledger.phase == 'pilot')]) == 60,
                   'Pilot expenditures were omitted or pooled.')
    runner.require(test.loc[~test.usage_known, 'calculated_known_cost'].isna().all(),
                   'Unknown cost was converted to zero.')
    for name in ('4_4_api_cost_summary', '4_4_api_study_expenditure'):
        runner.require((output / (name + '.csv')).is_file(), 'Missing API cost export.')
    return {'complete_profiles': 33, 'recorded_predictions': int(coverage.recorded_n.sum()),
            'primary_comparisons': 29, 'local_numeric_tables_reproduced': unchanged_tables,
            'local_confusion_matrices_unchanged': 30, 'terra_profiles_match_full_audit': True,
            'http_failures_retained': 4, 'qualitative_review_fields_preserved': True,
            'api_cost_ledger_rows': len(ledger), 'retired_sol_pilot_separate': True,
            'all_costs_complete': False, 'unknown_usage_attempts': 4}


def main():
    parent, notebook, pilot, provenance = runner.load_study()
    terra_manifest = runner.read(TERRA / 'manifest.json')
    completion = runner.read(TERRA / 'evaluation_completion.json')
    runner.require(completion['complete'], 'Terra evaluation is incomplete.')
    runner.require(runner.sha(TERRA / 'manifest.json') == runner.read(TERRA / 'manifest_hash.json')['sha256'],
                   'Terra manifest checksum mismatch.')
    archive = archive_originals()
    print('Original exports archived and verified:', ARCHIVE, flush=True)
    if WORK.exists():
        shutil.rmtree(WORK)
    WORK.mkdir(parents=True)
    output, virtual_runs = WORK / 'output', WORK / 'runs'
    shutil.copytree(OUT, output)
    for name in ('analysis_manifest.json', 'export_verification.json'):
        (output / name).unlink(missing_ok=True)
    protocol = copy.deepcopy(parent)
    protocol['study_id'] = terra_manifest['extension_id']
    protocol['config']['study_id'] = protocol['study_id']
    protocol['config']['api'] = copy.deepcopy(terra_manifest['api_profiles'][0]['settings'])
    protocol['config']['prices'].update(runner.read(ROOT / 'config/terra_api_prices.json'))
    protocol['config']['prices'].update(
        invoice_scope='Saved Terra test and pilot plus retired Sol technical pilot; no invoice supplied.',
        reconciliation_note='Four Terra test attempts have unknown usage/cost. Retired Sol pilot is a separate profile group; taxes excluded.')
    api_entries = {e['key']: e for e in terra_manifest['api_profiles']}
    protocol['profiles'] = [copy.deepcopy(api_entries.get(e['key'], e)) for e in parent['profiles']]
    runner.require([e for e in protocol['profiles'] if e['model_id'] != 'api'] ==
                   [e for e in parent['profiles'] if e['model_id'] != 'api'], 'Local configuration changed.')
    sources = {}

    def record_source(path, sha=None):
        real = path.resolve()
        if not real.is_relative_to(WORK):
            sources[str(real.relative_to(ROOT))] = {'sha256': sha or runner.sha(real), 'bytes': real.stat().st_size}

    for entry in protocol['profiles']:
        if entry['model_id'] == 'api':
            source = TERRA / 'test' / terra_manifest['extension_id'] / entry['key'].replace(':', '__') / 'responses.jsonl'
            runner.require(runner.sha(source) == completion['profiles'][entry['key']]['responses_sha256'], 'Terra records changed.')
        else:
            source = ROOT / 'runs/test' / parent['study_id'] / entry['key'].replace(':', '__') / 'responses.jsonl'
        link_file(source, virtual_runs / 'test' / protocol['study_id'] / entry['key'].replace(':', '__') / 'responses.jsonl')
    for base in (TERRA, SOL):
        m = runner.read(base / 'manifest.json')
        for e in m['api_profiles']:
            link_file(base / 'pilot' / m['extension_id'] / e['key'].replace(':', '__') / 'responses.jsonl',
                      virtual_runs / 'pilot' / m['extension_id'] / e['key'].replace(':', '__') / 'responses.jsonl')
    for name in ('resources.jsonl', 'search.csv'):
        link_file(ROOT / 'runs/training' / name, virtual_runs / 'training' / name)
    link_file(ROOT / 'runs/test/initialization.jsonl', virtual_runs / 'test/initialization.jsonl')
    resources = virtual_runs / 'test' / protocol['study_id'] / 'resources.jsonl'
    parts = [ROOT / 'runs/test' / parent['study_id'] / 'resources.jsonl',
             TERRA / 'test' / terra_manifest['extension_id'] / 'resources.jsonl']
    resources.write_bytes(b''.join(p.read_bytes() for p in parts))
    for part in parts:
        record_source(part)
    ns = make_namespace(notebook, protocol, virtual_runs, output)

    def read_jsonl(path):
        path = Path(path)
        if not path.exists():
            return []
        rows, digest = [], hashlib.sha256()
        retired = path.is_relative_to(virtual_runs / 'pilot' / 'banking77_main_v1_sol_v1')
        with path.open('rb') as stream:
            for number, line in enumerate(stream, 1):
                digest.update(line)
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except ValueError as error:
                    raise RuntimeError(f'Damaged input {path}:{number}') from error
                rows.append(project_response(row, retired) if path.name == 'responses.jsonl' else row)
        record_source(path, digest.hexdigest())
        return rows

    original_table = ns['table']

    def table(frame, name):
        frame = frame.copy()
        if name == '4_1_omitted_contrasts' and frame.empty and not len(frame.columns):
            frame = pd.DataFrame(columns=['a', 'b', 'reason'])
        if name in ('4_4_api_request_ledger', '4_4_api_cost_summary') and len(frame):
            frame['model'] = np.where(frame.profile.str.startswith('retired_sol:'), 'gpt-6.1-sol', runner.MODEL)
            frame['reasoning_effort'] = 'low'
            frame['configuration_role'] = np.where(frame.profile.str.startswith('retired_sol:'), 'retired technical pilot', 'active Terra reference')
        return original_table(frame, name)

    ns.update(read_jsonl=read_jsonl, table=table)
    records, coverage = ns['collect_complete'](protocol)
    runner.require(len(records) == 33 and coverage.complete.all(), 'Incomplete combined coverage.')
    print('Loaded 33 complete configurations using projected analysis fields.', flush=True)
    cache, indices, estimates = ns['analyse_quality'](protocol, records)
    print('Quality, bootstrap intervals, paired tests, confusion matrices and figures exported.', flush=True)
    costs = ns['analyse_operations'](protocol, records)
    ns['analyse_scenarios'](protocol, records, cache, indices, costs)
    ns['error_review'](records)
    runner.require((ROOT / 'data/sensitivity_exclusions.csv').is_file(), 'Sensitivity input missing; no source data will be created.')
    ns['sensitivity'](records)
    mapping = []
    for e in protocol['profiles']:
        setting = e['settings']
        mapping.append({'profile': e['key'], 'model': setting.get('model', setting.get('upstream')),
                        'condition': e['condition'], 'deployment': e['deployment'],
                        'reasoning': setting.get('reasoning_effort', setting.get('reasoning_mode', 'encoder')),
                        'source_study_id': terra_manifest['extension_id'] if e['model_id'] == 'api' else parent['study_id']})
    table(pd.DataFrame(mapping), 'profile_model_mapping')
    # Review annotations may legitimately be added after the original blank
    # export. Verify against the current input sheets, which the frozen merge
    # preserves, rather than require them to match the initially blank archive.
    validation = verify_tables(output, ARCHIVE, completion, review_source=OUT)
    print('Original local tables and matrices reproduce; Terra agrees with full-run audit.', flush=True)
    guide = (ARCHIVE / 'chapter4_export_guide.md').read_text()
    guide = guide.replace('Study `banking77_main_v1`, frozen ',
                          'Parent study `banking77_main_v1` was frozen ')
    guide = guide.replace('30 of 33 intended profiles complete.', '33 of 33 intended profiles complete.')
    guide = ('# Combined local and Terra Chapter 4 exports\n\n'
             '**`api:*` means GPT-6.1 Terra with low reasoning, not Sol.** '
             'See `profile_model_mapping.csv` for every configuration.\n\n'
             'This export combines the unchanged frozen local run with the separately documented Terra extension. '
             'All 134,211 first attempts are represented. The original local-only exports and checksums are in '
             '`results/archive/chapter4_local_only_banking77_main_v1/`.\n\n' + guide +
             '\n## Combined-analysis provenance and interpretation\n'
             'All original analysis functions are reused from the frozen notebook. A temporary symlink view locates '
             'the completed source journals; only unused heavyweight request/payload fields are omitted in memory. '
             'No inference, training, annotation edits, threshold changes or case exclusions occur. '
             'Original local point estimates and intervals reproduce the archived exports.\n\n'
             'All 29 planned primary comparisons are now available with Terra in the amended commercial slot. '
             'Holm adjustment is recomputed across all 29 available tests, rather than the 10 available in the local-only '
             'export; adjusted p-values can therefore change without any local prediction changing. '
             'Sol has no final benchmark predictions and is never included as an evaluated quality profile.\n\n'
             'The cost ledger includes 12,201 Terra test attempts, 60 Terra pilot attempts and 60 retired Sol pilot '
             'attempts. Retired Sol pilot costs use separate `retired_sol:*` profile identifiers and model labels, '
             'so the two models are never pooled. The overall known saved-usage expenditure includes both pilots; '
             'four Terra test costs remain unknown. Empty API volume estimates mean complete mixed-scope costs '
             'are unavailable, not zero expenditure. CSV files preserve numeric precision; LaTeX rounds display values.\n\n'
             'API provider resources are unobserved. Resource rows from completed resume segments do not reconstruct '
             'all API wall-clock time or stopped segments; use launch/recovery logs for those gaps. Local telemetry '
             'retains its original shared-device scope. API timing was measured on the Mac after the local run.\n\n'
             'New Terra error-review samples are generated with blank human-review fields. Existing human fields are '
             'preserved. Banking OOS remains sparse at 24 cases; institutional criteria remain unassessed.\n\n'
             'Reproduce offline: `ma_env/bin/python scripts/export_chapter4_with_terra.py`. '
             'See `analysis_manifest.json` and `export_verification.json` for sources, code hashes and checks.\n')
    (output / 'chapter4_export_guide.md').write_text(guide)
    metadata = {'generated_at': datetime.now(timezone.utc).isoformat(),
                'purpose': 'Combined analysis view of frozen local run plus amended Terra low extension.',
                'parent_protocol_sha256': provenance['parent_protocol_sha256'],
                'terra_manifest_sha256': runner.sha(TERRA / 'manifest.json'),
                'retired_sol_manifest_sha256': runner.sha(SOL / 'manifest.json'),
                'frozen_notebook_sha256': provenance['archived_notebook_sha256'],
                'exporter_sha256': runner.sha(Path(__file__)),
                'original_archive_manifest_sha256': runner.sha(ARCHIVE / 'archive_manifest.json'),
                'bootstrap_resamples': 2000, 'bootstrap_seed': 42, 'planned_primary_pairs': parent['primary_pairs'],
                'holm_family_size': 29, 'inference_requests_sent': 0,
                'source_journals_and_telemetry': sources,
                'environment': {'python': sys.version, 'platform': platform.platform(),
                                **{p: importlib.metadata.version(p) for p in ('numpy', 'pandas', 'scipy', 'matplotlib')}},
                'adaptations': ['Commercial slot maps to completed Terra low extension.',
                    'Temporary input links and compact in-memory row projection; raw source files untouched.',
                    'Retired Sol pilot has a separate cost-only profile label.',
                    'Empty omitted-comparison table retains its a,b,reason columns.'],
                'output_checksums': {p.name: runner.sha(p) for p in sorted(output.iterdir())
                                     if p.is_file() and p.name not in ('analysis_manifest.json', 'export_verification.json', '.DS_Store')}}
    (output / 'analysis_manifest.json').write_text(json.dumps(metadata, indent=2) + '\n')
    (output / 'export_verification.json').write_text(json.dumps(validation, indent=2) + '\n')
    for name, sha in archive['files'].items():
        runner.require(runner.sha(ARCHIVE / name) == sha, 'Original archive changed.')
    # Publish only after every numerical/provenance check has passed.
    previous = WORK / 'previous_output'
    OUT.rename(previous)
    try:
        output.rename(OUT)
    except BaseException:
        previous.rename(OUT)
        raise
    print('Verified combined exports published:', OUT, flush=True)
    print(json.dumps(validation, indent=2), flush=True)


if __name__ == '__main__':
    main()
