"""Offline descriptive diagnosis of the saved Terra-high test results.

No inference, prompt edits, label edits or human-review completion. Examples are
deterministically selected illustrations, not estimates of qualitative themes.
"""
import json
from collections import Counter
from pathlib import Path

import pandas as pd

try:
    from scripts import run_terra_high_api as runner
except ModuleNotFoundError:
    import run_terra_high_api as runner

ROOT = runner.ROOT
FOLDER = ROOT / 'runs/api_extension/banking77_main_v1_terra_high_v1'
OUT = ROOT / 'results/chapter4/terra_high_diagnosis'


def diagnose():
    protocol, notebook, _, provenance = runner.load_study()
    manifest = runner.read(FOLDER / 'manifest.json')
    completion = runner.read(FOLDER / 'evaluation_completion.json')
    runner.require(runner.sha(FOLDER / 'manifest.json') == runner.read(FOLDER / 'manifest_hash.json')['sha256'],
                   'Manifest changed.')
    provenance = runner.frozen_source.as_saved(provenance, manifest['provenance'])
    runner.require(manifest['provenance'] == provenance, 'Frozen inputs changed.')
    runner.require(completion['complete'] and completion['no_missing_or_duplicate_cases'], 'High run incomplete.')
    ns = runner.namespace(protocol, notebook, FOLDER, manifest['prices'], manifest['client'])
    runtime = ns['APIRuntime'](manifest['api_profiles'][0]['settings'], 'test')
    sources, summary, classes, confusions, examples, paired, discordances, usage_groups = {}, [], [], [], [], [], [], []
    records = {}
    checks = Counter()
    for entry in manifest['api_profiles']:
        condition = entry['condition']
        path = FOLDER / 'test' / manifest['extension_id'] / entry['key'].replace(':', '__') / 'responses.jsonl'
        digest = runner.sha(path)
        runner.require(digest == completion['profiles'][entry['key']]['responses_sha256'], 'Terra-high journal changed.')
        sources[str(path.relative_to(ROOT))] = digest
        rows = []
        with path.open() as stream:
            for line, case in zip(stream, manifest['test_cases'], strict=True):
                row = json.loads(line)
                runner.require(all(row[k] == case[k] for k in
                                   ('sample_id', 'text', 'reference', 'scope', 'domain', 'partition')), 'Case changed.')
                expected = runtime.prepare(ns['messages_for'](case['text'], condition), condition)
                runner.require(row['request'] == expected, 'Prompt/settings delivery differs.')
                runner.require(row['settings'] == entry['settings'] and
                               row['attempt_index'] == row['retry_index'] == 0, 'Settings/attempt changed.')
                flags = ns['validate_payload'](row.get('raw', ''), **{
                    k: row['diagnostic_flags'][k] for k in ('transport_failure', 'timeout', 'refusal', 'truncated')})
                runner.require(all(row[k] == v for k, v in flags.items()), 'Validity mismatch.')
                score = ns['score_record']({**row, **flags})
                runner.require(all(row[k] == score[k] for k in ('success', 'rejected', 'outcome')), 'Score mismatch.')
                category = ('correct' if row['success'] else 'false_rejection' if row['scope'] == 'in' and row['rejected']
                            else 'wrong_supported_intent' if row['scope'] == 'in' and row['valid_response']
                            else 'wrong_oos_assignment' if row['valid_response'] else 'technical_failure')
                usage = row.get('usage') or {}
                reasoning = (usage.get('output_tokens_details') or {}).get('reasoning_tokens')
                slim = {k: row.get(k) for k in ('sample_id', 'text', 'reference', 'scope', 'domain',
                        'parsed_intent', 'valid_response', 'success', 'rejected', 'outcome', 'failure_category',
                        'elapsed_s', 'latency_censored')}
                slim.update(condition=condition, error_category=category, reasoning_tokens=reasoning,
                            output_tokens=usage.get('output_tokens'), returned_model=row.get('returned_model'))
                rows.append(slim)
                checks['requests_and_scores_verified'] += 1
                for flag in ('timeout', 'refusal', 'truncated'):
                    checks[flag] += bool(row.get(flag))
        frame = pd.DataFrame(rows)
        runner.require(frame.sample_id.is_unique, 'Duplicate high case IDs.')
        records[condition] = frame
        ins = frame[frame.scope == 'in']
        counts = Counter(ins.error_category)
        summary.append({'condition': condition, 'n_in': len(ins), 'correct': counts['correct'],
                        'false_rejections': counts['false_rejection'],
                        'wrong_supported_intents': counts['wrong_supported_intent'],
                        'technical_failures_in': counts['technical_failure'],
                        'in_accuracy': ins.success.mean(), 'false_rejection_rate': ins.rejected.mean(),
                        'completed_usage_n': int(frame.reasoning_tokens.notna().sum()),
                        'zero_reported_reasoning_n': int(frame.reasoning_tokens.eq(0).sum()),
                        'positive_reported_reasoning_n': int(frame.reasoning_tokens.gt(0).sum()),
                        'returned_models': ';'.join(sorted(frame.returned_model.dropna().unique()))})
        for label, sub in ins.groupby('reference', sort=True):
            classes.append({'condition': condition, 'reference': label, 'n': len(sub),
                            **Counter(sub.error_category), 'accuracy': sub.success.mean()})
        wrong = ins[(~ins.success) & ins.valid_response]
        for (reference, prediction), sub in wrong.groupby(['reference', 'parsed_intent'], sort=True):
            confusions.append({'condition': condition, 'reference': reference, 'prediction': prediction, 'n': len(sub)})
        for (scope, category), sub in frame.groupby(['scope', 'error_category'], sort=True):
            v = sub.reasoning_tokens.dropna()
            usage_groups.append({'condition': condition, 'scope': scope, 'error_category': category, 'n': len(sub),
                                 'usage_known_n': len(v), 'zero_reported_reasoning_n': int(v.eq(0).sum()),
                                 'reasoning_tokens_median': v.median(), 'reasoning_tokens_mean': v.mean()})
        # Illustrate the five classes with most false rejections, two IDs per class.
        rejected = ins[ins.error_category == 'false_rejection']
        ranking = rejected.groupby('reference').size().rename('n').reset_index().sort_values(
            ['n', 'reference'], ascending=[False, True]).head(5)
        for label in ranking.reference:
            for row in rejected[rejected.reference == label].sort_values('sample_id').head(2).to_dict('records'):
                examples.append({**row, 'selection': 'two lowest sample IDs in each of five most-rejected classes',
                                 'interpretation_status': 'illustration only; no human adjudication or relabeling'})
        local = ROOT / 'runs/test' / protocol['study_id'] / ('gptoss__' + condition) / 'responses.jsonl'
        sources[str(local.relative_to(ROOT))] = runner.sha(local)
        local_rows = []
        reasoning_n, rendered_medium_n = 0, 0
        with local.open() as stream:
            for line in stream:
                r = json.loads(line)
                reasoning_n += bool(r['payload']['choices'][0]['message'].get('reasoning_content'))
                rendered_medium_n += 'Reasoning: medium' in r['request']['rendered']
                if r['scope'] == 'in':
                    local_rows.append({k: r[k] for k in ('sample_id', 'success', 'rejected', 'parsed_intent', 'reference')})
        local_frame = pd.DataFrame(local_rows)
        merged = ins.merge(local_frame, on='sample_id', suffixes=('_terra', '_gptoss'), validate='one_to_one')
        runner.require(len(merged) == 3080 and (merged.reference_terra == merged.reference_gptoss).all(), 'Pairing differs.')
        lost = merged[~merged.success_terra & merged.success_gptoss]
        gained = merged[merged.success_terra & ~merged.success_gptoss]
        paired.append({'condition': condition, 'n': len(merged),
                       'gptoss_correct_terra_wrong': len(lost), 'terra_correct_gptoss_wrong': len(gained),
                       'terra_lost_false_rejections': int(lost.rejected_terra.sum()),
                       'terra_lost_wrong_intent': int((lost.error_category == 'wrong_supported_intent').sum()),
                       'terra_lost_technical': int((lost.error_category == 'technical_failure').sum()),
                       'net_correct_advantage_gptoss': len(lost) - len(gained),
                       'gptoss_nonempty_reasoning_n': reasoning_n, 'gptoss_rendered_medium_n': rendered_medium_n})
    for left, right in [('zs_prompt_only', 'zs_enforced'), ('zs_enforced', 'five_enforced')]:
        a = records[left].query("scope == 'in'").set_index('sample_id')
        b = records[right].query("scope == 'in'").set_index('sample_id').loc[a.index]
        discordances.append({'from_condition': left, 'to_condition': right,
                             'corrected_n': int((~a.success & b.success).sum()),
                             'lost_correct_n': int((a.success & ~b.success).sum()),
                             'net_correct_change': int(b.success.sum() - a.success.sum()),
                             'rejected_in_both_n': int((a.rejected & b.rejected).sum())})
    OUT.mkdir(parents=True, exist_ok=True)
    tables = {'summary': summary, 'per_class_errors': classes, 'confusion_pairs': confusions,
              'illustrative_rejections': examples, 'paired_gptoss': paired,
              'condition_changes': discordances, 'reported_reasoning_by_outcome': usage_groups}
    for name, values in tables.items():
        pd.DataFrame(values).fillna(0 if name == 'per_class_errors' else float('nan')).to_csv(OUT / (name + '.csv'), index=False)
    report = {'generated_at': ns['now'](), 'inference_requests_sent': 0,
              'script_sha256': runner.sha(Path(__file__)), 'sources': sources,
              'parent_protocol_sha256': provenance['parent_protocol_sha256'],
              'terra_manifest_sha256': runner.sha(FOLDER / 'manifest.json'),
              'checks': dict(checks), 'summary': summary, 'paired_gptoss': paired,
              'limitations': ['Descriptive post-test analysis; no causal attribution to reasoning effort.',
                              'Reported reasoning-token counts do not expose or prove internal reasoning processes.',
                              'Illustrations are selected by stated rules; no annotation or human-review edits.',
                              'GPT-OSS used native medium; effort labels are not equal compute across models.'],
              'output_checksums': {p.name: runner.sha(p) for p in sorted(OUT.glob('*.csv'))}}
    (OUT / 'diagnosis.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'checks': dict(checks), 'summary': summary, 'paired_gptoss': paired}, indent=2))
    return records, protocol, notebook


if __name__ == '__main__':
    records, protocol, notebook = diagnose()
    try:
        from scripts.export_terra_reasoning_comparison import export_comparison
    except ModuleNotFoundError:
        from export_terra_reasoning_comparison import export_comparison
    export_comparison(records, protocol, notebook)
