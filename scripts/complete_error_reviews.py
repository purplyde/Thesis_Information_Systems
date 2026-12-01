"""Apply the recorded, case-specific review notes to the frozen review samples.

GPT-6.1 Sol (high reasoning, in Codex) drafted the tags and rationales as a tool. The
thesis author then reviewed all 360 rows. No inference, relabeling or rescoring. Only tags,
review_rationale and reviewed_by change in the two sampled sheets. CSV and
LaTeX stay synchronized; original snapshots and review provenance are retained.
"""
import hashlib
import json
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/chapter4'
PROVENANCE = OUT / 'error_review_provenance'
BACKUP = PROVENANCE / 'before_review'
MERGED = PROVENANCE / 'review_provenance.json'
REVIEWER = 'Author review assisted by GPT-6.1 Sol in Codex'
PRIOR_REVIEWERS = {'Codex automated review (not human adjudication)'}
REVIEWER_TYPE = 'ai_assisted_human_review'
HUMAN_REVIEW = ('The thesis author reviewed all 360 AI-drafted tags and rationales. Single reviewer, not blind, '
                'no independent second reviewer or inter-rater agreement.')
FIELDS = ['tags', 'review_rationale', 'reviewed_by']
SHEETS = {'error': '4_5_error_review', 'discordant': '4_5_discordant_review'}
CODEBOOK = {
    'wrong_supported_intent': 'A valid supported output differs from the fixed supported reference; this is benchmark accounting, not a claim the reference is uniquely supported by the wording.',
    'false_rejection': 'A valid None_of_the_above output on a case whose fixed reference is supported; applies regardless of ambiguity.',
    'local_matches_reference': 'The local Llama output matches the fixed reference and the comparator does not; not an independent correctness adjudication.',
    'comparator_matches_reference': 'The Terra-low or seed-42 encoder output matches the fixed reference and Llama does not; not an independent correctness adjudication.',
    'transaction_type_confusion': 'Different payment/funding/card/channel/direction subtypes are selected or conflated.',
    'state_confusion': 'Pending, declined, failed, already reversed or not-yet-refunded states are conflated or not disambiguated.',
    'operation_confusion': 'The selected operation differs: obtain versus use, change versus unblock, link versus activate, complaint versus remedy, purpose versus procedure.',
    'over_generalization': 'A prediction retains a broad topic while dropping a more specific cue present in the query.',
    'underspecified_query': 'The visible query omits context needed to distinguish at least two plausible routes; reference context is not inferred as a fact.',
    'reference_definition_tension': 'The literal wording does not clearly fit the written reference definition, or appears to fit another definition more directly; this is not a confirmed label error.',
    'multiple_intents': 'The query expresses more than one problem, remedy, condition or service aspect, permitting competing routing priorities.',
    'negation_missed': 'The predicted type contradicts an explicit negated qualifier in the visible text.',
    'unsupported_inference': 'A predicted mechanism, cause, subtype or remedy lacks a stated cue; no claim is made about hidden model reasoning.',
    'paraphrase_or_typo': 'A paraphrase, acronym or possibly corrupted word is relevant to interpreting the query; uncertainty is retained.',
    'clear_supported_request': 'The query explicitly matches a supported service more closely than fallback, without needing the disputed reference subtype to be inferred.',
}
CODES = dict(zip('TSOGURMNIPC', [
    'transaction_type_confusion', 'state_confusion', 'operation_confusion', 'over_generalization',
    'underspecified_query', 'reference_definition_tension', 'multiple_intents', 'negation_missed',
    'unsupported_inference', 'paraphrase_or_typo', 'clear_supported_request']))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def core_hash(row):
    core = {k: v for k, v in row.items() if k not in FIELDS}
    return hashlib.sha256(json.dumps(core, sort_keys=True, ensure_ascii=False,
                                    default=lambda x: x.item()).encode()).hexdigest()


def main():
    PROVENANCE.mkdir(parents=True, exist_ok=True)
    BACKUP.mkdir(exist_ok=True)
    archived_names = [name + extension for name in SHEETS.values() for extension in ('.csv', '.tex')]
    archived_names += ['analysis_manifest.json', 'chapter4_export_guide.md']
    if not (BACKUP / 'archive_manifest.json').exists():
        for name in archived_names:
            shutil.copyfile(OUT / name, BACKUP / name)
        save(BACKUP / 'archive_manifest.json', {
            'captured_at': datetime.now(timezone.utc).isoformat(),
            'purpose': 'Original sampled sheets, blank reviewer fields, and export provenance before authorized automated review.',
            'files': {name: sha(BACKUP / name) for name in archived_names}})
    archived = json.loads((BACKUP / 'archive_manifest.json').read_text())
    for name, digest in archived['files'].items():
        require(sha(BACKUP / name) == digest, 'Pre-review archive changed: ' + name)
    notes = pd.read_csv(PROVENANCE / 'row_notes.tsv', sep='\t', keep_default_na=False)
    require(len(notes) == 360 and not notes.duplicated(['sheet', 'row']).any(), 'Expected 360 unique recorded notes.')
    codebook = {'reviewer': REVIEWER, 'reviewer_type': REVIEWER_TYPE, 'human_review': HUMAN_REVIEW,
                'independent_second_review': False, 'blinded': False, 'multi_label': True, 'tags': CODEBOOK, 'input_code_mapping': CODES,
                'unit': 'one sampled sheet row; repeated queries/models are not independent observations',
                'limits': 'AI-drafted assessment reviewed by one human (the author) with visible references and predictions. No independent expert validation or inter-rater agreement is claimed. Ambiguity flags are hypotheses, not corrected labels.'}
    annotations, tag_counts, verification = [], [], {}
    for sheet, name in SHEETS.items():
        before = pd.read_csv(BACKUP / (name + '.csv'), keep_default_na=False)
        current = pd.read_csv(OUT / (name + '.csv'), keep_default_na=False)
        core_columns = [c for c in before if c not in FIELDS]
        pd.testing.assert_frame_equal(before[core_columns], current[core_columns])
        expected_n = 300 if sheet == 'error' else 60
        subset = notes[notes.sheet == sheet].set_index('row')
        require(len(before) == expected_n and set(subset.index) == set(range(expected_n)), 'Review sample coverage differs.')
        keys = ['profile', 'sample_id'] if sheet == 'error' else ['pair', 'sample_id']
        require(not before.duplicated(keys).any(), 'Duplicate review keys.')
        frame = current.copy()
        for i, row in before.iterrows():
            note = subset.loc[i]
            secondary = [CODES[c] for c in note.tag_codes.split(',')]
            if sheet == 'error':
                require(row.outcome == 'valid_incorrect', 'Inspect a technical failure separately rather than infer its cause.')
                primary = 'false_rejection' if row.parsed_intent == 'None_of_the_above' else 'wrong_supported_intent'
            else:
                require((row.local_outcome == 'valid_correct') != (row.reference_outcome == 'valid_correct'),
                        'A discordant sample no longer has one reference match.')
                primary = 'local_matches_reference' if row.local_outcome == 'valid_correct' else 'comparator_matches_reference'
            tags = ';'.join([primary] + secondary)
            rationale = note.rationale
            require(len(rationale) >= 60 and rationale.strip(), 'A case-specific rationale is missing.')
            old_reviewer = str(current.loc[i, 'reviewed_by'])
            require(not old_reviewer or old_reviewer == REVIEWER or old_reviewer in PRIOR_REVIEWERS, 'Preserve an existing different reviewer: ' + row.sample_id)
            frame.loc[i, FIELDS] = [tags, rationale, REVIEWER]
            annotations.append({'sheet': name, **{k: row[k] for k in keys}, 'evidence_sha256': core_hash(row.to_dict()),
                                'tags': tags, 'review_rationale': rationale, 'reviewed_by': REVIEWER})
        pd.testing.assert_frame_equal(before[core_columns], frame[core_columns])
        require(frame[FIELDS].ne('').all().all(), 'An annotation field remains blank.')
        for extension, content in [('.csv', frame.to_csv(index=False)),
                                   ('.tex', frame.to_latex(index=False, escape=True, float_format='%.4f'))]:
            temporary = OUT / (name + extension + '.tmp')
            temporary.write_text(content)
            temporary.replace(OUT / (name + extension))
        group_column = 'profile' if sheet == 'error' else 'pair'
        for group, sample in frame.groupby(group_column):
            counts = Counter(tag for tags in sample.tags for tag in tags.split(';'))
            tag_counts.extend({'sheet': name, 'group': group, 'tag': tag, 'tagged_sample_rows': n,
                               'sample_rows': len(sample), 'sample_fraction': n / len(sample)} for tag, n in sorted(counts.items()))
        verification[name] = {'rows': len(frame), 'all_review_fields_filled': True, 'all_other_fields_unchanged': True,
                              'unique_queries': int(frame.sample_id.nunique()), 'csv_sha256': sha(OUT / (name + '.csv')),
                              'tex_sha256': sha(OUT / (name + '.tex'))}
    with (PROVENANCE / 'annotations.jsonl').open('w') as stream:
        for row in annotations:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    pd.DataFrame(tag_counts).to_csv(PROVENANCE / 'sample_tag_counts.csv', index=False)
    guide = (OUT / 'chapter4_export_guide.md').read_text()
    guide = guide.replace('Complete sampled review sheets; use failure_populations for counts.',
        'Sampled sheets contain automated tags and case-specific rationales, with reviewer provenance; human adjudication is not recorded. Use failure_populations for counts.')
    guide = guide.replace('New Terra error-review samples are generated with blank human-review fields. Existing human fields are preserved.',
        'Terra-low and the original sampled error/disagreement sheets now have automated review entries. See error_review_provenance/ for the rubric, unchanged pre-review copies and review provenance. No human adjudication is claimed.')
    guide = guide.replace('Sampled sheets contain automated tags and case-specific rationales, with reviewer provenance; human adjudication is not recorded.',
        'Sampled sheets contain case-specific tags and rationales drafted with GPT-6.1 Sol in Codex and reviewed by the author, with reviewer provenance; there is no independent second review.')
    guide = guide.replace('now have automated review entries.', 'now have review entries drafted with GPT-6.1 Sol in Codex and reviewed by the author.')
    guide = guide.replace('No human adjudication is claimed.', 'No independent second review or inter-rater agreement is claimed.')
    (OUT / 'chapter4_export_guide.md').write_text(guide)
    protocol = ROOT / 'runs/banking77_main_v1/protocol.json'
    # One file holds the reviewer attribution, codebook, review record and verification.
    # The reviewer and verification sections are kept as recorded; codebook and review are rebuilt here.
    merged = json.loads(MERGED.read_text())
    require({'reviewer', 'verification'} <= set(merged), 'review_provenance.json lacks its reviewer or verification section.')
    previous = merged.get('review', {})
    drafted_at = previous.get('ai_draft_applied_at', previous.get('reviewed_at', datetime.now(timezone.utc).isoformat()))
    report = {'ai_draft_applied_at': drafted_at, 'recorded_at': datetime.now(timezone.utc).isoformat(),
              'reviewer': REVIEWER, 'reviewer_type': REVIEWER_TYPE, 'ai_tool': 'GPT-6.1 Sol, high reasoning, in Codex',
              'human_review': HUMAN_REVIEW, 'independent_second_review': False, 'blinded': False,
              'scope': 'The unchanged 300 error and 60 disagreement rows sampled by the frozen notebook; API rows mean Terra low.',
              'inference_requests_sent': 0, 'labels_changed': 0, 'predictions_changed': 0, 'scores_changed': 0,
              'parent_protocol_sha256': sha(protocol), 'script_sha256': sha(Path(__file__)),
              'row_notes_sha256': sha(PROVENANCE / 'row_notes.tsv'), 'codebook_sha256': hashlib.sha256(json.dumps(codebook, sort_keys=True, ensure_ascii=False).encode()).hexdigest(),
              'annotations_sha256': sha(PROVENANCE / 'annotations.jsonl'), 'sheets': verification,
              'pre_review_snapshot': 'error_review_provenance/before_review/archive_manifest.json',
              'interpretation': 'Sample-specific, multi-label observations drafted with AI and reviewed by the author, not error-population prevalence, confirmed mislabels or independently validated findings.',
              'historical_checksums': 'Original completion/setup/export snapshots predate these authorized reviewer-field edits. Their archived state is retained; this record documents the post-run annotation delta.'}
    save(MERGED, {'reviewer': merged['reviewer'], 'codebook': codebook, 'review': report,
                  'verification': merged['verification']})
    manifest = json.loads((OUT / 'analysis_manifest.json').read_text())
    for name in [n + ext for n in SHEETS.values() for ext in ('.csv', '.tex')] + ['chapter4_export_guide.md']:
        manifest['output_checksums'][name] = sha(OUT / name)
    manifest['qualitative_review_update'] = {
        'review_provenance': 'error_review_provenance/review_provenance.json', 'sha256': sha(MERGED),
        'original_export_manifest': 'error_review_provenance/before_review/analysis_manifest.json',
        'reviewer_type': REVIEWER_TYPE, 'independent_second_review': False,
        'numerical_results_unchanged': True}
    save(OUT / 'analysis_manifest.json', manifest)
    checksums = PROVENANCE / 'artifact_checksums.json'
    listed = sorted(str(p.relative_to(PROVENANCE)) for p in PROVENANCE.rglob('*')
                    if p.is_file() and p != checksums and p.name != '.DS_Store')
    save(checksums, {'files': {name: sha(PROVENANCE / name) for name in listed}})
    print(json.dumps({'review_rows': len(annotations), 'reviewer': REVIEWER, 'sheets': verification}, indent=2))


if __name__ == '__main__':
    main()
