"""Everything the main notebook runs. Each stage first looks for saved results and skips
work that is already complete, so existing results are never re-run or overwritten.

    from chapter4 import Study
    study = Study(allow_paid_api_calls=False)
    study.status()            # what is saved and what would run
    study.main_evaluation()   # 9 local models x 3 conditions, 3 encoder seeds, Terra low
    study.terra_high()        # exploratory Terra high extension
    study.synthetic_oos()     # 98 human-reviewed banking out-of-scope queries
    study.results()           # tables and figures

Two modes when something has to run:
  original      verify_frozen() passes: same paths, config, packages, llama.cpp build and
                weights as the frozen run. Results go to the original folders.
  reproduction  anything differs (another account, machine or package set). Paths are mapped
                to this clone, every model, data, prompt and code fingerprint is still checked,
                and each difference is recorded. Results go to runs/reproduction/<host>/ and
                results/reproduction/<host>/, never into the original folders.
"""
import contextlib
import io
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import frozen_source  # noqa: E402
from scripts import run_synthetic_oos as syn  # noqa: E402

STUDY_ID = 'banking77_main_v1'
TERRA = {'terra_low': 'banking77_main_v1_terra_low_v1', 'terra_high': 'banking77_main_v1_terra_high_v1'}
TERRA_LABEL = {'terra_low': 'Terra (low reasoning)', 'terra_high': 'Terra (high reasoning)'}
CONDITIONS = ('zs_enforced', 'five_enforced', 'zs_prompt_only')


class Skip(Exception):
    """A stage cannot run on this machine; the notebook continues with the next one."""


def say(message=''):
    print(message, flush=True)


def now():
    return datetime.now(timezone.utc).isoformat()


def ids_in(path):
    return {r['sample_id'] for r in syn.read_jsonl(path)}


def installed_packages(freeze_text):
    """Map package name to version from pip freeze output, including 'name @ url' lines.

    The frozen server environment lists most packages as local Conda builds ('name @ file://...'),
    which carry no version number; those are kept as 'local build' so they are not mistaken for
    missing packages.
    """
    packages = {}
    for line in freeze_text.splitlines():
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        if '==' in line:
            name, version = line.split('==', 1)
        elif ' @ ' in line:
            name, version = line.split(' @ ', 1)[0], 'local build'
        else:
            continue
        packages[re.sub(r'[-_.]+', '-', name.strip()).lower()] = version.strip()
    return packages


def check_llama_server_override():
    """Drop a LLAMA_SERVER value that names no existing program; warn about a valid one.

    The frozen code loads .env, so a value copied from an old .env.example would otherwise skip the
    llama.cpp build and break every local run.
    """
    override = os.environ.get('LLAMA_SERVER')
    if override is None:
        return
    if not (Path(override).is_file() or shutil.which(override)):
        say(f'Ignoring LLAMA_SERVER={override!r}: no such program. Using the llama.cpp builds in .runtime/ '
            'instead (built on first use).')
        del os.environ['LLAMA_SERVER']
    else:
        say(f'Using LLAMA_SERVER={override} for every local model, including GPT-OSS, which needs the '
            'patched build. Unset it to use the two builds in .runtime/.')


def gpu_inventory():
    """GPU names and driver versions; stable between sessions, unlike the full nvidia-smi output."""
    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu=name,driver_version', '--format=csv,noheader'],
                             capture_output=True, text=True, timeout=10, check=True).stdout
    except (FileNotFoundError, subprocess.SubprocessError):
        return None
    return sorted(line.strip() for line in out.splitlines() if line.strip())


def all_complete(folder, keys, ids):
    return all(ids_in(Path(folder) / key.replace(':', '__') / 'responses.jsonl') == ids for key in keys)


# ------------------------------------------------------------ encoder weights

def ensure_encoder_weights(root=ROOT):
    """Download any missing trained DeBERTa weight file from the GitHub release; check every SHA-256.

    Release, asset names and checksums are listed in snapshot/encoder_weights.json; the
    download itself is scripts/restore_encoder_weights.py (also usable on its own).
    """
    from scripts import restore_encoder_weights
    root = Path(root)
    manifest = syn.read(root / 'snapshot/encoder_weights.json')
    missing = [f['checkpoint'] for f in manifest['files']
               if not ((root / f['path']).is_file() and (root / f['path']).stat().st_size == f['bytes'])]
    if not missing:
        return
    say(f'Downloading {len(missing)} trained encoder weight file(s) (1.7 GB each) from the GitHub release '
        f'{manifest["release_tag"]} ...')
    restore_encoder_weights.restore(manifest, root, only=missing)
    say('Encoder weights verified.')


# ---------------------------------------------------------------------- study

class Study:
    """The four notebook steps over one clone of the repository.

    Creating it checks the frozen code against the protocol fingerprint (and refuses edited
    code) and loads the test and synthetic case lists; it runs no model. Each step first
    looks for complete saved results, in the original run folders and then in this
    machine's reproduction folder, and only runs what is missing.

    allow_paid_api_calls: without True, no step sends OpenAI requests; missing API results
        are reported with a cost estimate instead.
    root: the repository root; also becomes the working directory.
    """

    def __init__(self, allow_paid_api_calls=False, root=ROOT):
        os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')
        os.environ.setdefault('MPLBACKEND', 'module://matplotlib_inline.backend_inline'
                              if 'ipykernel' in sys.modules else 'Agg')
        self.root = Path(root)
        os.chdir(self.root)
        self.allow_paid = bool(allow_paid_api_calls)
        self.protocol, _ = frozen_source.verify(self.root)
        self.case_ids = set(self.protocol['case_order'])
        self.local_keys = [p['key'] for p in syn.local_profiles(self.protocol)]
        self.synthetic_cases, self.synthetic_source = syn.load_cases(self.root)
        self.synthetic_ids = {c['sample_id'] for c in self.synthetic_cases}
        self.host = re.sub(r'[^A-Za-z0-9_.-]', '-', platform.node()) or 'host'
        self.reproduction_phase = f'reproduction/{self.host}'
        self.context = None

    # -- where results live ----------------------------------------------------

    def _main_folders(self):
        return [self.root / 'runs/test' / STUDY_ID,
                self.root / 'runs' / self.reproduction_phase / 'test' / STUDY_ID]

    def _terra_folders(self, group):
        pid = TERRA[group]
        return [self.root / 'runs/api_extension' / pid / 'test' / pid,
                self.root / 'runs' / self.reproduction_phase / 'api_extension' / pid / 'test']

    def _synthetic_phases(self):
        return [syn.PHASE, f'{self.reproduction_phase}/synthetic_oos/{syn.EXT_ID}']

    def _done(self, folders, keys, ids):
        return next((f for f in folders if all_complete(f, keys, ids)), None)

    def _terra_keys(self):
        return [f'api:{c}' for c in CONDITIONS]

    def status(self):
        """Show, for every part of the study, where its complete results are saved or that it would run.

        Read-only: starts no model and sends no request.
        """
        import pandas as pd
        rows = []

        def add(part, folders, keys, ids):
            found = self._done(folders, keys, ids)
            rows.append({'part': part, 'configurations': len(keys), 'queries': len(ids),
                         'saved results': str(found.relative_to(self.root)) if found else 'none: will run'})

        add('Main evaluation: local models and encoders', self._main_folders(), self.local_keys, self.case_ids)
        add('Main evaluation: Terra low', self._terra_folders('terra_low'), self._terra_keys(), self.case_ids)
        add('Exploratory: Terra high', self._terra_folders('terra_high'), self._terra_keys(), self.case_ids)
        for group, keys in (('local', self.local_keys), ('terra_low', self._terra_keys()),
                            ('terra_high', self._terra_keys())):
            add(f'Synthetic banking OOS: {group}',
                [syn.folder(self.root, p) / group for p in self._synthetic_phases()], keys, self.synthetic_ids)
        from IPython.display import display
        with pd.option_context('display.max_colwidth', 100):
            display(pd.DataFrame(rows))
        say(f'Paid API calls allowed: {self.allow_paid}')

    # -- frozen code and machine setup --------------------------------------------

    def _local_context(self):
        """Load the frozen code once and decide between original and reproduction mode."""
        if self.context:
            return self.context
        try:
            import torch
            usable = torch.cuda.is_available() and torch.cuda.device_count() == 1
        except ImportError:
            usable = False
        if not usable:
            raise Skip('Local model runs need exactly one visible NVIDIA GPU with CUDA (the frozen run used a '
                       'Quadro RTX 8000). Run this notebook on the GPU server to execute them.')
        ensure_encoder_weights(self.root)
        buffer = io.StringIO()
        capture = contextlib.redirect_stdout(buffer)
        ns, protocol, changes = frozen_source.load(self.root, stage='prepare', capture=capture)
        check_llama_server_override()
        # The tracked runs/notebook_logs/frozen_prepare.log belongs to the original run. A reproduction
        # writes its own copy into its reproduction folder instead.
        self._prepare_log = buffer.getvalue()
        try:
            ns['verify_frozen']()
            mode, reason = 'original', None
        except (AssertionError, RuntimeError, TypeError, OSError) as error:  # OSError: e.g. another account's unreadable llama-server
            mode, reason = 'reproduction', f'{type(error).__name__}: {error}'
        if mode == 'original':
            log = self.root / 'runs/notebook_logs/frozen_prepare.log'
            log.parent.mkdir(parents=True, exist_ok=True)
            log.write_text(self._prepare_log)
            self.context = {'ns': ns, 'protocol': protocol, 'profiles': syn.local_profiles(protocol),
                            'verify': ns['verify_frozen'], 'mode': 'original', 'prefix': None,
                            'execution': 'Frozen code from chapter4_frozen.py; verify_frozen() passed before and after; '
                                         'frozen run_condition(), one first attempt per case, no retries.'}
            if changes:
                say(f'Note: the frozen code rewrote {[c["path"] for c in changes]}; the frozen versions were kept.')
            say('Setup matches the frozen run exactly: running in original mode.')
        else:
            self.context = self._reproduction_context(ns, protocol, reason, changes)
        return self.context

    def _reproduction_context(self, ns, protocol, reason, changes):
        """Set up a labelled reproduction when this machine differs from the frozen server.

        Maps the original absolute paths to this clone, unpacks the saved llama.cpp build if
        needed, and refuses to continue if any frozen input (data, prompts, configuration)
        differs. Differences that are allowed (backend binary, Python packages, hardware)
        are recorded in runs/reproduction/<host>/manifest.json.
        """
        root = self.root
        config = protocol['config']
        old_root = str(Path(config['llama_server']).parents[4])
        old_cache = config['artifact_cache']['root']
        new_cache = os.environ.get('CODEMA_MODEL_CACHE', str(root / 'models/cache'))

        def remap(value):
            return json.loads(json.dumps(value).replace(old_cache, new_cache).replace(old_root, str(root)))

        cfg = remap(config)
        profiles = remap(syn.local_profiles(protocol))
        ns['CFG'] = cfg
        binary = Path(os.environ.get('LLAMA_SERVER', cfg['llama_server']))
        source_builds = []
        if not os.environ.get('LLAMA_SERVER'):
            from scripts import build_llama_server, restore_server_snapshot
            if build_llama_server.missing_builds(root):
                if restore_server_snapshot.parts_present('backends') and shutil.which('zstd'):
                    say('Unpacking the saved llama.cpp builds from snapshot/ ...')
                    restore_server_snapshot.restore('backends', False)
                else:
                    try:
                        source_builds = build_llama_server.build(root, say=say)
                    except build_llama_server.BuildUnavailable as error:
                        raise Skip(str(error)) from None
        mismatched = []
        for name, expected in protocol['hashes'].items():
            if name == frozen_source.CODE_KEY or name.startswith('runs/artifacts/'):
                continue  # code verified by frozen_source; artifact records contain the old absolute paths
            path = root / name
            if not path.is_file() or frozen_source.sha(path) != expected:
                mismatched.append(name)
        if mismatched:
            raise RuntimeError(f'Frozen inputs differ, so this would not be the same experiment: {mismatched}')
        frozen_binary = sorted(set(protocol['binary_sha256'].values()))
        actual_binary = frozen_source.sha(binary) if binary.is_file() else None
        current = installed_packages(subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True))
        frozen = installed_packages(protocol['environment'])
        # Most frozen packages are local Conda builds without a version number in pip freeze. The
        # frozen inventory config/requirements.server.txt (part of the protocol fingerprint) has their
        # versions, so they are compared too. Any left without a version are counted, not listed.
        inventory = installed_packages((root / 'config/requirements.server.txt').read_text())
        for name, version in frozen.items():
            if version == 'local build' and name in inventory:
                frozen[name] = inventory[name]
        unversioned = sorted(k for k in frozen if frozen[k] == 'local build' and k in current)
        packages = {
            'different_versions': {k: {'frozen': frozen[k], 'here': current[k]} for k in sorted(frozen)
                                   if k in current and frozen[k] != 'local build' and frozen[k] != current[k]},
            'only_in_frozen': {k: frozen[k] for k in sorted(frozen) if k not in current},
            'only_here': {k: current[k] for k in sorted(current) if k not in frozen},
            'frozen_local_builds_present_without_version_check': len(unversioned)}
        # The manifest must stay identical between sessions so an interrupted run can resume. Changing
        # telemetry (nvidia-smi readings) and the session's own details go to sessions.jsonl instead.
        hardware = ns['hardware_snapshot']()
        stable_hardware = {k: v for k, v in hardware.items() if k != 'nvidia_smi'}
        stable_hardware['gpus'] = gpu_inventory()
        builds = [json.loads(p.read_text()) for p in sorted((root / '.runtime').glob('*/source_build.json'))]
        manifest = {
            'mode': 'reproduction', 'study_id': STUDY_ID, 'host': platform.node(),
            'why_not_original': reason,
            'parent_protocol_sha256': frozen_source.sha(root / frozen_source.PROTOCOL),
            'code_sha256': protocol['hashes'][frozen_source.CODE_KEY],
            'path_mapping': {old_root: str(root), old_cache: new_cache},
            'verified_identical': 'model weights (SHA-256 on download), encoder weights, data, splits, annotations, '
                                  'prompts, grammar, chat template, backend patch and study code',
            'deviations': {'llama_server_sha256': None if actual_binary in frozen_binary else
                           {'frozen': frozen_binary, 'here': actual_binary},
                           'llama_server_source_builds': builds,
                           'python_packages': packages, 'hardware': stable_hardware,
                           'frozen_code_rewrites_restored': [c['path'] for c in changes]},
        }
        folder = root / 'runs' / self.reproduction_phase
        syn.verify_or_save_manifest(folder / 'manifest.json', manifest)
        # The frozen code appends logs such as runs/cache/events.jsonl to the original run's records.
        # In a reproduction those lines go to the same relative path inside the reproduction folder.
        original_append = ns['append_jsonl']
        runs = (root / 'runs').resolve()

        def append_jsonl(path, row):
            target = Path(path).resolve()
            if target.is_relative_to(runs) and not target.is_relative_to(folder.resolve()):
                target = folder / 'redirected' / target.relative_to(runs)
            return original_append(target, row)

        ns['append_jsonl'] = append_jsonl
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / 'sessions.jsonl').open('a') as stream:
            stream.write(json.dumps({'started_at': now(), 'hardware_snapshot': hardware,
                                     'built_this_session': source_builds}) + '\n')
        (folder / 'frozen_prepare.log').write_text(self._prepare_log)
        say(f'Setup differs from the frozen run ({reason}).')
        say(f'Running in reproduction mode; results go to runs/{self.reproduction_phase}/. '
            f'Differences are recorded in runs/{self.reproduction_phase}/manifest.json.')

        def verify():
            frozen_source.verify(root)
            for name in protocol['hashes']:
                if name != frozen_source.CODE_KEY and not name.startswith('runs/artifacts/'):
                    if frozen_source.sha(root / name) != protocol['hashes'][name]:
                        raise RuntimeError(f'Frozen input changed during the run: {name}')

        return {'ns': ns, 'protocol': protocol, 'profiles': profiles, 'verify': verify, 'mode': 'reproduction',
                'prefix': self.reproduction_phase,
                'execution': f'Reproduction on {platform.node()}: frozen code from chapter4_frozen.py with paths '
                             'mapped to this clone; frozen run_condition(), one first attempt per case, no retries.'}

    def _guarded(self, context, call):
        """Run call() while protecting frozen inputs; any write the frozen code attempts is undone and logged."""
        changes = []
        with frozen_source.guard(self.root, context['protocol'], changes):
            call()
        if changes:
            record = self.root / 'runs' / (context['prefix'] or 'notebook_logs') / 'frozen_input_writes.jsonl'
            record.parent.mkdir(parents=True, exist_ok=True)
            with record.open('a') as stream:
                for change in changes:
                    stream.write(json.dumps({'at': now(), **change}, ensure_ascii=False) + '\n')
            say(f'Kept the frozen versions of {[c["path"] for c in changes]} (attempted writes saved in {record.name}).')

    # -- stages -------------------------------------------------------------------

    def main_evaluation(self):
        """Chapter 4 main results: 9 local models x 3 prompt conditions, 3 encoder seeds and Terra low.

        Missing local results need one NVIDIA GPU and run with the frozen code, in original
        mode on the frozen setup and as a labelled reproduction elsewhere; without a GPU this
        part is skipped with a note. Missing Terra low results need allow_paid_api_calls.
        """
        say('Main evaluation: 9 local models x 3 conditions and 3 encoder seeds on 4,067 test queries.')
        found = self._done(self._main_folders(), self.local_keys, self.case_ids)
        if found:
            say(f'  Saved results are complete in {found.relative_to(self.root)}; nothing to run.')
        else:
            try:
                self._run_main_local()
            except Skip as skip:
                say(f'  Skipped: {skip}')
        self._api_main('terra_low')

    def _run_main_local(self):
        import pandas as pd
        context = self._local_context()
        ns = context['ns']
        say('  This took about 10 days on one Quadro RTX 8000 in the frozen run. Interrupted runs resume.')
        if context['mode'] == 'original':
            self._guarded(context, ns['evaluate_all'])
            return
        phase, cases = f'{context["prefix"]}/test', pd.DataFrame(self.protocol['cases'])

        def run():
            for model_id in dict.fromkeys(p['model_id'] for p in context['profiles']):
                group = [p for p in context['profiles'] if p['model_id'] == model_id]
                pending = [p for p in group if ids_in(self.root / 'runs' / phase / STUDY_ID /
                                                      p['key'].replace(':', '__') / 'responses.jsonl') != self.case_ids]
                if not pending:
                    continue
                runtime = ns['make_runtime'](pending[0], phase)
                try:
                    runtime.start()
                    for entry in pending:
                        ns['run_condition'](runtime, entry, cases, phase, STUDY_ID)
                finally:
                    runtime.close()
            context['verify']()

        self._guarded(context, run)

    def terra_high(self):
        """Exploratory extension: Terra with high reasoning on the test queries (paid if results are missing)."""
        say('Exploratory extension: Terra with high reasoning on the same 4,067 test queries.')
        self._api_main('terra_high')

    def _paid_allowed(self, what, estimate):
        """True only if paid calls are switched on and an API key is set; otherwise explain what is missing."""
        if not self.allow_paid:
            say(f'  {what} has no saved results. Set ALLOW_PAID_API_CALLS = True (and OPENAI_API_KEY in .env) '
                f'to run it; estimated cost USD {estimate:.2f} before tax.')
            return False
        from dotenv import load_dotenv
        load_dotenv(self.root / '.env')
        if not os.environ.get('OPENAI_API_KEY'):
            say(f'  {what}: add OPENAI_API_KEY to .env first.')
            return False
        return True

    def _api_main(self, group):
        """Re-run a Terra test run as a reproduction, but only if its saved results are absent and paid calls are allowed."""
        label = TERRA_LABEL[group]
        found = self._done(self._terra_folders(group), self._terra_keys(), self.case_ids)
        if found:
            say(f'  {label}: saved results are complete in {found.relative_to(self.root)}; nothing to run.')
            return
        prices = syn.read(self.root / 'config/terra_api_prices.json')
        estimate = syn.estimate_cost(group, len(self.case_ids), prices, self.root)
        if not self._paid_allowed(label, estimate):
            return
        pid = TERRA[group]
        m, ns, manifest, _ = syn.api_setup(group, self.protocol['cases'],
                                           {'dataset': 'frozen test split', 'protocol': frozen_source.PROTOCOL},
                                           self.root, synthetic=False)
        manifest.update(purpose=f'Reproduction of the {pid} test run; its saved results were absent.',
                        limits=['The API model alias is unpinned and no seed is sent, so answers can differ.'])
        phase = f'{self.reproduction_phase}/api_extension/{pid}'
        syn.api_execute(m, ns, manifest, self.protocol['cases'], self.root / 'runs' / phase / 'test', phase, 'test')

    def synthetic_oos(self):
        """The 98 synthetic banking out-of-scope requests for local models, Terra low and Terra high.

        Each group runs only if its results are missing: local models need a GPU, the Terra
        groups need allow_paid_api_calls (switching it on is recorded as the authorization).
        """
        say(f'Synthetic banking out-of-scope set: {len(self.synthetic_cases)} human-approved queries.')
        groups = {'local': self.local_keys, 'terra_low': self._terra_keys(), 'terra_high': self._terra_keys()}
        for group, keys in groups.items():
            found = self._done([syn.folder(self.root, p) / group for p in self._synthetic_phases()], keys,
                               self.synthetic_ids)
            if found:
                say(f'  {group}: saved results are complete in {found.relative_to(self.root)}; nothing to run.')
                continue
            try:
                if group == 'local':
                    self._run_synthetic_local()
                else:
                    self._run_synthetic_api(group)
            except Skip as skip:
                say(f'  {group}: skipped. {skip}')

    def _run_synthetic_local(self):
        context = self._local_context()
        phase = syn.PHASE if context['mode'] == 'original' else f'{context["prefix"]}/synthetic_oos/{syn.EXT_ID}'
        self._guarded(context, lambda: syn.run_local(self.synthetic_cases, self.synthetic_source,
                                                     {**context, 'phase': phase}))

    def _run_synthetic_api(self, group):
        prices = syn.read(self.root / 'config/terra_api_prices.json')
        estimate = syn.estimate_cost(group, len(self.synthetic_cases), prices, self.root)
        if not self._paid_allowed(f'{group} on the synthetic set', estimate):
            return
        # The notebook switch is the user's release for these paid groups; record it as such.
        path = syn.folder(self.root) / 'execution_hold.json'
        hold = syn.read(path) if path.is_file() else {}
        if not (hold.get('hold') is False and group in hold.get('authorized_groups', [])):
            hold.update(hold=False, authorized_groups=sorted(set(hold.get('authorized_groups', [])) | {group}),
                        direct_user_authorization='ALLOW_PAID_API_CALLS = True in empirical_chapter4.ipynb',
                        recorded_at=now())
            syn.save_json(path, hold)
        syn.run_api(group, self.synthetic_cases, self.synthetic_source)

    # -- results ------------------------------------------------------------------

    def results(self):
        """Show the comparison tables from the saved exports in results/chapter4/.

        Never rewrites committed exports. Results from a reproduction on this machine are
        analysed with the frozen analysis code and shown separately.
        """
        from IPython.display import display
        exports = self.root / 'results/chapter4'
        # Score the synthetic set only when its saved table is missing, so reruns never rewrite committed files.
        if (not (exports / 'synthetic_banking_oos_v4/oos_rejection.csv').is_file() and
                any((syn.folder(self.root, syn.PHASE) / g / 'manifest.json').exists() for g in syn.GROUPS)):
            syn.analyse(self.root, syn.PHASE)
        say('Main results (local models, encoders, Terra low and Terra high) and the synthetic banking '
            'out-of-scope set, from saved exports:')
        if (exports / '4_1_in_scope_quality.csv').is_file():
            from analysis.model_comparison_tables import ModelComparisonTables
            ModelComparisonTables().show_all(condition='zs_enforced')
            say('Other conditions: ModelComparisonTables().show_all(condition="five_enforced") or "zs_prompt_only".')
        else:
            say('  No saved Chapter 4 exports in results/chapter4.')
        reproduction = self.root / 'runs' / self.reproduction_phase / 'test' / STUDY_ID
        if all_complete(reproduction, self.local_keys, self.case_ids):
            self._analyse_reproduction()
        phase = self._synthetic_phases()[1]
        if any((syn.folder(self.root, phase) / g / 'manifest.json').exists() for g in syn.GROUPS):
            say('\nReproduction on this machine, synthetic banking out-of-scope set '
                '(share answered None_of_the_above, 95% exact interval):')
            table = syn.analyse(self.root, phase, self.root / 'results' / phase)
            if len(table):
                columns = ['profile', 'n', 'rejected', 'oos_recall', 'ci_low', 'ci_high', 'invalid',
                           'frozen_banking_oos_n', 'frozen_banking_oos_recall']
                display(table[columns].sort_values('oos_recall', ascending=False).round(3))
        elif not (exports / 'synthetic_banking_oos_v4/oos_rejection.csv').is_file():
            say('\nNo synthetic-set results yet.')

    def _analyse_reproduction(self):
        """Frozen analysis code over the reproduction records, written to results/reproduction/<host>/."""
        from IPython.display import display
        import pandas as pd
        context = self._local_context()
        ns = context['ns']
        out = self.root / 'results' / self.reproduction_phase / 'chapter4'
        out.mkdir(parents=True, exist_ok=True)
        protocol = {**self.protocol, 'profiles': context['profiles'] + [
            p for p in self.protocol['profiles'] if p['model_id'] == 'api']}
        ns.update(RUNS=self.root / 'runs' / self.reproduction_phase, OUT=out, verify_frozen=lambda: protocol)
        self._guarded(context, ns['analyse_all'])
        say(f'Reproduction analysis written to {out.relative_to(self.root)}:')
        display(pd.read_csv(out / '4_1_in_scope_quality.csv'))
