"""Timed, resumable daylight search judged by the frozen local brightness model."""
import argparse
from datetime import datetime
from hashlib import sha256
from html import escape
import json
import math
from pathlib import Path
import random
import time
from zoneinfo import ZoneInfo

from streetlab.brightness_model import BrightnessModel
from streetlab.build_world import read, save, run_lock
from streetlab.lighting_feature_trial import Trial, CONTROLS, DEFAULT_MODEL, trial_context, latest_ready_build
from streetlab.lighting_optimizer import AdaptiveSampler
from streetlab.lighting_population import appearance_descriptor, appearance_distance
from streetlab.lighting_runs import allocate_run
from streetlab.lighting_search import Search, baseline_knobs, link

MODEL_ID = 'brightness_four'
VERSION = 'brightness-timed-branches-v1'
DEFAULT_MINUTES = 30
MIN_GAIN = .02
RANGES = {key: (*bounds, 8) for key, bounds in CONTROLS.items()}


class BudgetExpired(Exception):
    pass


def search_context(build):
    spec, baseline, _, heldout, condition, signature = trial_context(build)
    names = [v['image'] for v in spec['views']]
    count = max(2, len(names) // 3)
    # One representative per contiguous exploration section. Never inspect the
    # held-out images to select these positions or propose a lighting setting.
    exploration = names[:-count:2]
    if len(exploration) < 2:
        raise ValueError('探索用の道路視点が2地点以上必要です。')
    return spec, baseline, exploration, heldout, condition, signature


def rating(result):
    outside = sum(bool(row['outside_training_range']) for row in result['views'])
    return {'mean_score': result['mean_score'], 'eligible': outside == 0,
            'outside_range_images': outside, 'image_count': len(result['views'])}


def propose(state, seed, strategy):
    index = len(state['history'])
    rng = random.Random(f'{VERSION}:{seed}:{index}:{strategy}')
    branches = state['branches']
    weights = []
    for parent in branches:
        margins = [row['confirmed_margins'][parent] for step in state['history']
                   for row in step['trials'] if parent in row['confirmed_margins']]
        weights.append((sum(m > 0 for m in margins) + 1) / (len(margins) + 2)
                       + math.sqrt(math.log(index + 2) / (len(margins) + 1)))
    parent = rng.choices(branches, weights=weights)[0]
    sampler = AdaptiveSampler(state, parent, RANGES, (state['knobs']['initial']['look'],))
    # Global proposals keep arriving even when all local branches have stalled.
    if strategy == 'random' or index < 4 or index % 4 == 0:
        kind, parents, knobs = 'broad', [parent], sampler.broad(rng)
    elif len(branches) > 1 and rng.random() < .3:
        other = rng.choice([b for b in branches if b != parent])
        kind, parents = 'merge', [parent, other]
        knobs = sampler.merge(state['knobs'][other], rng)
    else:
        kind, parents, knobs = 'variation', [parent], sampler.sample(rng)
    return {'id': f'c{index+1:06d}', 'parents': parents, 'kind': kind,
            'knobs': knobs, 'optimizer': sampler.diagnostics}


class FeatureSearch(Trial):
    def __init__(self, folder, context, model, info):
        super().__init__(folder, context, model, None)
        self.info = info
        self.deadline = None
        self.appearances = {}

    def check_budget(self):
        if self.deadline is not None and time.monotonic() >= self.deadline:
            raise BudgetExpired()

    def frames(self, candidate, knobs, names):
        if any(not (self.folder / 'candidates' / candidate / name).is_file() for name in names):
            self.check_budget()
        return super().frames(candidate, knobs, names)

    def descriptor(self, candidate, state):
        if candidate not in self.appearances:
            paths = [p for _, _, p in self.frames(candidate, state['knobs'][candidate], self.exploration)]
            self.appearances[candidate] = appearance_descriptor(paths)
        return self.appearances[candidate]

    def update_branches(self, state, candidate):
        pool = list(dict.fromkeys([state['best'], *state['branches'], candidate]))
        valid = [c for c in pool if state['ratings'][c]['eligible']]
        valid.sort(key=lambda c: state['ratings'][c]['mean_score'], reverse=True)
        if state['best'] in valid:
            valid.remove(state['best'])
            valid.insert(0, state['best'])
        active = []
        for item in valid:
            if active and state['ratings'][item]['mean_score'] < state['ratings'][active[0]]['mean_score'] - .4:
                continue
            descriptor = self.descriptor(item, state)
            if all(appearance_distance(descriptor, self.descriptor(other, state)) >= .015 for other in active):
                active.append(item)
            if len(active) == 12:
                break
        state['branches'] = active or ['initial']

    def prepare(self, state):
        initial = self.score('initial', state['knobs']['initial'], self.exploration)
        state['ratings']['initial'] = rating(initial)
        save(self.folder / 'state.json', state)

    def explore(self, state, minutes, candidate_limit, seed, strategy):
        if 'initial' not in state['ratings']:
            self.prepare(state)
        if not state['ratings']['initial']['eligible']:
            print('初期画像がモデルの学習範囲外です。照明は変更せず、確認用の結果を保存します。', flush=True)
            return '初期画像が学習範囲外のため変更を保留'
        started = time.monotonic()
        self.deadline = started + minutes * 60
        prior_elapsed = state['search_elapsed_seconds']
        try:
            while candidate_limit is None or len(state['history']) < candidate_limit:
                self.check_budget()
                candidate = f'c{len(state["history"])+1:06d}'
                pending = self.folder / 'proposals' / (candidate + '.json')
                row = read(pending) if pending.exists() else propose(state, seed, strategy)
                if row['id'] != candidate:
                    raise ValueError('保存済み候補の番号が一致しません。')
                if not pending.exists():
                    save(pending, row)
                state['knobs'][candidate] = row['knobs']
                result = self.score(candidate, row['knobs'], self.exploration)
                observed = rating(result)
                state['ratings'][candidate] = observed
                row['confirmed_margins'] = {}
                if observed['eligible']:
                    for parent in row['parents']:
                        if state['ratings'][parent]['eligible']:
                            delta = observed['mean_score'] - state['ratings'][parent]['mean_score']
                            row['confirmed_margins'][parent] = 1 if delta > MIN_GAIN else -1 if delta < -MIN_GAIN else 0
                previous = state['best']
                if observed['eligible'] and observed['mean_score'] > state['ratings'][previous]['mean_score'] + MIN_GAIN:
                    state['best'] = candidate
                self.update_branches(state, candidate)
                elapsed = prior_elapsed + max(0., time.monotonic() - started)
                row.update(observed, elapsed_seconds=elapsed)
                state['history'].append({'round': len(state['history']) + 1, 'trials': [row],
                                         'best': state['best'], 'branches': state['branches'][:]})
                state['search_elapsed_seconds'] = elapsed
                if state['best'] != previous:
                    state['last_best_change'] = len(state['history'])
                save(self.folder / 'state.json', state)
                self.progress('searching', completed_candidates=len(state['history']), best=state['best'],
                              active_branches=state['branches'], candidate_eligible=observed['eligible'],
                              search_elapsed_seconds=elapsed, session_minutes=minutes)
                print(f'{len(state["history"])}候補完了: 最良 {state["best"]} / {len(state["branches"])}枝', flush=True)
            return '候補数上限'
        except BudgetExpired:
            return '探索時間上限'
        finally:
            self.deadline = None
            state['search_elapsed_seconds'] = prior_elapsed + max(0., time.monotonic() - started)
            save(self.folder / 'state.json', state)

    def finish(self, state, reason):
        self.deadline = None
        # Selection is already complete. Held-out scores only audit it.
        recommended = state['best'] if state['ratings']['initial']['eligible'] else 'initial'
        midpoint = state['history'][len(state['history']) // 2]['best'] if state['history'] else 'initial'
        selected = list(dict.fromkeys(['initial', midpoint, recommended, *state['branches'][:2]]))
        audits = {c: self.score(c, state['knobs'][c], self.heldout) for c in selected}
        context = (self.spec, self.folder, self.exploration, self.heldout, self.condition, 'feature-search')
        exporter = Search(self.folder, context, None, self.info)
        finalists = []
        for candidate in selected:
            blend = exporter.export(candidate, state['knobs'][candidate])
            finalists.append({'id': candidate, 'knobs': state['knobs'][candidate], 'blend': str(blend),
                              'settings': str(blend.with_name('settings.json')),
                              'exploration': state['ratings'][candidate],
                              'heldout': rating(audits[candidate]),
                              'images': {name: str(self.folder / 'candidates' / candidate / name) for name in self.heldout}})
        summary = {'protocol': VERSION, 'model': self.model.id, 'model_revision': self.model.revision,
                   'condition': self.condition, 'stop_reason': reason, 'recommended': recommended,
                   'search_best': state['best'], 'midpoint': midpoint,
                   'rounds': len(state['history']), 'trial_count': len(state['history']),
                   'search_elapsed_seconds': state['search_elapsed_seconds'],
                   'last_best_change_round': state['last_best_change'],
                   'rounds_since_best_change': len(state['history']) - state['last_best_change'],
                   'exploration_views': self.exploration, 'heldout_views': self.heldout,
                   'heldout_used_for_selection': False, 'heldout_feature_scores': audits,
                   'finalists': finalists, 'strategy': self.info['strategy'],
                   'range_policy': 'all_exploration_images_in_training_bounds; invalid_baseline_retained',
                   'matches': [], 'run': self.info}
        save(self.folder / 'summary.json', summary)
        roles = [('初期', 'initial'), ('途中', midpoint), ('最終', recommended)]
        random.Random('feature-display:' + str(self.folder.resolve())).shuffle(roles)
        cards, mapping = [], []
        for label, (role, candidate) in zip('ABC', roles):
            photos = ''.join(f'<a href="{link(self.folder, p)}"><img src="{link(self.folder, p)}" alt="案{label}"></a>'
                             for _, _, p in self.frames(candidate, state['knobs'][candidate], self.heldout))
            cards.append(f'<section><h2>案{label}</h2>{photos}</section>')
            mapping.append(f'<li>案{label}：{role}（{escape(candidate)}）</li>')
        files = ''.join(f'<li>{escape(item["id"])}：<a href="{link(self.folder, Path(item["blend"]))}">Blender</a></li>' for item in finalists)
        html = '''<!doctype html><html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>光の探索結果</title><style>body{font:16px system-ui;background:#111820;color:#e5edf5;margin:24px}main{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px}img{width:100%;display:block;margin:12px 0}a{color:#a6d5ff}p{line-height:1.7}@media(max-width:700px){main{grid-template-columns:1fr}}</style>
<h1>同じ場所の光を見比べる</h1><p>対応表を見る前に、自然に感じる案を選んでください。画像は候補選びに使わなかった同じ地点・方向です。同じ設定が残った場合は同じ画像が並びます。</p>'''
        if not state['ratings']['initial']['eligible']:
            html += '<p>初期画像がモデルの学習範囲外だったため、照明の変更を保留しています。</p>'
        html += '<main>' + ''.join(cards) + '</main><details><summary>初期・途中・最終の対応と保存ファイルを見る</summary><ul>'
        html += ''.join(mapping) + '</ul><ul>' + files + '</ul><p>予測点の上昇は、人が感じるリアルさの向上を保証しません。</p></details>'
        (self.folder / 'index.html').write_text(html, encoding='utf-8')
        self.progress('completed', recommended=recommended, completed_candidates=len(state['history']))
        print('光の探索結果:', self.folder / 'index.html', flush=True)


def run_search(build=None, *, minutes=None, candidate_limit=None, seed=None, strategy='adaptive',
               output=None, resume=None, model_path=DEFAULT_MODEL, dry_run=False, progress=None,
               finish_only=False):
    minutes = DEFAULT_MINUTES if minutes is None else minutes
    if isinstance(minutes, bool) or not math.isfinite(minutes) or minutes <= 0:
        raise ValueError('探索時間は0より大きい分数を指定してください。')
    if candidate_limit is not None and (type(candidate_limit) is not int or candidate_limit < 1):
        raise ValueError('候補数の上限は1以上の整数で指定してください。')
    if strategy not in {'adaptive', 'random'}:
        raise ValueError('探索方法が不正です。')
    if finish_only and not resume:
        raise ValueError('--finish-onlyには--resumeを指定してください。')
    if output and resume:
        raise ValueError('再開時は--outputを指定せず、元の実行フォルダを使ってください。')
    source = Path(resume).resolve(strict=True) if resume else None
    previous = read(source / 'state.json') if source else None
    if source and build is None:
        build = read(source / 'run.json')['build_dir']
    build = Path(build).resolve(strict=True) if build else latest_ready_build()
    context = search_context(build)
    model = BrightnessModel(model_path)
    seed = previous['identity']['seed'] if seed is None and previous else 42 if seed is None else seed
    if type(seed) is not int:
        raise ValueError('乱数は整数で指定してください。')
    code = Path(__file__).parent
    implementation = [Path(__file__), code / 'brightness_model.py', code / 'lighting_feature_trial.py',
                      code / 'lighting_search.py', code / 'lighting_search_blender.py', code / 'lighting_optimizer.py',
                      code / 'lighting_population.py', code / 'roads/walk_panorama.py']
    identity = {'protocol': VERSION, 'input': context[-1], 'model': model.revision, 'seed': seed,
                'strategy': strategy, 'controls': RANGES, 'min_gain': MIN_GAIN,
                'exploration_views': context[2], 'heldout_views': context[3], 'capture': context[0]['capture'],
                'implementation': {p.name: sha256(p.read_bytes()).hexdigest() for p in implementation}}
    # Round-trip tuples so on-disk identities compare exactly after restart.
    identity = json.loads(json.dumps(identity))
    if previous and previous['identity'] != identity:
        raise ValueError('再開元の世界・モデル・撮影・乱数・探索方法・実装が一致しません。')
    if previous and candidate_limit is not None and candidate_limit < len(previous['history']):
        raise ValueError('候補数上限は完了済みの累計数以上を指定してください。')
    details = {'build_dir': str(build), 'model': model.id, 'model_revision': model.revision,
               'minutes': minutes, 'candidate_limit': candidate_limit, 'strategy': strategy,
               'varying_controls': CONTROLS, 'exploration_views': context[2], 'heldout_views': context[3],
               'condition': context[4], 'api_required': False, 'training_started': False,
               'render_started': False, 'resume_from': str(source) if source else None}
    if dry_run:
        print(json.dumps(details, ensure_ascii=False, indent=2))
        return details
    folder = source or allocate_run(Path(output).resolve() if output else build / 'lighting_features', model.id)
    with run_lock(folder):
        if source:
            # Lock before using the actual checkpoint; another process may have advanced it.
            state = read(folder / 'state.json')
            if state['identity'] != identity:
                raise ValueError('再開元が変更されました。')
            info = read(folder / 'run.json')
        else:
            state = {'identity': identity, 'knobs': {'initial': baseline_knobs(context[0]['capture'])},
                     'ratings': {}, 'best': 'initial', 'branches': ['initial'], 'history': [],
                     'last_best_change': 0, 'search_elapsed_seconds': 0.}
            info = {'name': folder.name, 'model': model.id, 'model_revision': model.revision,
                    'created_at': datetime.now(ZoneInfo('Asia/Tokyo')).isoformat(timespec='seconds'),
                    'build_dir': str(build), 'strategy': strategy, 'sessions': []}
        info['sessions'].append({'started_at': datetime.now(ZoneInfo('Asia/Tokyo')).isoformat(timespec='seconds'),
                                 'minutes': minutes, 'candidate_limit': candidate_limit, 'finish_only': finish_only})
        info.update(phase='running', minutes=minutes)
        save(folder / 'run.json', info)
        save(folder / 'state.json', state)
        print('対象の街:', build, '\n今回の保存先:', folder, flush=True)
        engine = FeatureSearch(folder, context, model, info)
        try:
            engine.prepare(state)
            if progress:
                progress('searching')
            reason = '保存済み探索の最終出力' if finish_only else engine.explore(state, minutes, candidate_limit, seed, strategy)
            if 'initial' not in state['ratings']:
                state['ratings']['initial'] = rating(engine.score('initial', state['knobs']['initial'], context[2]))
                save(folder / 'state.json', state)
            if progress:
                progress('finalizing')
            engine.finish(state, reason)
        except BaseException as error:
            save(folder / 'run.json', info | {'phase': 'interrupted', 'error_type': type(error).__name__})
            raise
        save(folder / 'run.json', info | {'phase': 'completed'})
    return folder


def main(argv=None):
    parser = argparse.ArgumentParser(description='PC内の明るさ特徴量モデルで光を探索。既定30分。API不要。')
    parser.add_argument('build_dir', nargs='?', type=Path)
    parser.add_argument('--minutes', type=float, default=DEFAULT_MINUTES)
    parser.add_argument('--candidates', type=int, help='累計の新候補数上限。ランダム探索との同数比較にも使用')
    parser.add_argument('--strategy', choices=('adaptive', 'random'), default='adaptive')
    parser.add_argument('--seed', type=int)
    parser.add_argument('--feature-model', type=Path, default=DEFAULT_MODEL)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--finish-only', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args(argv)
    try:
        return run_search(args.build_dir, minutes=args.minutes, candidate_limit=args.candidates, seed=args.seed,
                          strategy=args.strategy, output=args.output, resume=args.resume,
                          model_path=args.feature_model, dry_run=args.dry_run, finish_only=args.finish_only)
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        parser.exit(1, f'停止: {error}\n')


if __name__ == '__main__':
    main()
