"""Portable three-stage world sets and persistent, blinded before/after trials.

No network, model inference or generation is performed by this module.
The participant UI uses public_state only; method names stay in research files.
"""
from __future__ import annotations

import csv
from datetime import datetime
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import uuid

from streetlab.paths import ROOT, CODE_DIR
from streetlab.production_studio import read, save

SETS = ROOT / 'outputs' / 'evaluation'
CONDITIONS = {'marble': 'Atlasから取得した世界', 'before': 'ループ前（太陽・空の初期設定後）',
              'after': 'ループ後（採用された照明）'}
CHOICES = {'A', 'B', 'tie'}


def stamp():
    return datetime.now().astimezone().isoformat(timespec='milliseconds')


def file_hash(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def folder_name(name):
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', '_', str(name)).strip()[:80].rstrip('. ')
    if not name:
        name = '世界'
    if name.split('.')[0].upper() in {'CON', 'PRN', 'AUX', 'NUL', *(f'COM{i}' for i in range(1, 10)),
                                     *(f'LPT{i}' for i in range(1, 10))}:
        name = '_' + name
    return name


def local_file(folder, relative):
    if not isinstance(relative, str) or not relative or Path(relative).is_absolute():
        raise ValueError('評価フォルダ内のファイル指定が不正です。')
    root = Path(folder).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError('評価に必要な世界ファイルが見つかりません。フォルダ全体を移してください。')
    return path


def load_set(folder):
    folder = Path(folder).resolve()
    manifest = read(folder / 'evaluation.json')
    if manifest.get('schema') != 'prague/world-evaluation/v1':
        raise ValueError('評価用の世界フォルダを選んでください。')
    for condition in CONDITIONS:
        row = manifest['worlds'][condition]
        path = local_file(folder, row['file'])
        if path.suffix.lower() != ('.glb' if condition == 'marble' else '.blend'):
            raise ValueError('評価用の世界ファイルの形式を確認してください。')
    return manifest


def optional_json(path):
    try:
        value = read(path)
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def measured_number(value):
    return float(value) if (isinstance(value, (int, float)) and not isinstance(value, bool)
                           and math.isfinite(value) and value >= 0) else None


def readable_time(value):
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            return datetime.fromtimestamp(value).astimezone().isoformat(timespec='seconds')
        except (ValueError, OverflowError, OSError):
            return '記録なし'
    if isinstance(value, str) and value:
        try:
            return datetime.fromisoformat(value.replace('Z', '+00:00')).astimezone().isoformat(timespec='seconds')
        except ValueError:
            pass
    return '記録なし'


def write_assignment_index(folder):
    """A readable researcher-only index; assignment.json remains authoritative."""
    folder = Path(folder)
    manifest = load_set(folder)
    lines = ['研究者用：参加者には見せないでください', f'世界：{manifest["world_name"]}',
             'A/Bは参加者ごとに異なります。同じ参加者IDで再開しても対応は変わりません。', '']
    count = 0
    for path in sorted((folder / 'participants').glob('*/assignment.json')):
        trial = optional_json(path)
        mapping = trial.get('mapping', {})
        if (trial.get('set_id') != manifest['id'] or set(mapping) != {'A', 'B'} or
                sorted(mapping.values()) != ['after', 'before']):
            lines.extend([f'参加者フォルダ：{path.parent.name}', '割り当て記録を確認できません。個別の原本を確認してください。', ''])
            continue
        count += 1
        lines.extend([f'参加者ID：{trial["participant"]}', f'試行ID：{trial["id"]}',
                      f'登録日時：{trial["created_at"]}', f'表示方式：{trial["mode"]}',
                      *[f'{label} = {CONDITIONS[condition]} ({manifest["worlds"][condition]["file"]})'
                        for label, condition in mapping.items()],
                      f'個別の対応表：participants/{path.parent.name}/対応表.txt', ''])
    if not count:
        lines.append('まだ評価参加者の登録はありません。評価を始めると自動で追記されます。')
    temporary = folder / ('A_B対応一覧.' + uuid.uuid4().hex + '.tmp')
    temporary.write_text('\n'.join(lines) + '\n', encoding='utf-8-sig')
    temporary.replace(folder / 'A_B対応一覧.txt')


def write_creation_record(target, build, final_blend, session):
    """Summarize allowlisted settings/timing, never raw logs, credentials or API bodies."""
    build, target, final_blend = Path(build), Path(target), Path(final_blend)
    search = next((parent for parent in final_blend.parents
                   if (parent / 'summary.json').is_file()), None)
    timing = optional_json(search / 'studio_timing.json') if search else {}
    run = optional_json(search / 'run.json') if search else {}
    summary = optional_json(search / 'summary.json') if search else {}
    state = optional_json(search / 'state.json') if search else {}
    budget = optional_json(build / 'sky_budget.json')
    preparation_budget=optional_json(build/'preparation_budget.json')
    preparation_summary=optional_json(build/'preparation_summary.json')
    settings = session.get('settings', {})
    production = session.get('production') or {}
    conditions = session.get('conditions', {})
    before_export = production.get('durations') or {}
    loop_seconds = measured_number(timing.get('loop_seconds'))
    loop_basis = 'monotonic_timer' if loop_seconds is not None else None
    if loop_seconds is None:
        loop_seconds = measured_number(before_export.get('lighting'))
        if loop_seconds is not None:
            loop_basis = 'worker_phase_timer'
    history = state.get('history')
    record = {'schema': 'prague/creation-record/v1',
        'world_name': settings.get('world_name') or settings.get('name') or '世界',
        'session_id': session.get('id'), 'record_saved_at': stamp(),
        'session_created_at': readable_time(session.get('created_at')),
        'generation_started_at': readable_time(production.get('started_at')),
        'lighting_started_at': readable_time(timing.get('started_at') or run.get('created_at')),
        'lighting_completed_at': readable_time(timing.get('completed_at')),
        'requested_loop_minutes': measured_number(settings.get('minutes', run.get('minutes'))),
        'actual_loop_seconds': loop_seconds, 'actual_loop_measurement': loop_basis,
        'lighting_total_seconds': measured_number(timing.get('total_seconds')),
        'requested_sky_minutes': measured_number(settings.get('sky_minutes', budget.get('limit_minutes'))) if not preparation_budget else None,
        'actual_sky_seconds': measured_number(budget.get('elapsed_seconds')),
        'sky_status': budget.get('status'),
        'requested_preparation_minutes':measured_number(preparation_budget.get('limit_minutes')),
        'actual_preparation_seconds':measured_number(preparation_budget.get('total_elapsed_seconds',preparation_budget.get('elapsed_seconds'))),
        'preparation_status':preparation_budget.get('status'),
        'preparation_limited_steps':[step for step in preparation_summary.get('limited_steps',[]) if step in {'cleanup','inventory','roads'}],
        'preparation_fallback_capture':preparation_summary.get('fallback_capture'),
        'preparation_inventory_missing':preparation_summary.get('inventory_missing'),
        'preparation_sky_baseline_only':preparation_summary.get('sky_baseline_only'),
        'manual_preparation_skip':preparation_summary.get('manual_preparation_skip',False),
        'road_vlm_unverified_views':[value for value in preparation_summary.get('road_vlm_unverified_views',[])
                                     if isinstance(value,str) and re.fullmatch(r'round_\d+/v\d+',value)],
        'artificial_lighting_skipped':bool(run.get('preparation_caveats',{}).get('artificial_lighting_skipped')),
        'artificial_lighting_skip_reason':run.get('preparation_caveats',{}).get('artificial_lighting_skip_reason') if run.get('preparation_caveats',{}).get('artificial_lighting_skip_reason') in {'inventory_incomplete','no_confirmed_anchors'} else None,
        'lighting_model': settings.get('lighting_model') or run.get('model') or state.get('identity', {}).get('model'),
        'completed_rounds': len(history) if isinstance(history, list) else None,
        'recommended_candidate': summary.get('recommended'), 'stop_reason': summary.get('stop_reason'),
        'conditions': {k: conditions.get(k) for k in ('world_description', 'season', 'time_of_day', 'local_datetime')},
        'phase_seconds': {k: measured_number(v) for k, v in before_export.items()
                          if k in {'extracting', 'lighting_check', 'location', 'weather', 'atmosphere', 'world',
                                   'mesh', 'cleanup', 'inventory', 'roads', 'initializing', 'lighting_prepare',
                                   'lighting', 'finalizing'}},
        'note': '実測時間は記録のある値だけを保存します。探索の準備・最終比較・保存は、指定したループ時間に含みません。'}
    save(target / '制作記録.json', record)
    def display(value):
        return str(value) if value is not None and value != '' else '記録なし'
    def minutes(value):
        return f'{value:g} 分' if value is not None else '記録なし'
    def elapsed(value):
        return f'{value / 60:.2f} 分（{value:.1f} 秒）' if value is not None else '記録なし'
    lines = [f'世界：{record["world_name"]}', f'制作ID：{display(record["session_id"])}',
        f'記録保存日時：{record["record_saved_at"]}', '',
        '【本人が指定した設定】',
        f'照明ループの指定時間：{minutes(record["requested_loop_minutes"])}',
        (f'準備全体の時間上限：{minutes(record["requested_preparation_minutes"])}' if preparation_budget else
         f'空の処理時間上限：{minutes(record["requested_sky_minutes"])}'),
        f'照明評価モデル：{display(record["lighting_model"])}', '',
        '【実行結果】',
        f'照明ループの実測時間：{elapsed(record["actual_loop_seconds"])}',
        f'照明処理全体の実測時間（準備・最終比較・保存を含む）：{elapsed(record["lighting_total_seconds"])}',
        f'空の処理の実測時間：{elapsed(record["actual_sky_seconds"])}',
        f'準備全体の実測時間（保存・初期撮影を含む）：{elapsed(record["actual_preparation_seconds"])}',
        '準備で省略した追加処理：'+('、'.join({'cleanup':'空の細部確認','inventory':'窓・街灯の追加検出','roads':'道路の追加探索'}[s] for s in record['preparation_limited_steps']) or 'なし／記録なし'),
        '代替の撮影位置：'+('同じ床確認済み地点の4方向（道路の複数地点ではない）' if record['preparation_fallback_capture'] else 'なし／記録なし'),
        '空の処理：'+('時間不足のため元の形状を保持した基準世界を使用。空の除去は未確認。' if record['preparation_sky_baseline_only'] else '基準世界のみへの代替なし／記録なし'),
        '人工照明の配置調整：'+('省略（窓・灯具の検出未完了／確定した配置なし）' if record['artificial_lighting_skipped'] else '省略の記録なし'),
        '道路AIの通路情報が未確認の視点：'+('、'.join(record['road_vlm_unverified_views']) or 'なし／記録なし'),
        f'完了したループの周回数：{display(record["completed_rounds"])}',
        f'終了理由：{display(record["stop_reason"])}',
        f'採用された候補：{display(record["recommended_candidate"])}', '',
        '【日時】',
        f'制作の受付日時：{record["session_created_at"]}',
        f'生成処理の開始日時：{record["generation_started_at"]}',
        f'照明処理の開始日時：{record["lighting_started_at"]}',
        f'照明処理の完了日時：{record["lighting_completed_at"]}', '',
        '【希望した世界】',
        f'世界の内容：{display(record["conditions"]["world_description"])}',
        f'季節：{display(record["conditions"]["season"])}',
        f'時間帯：{display(record["conditions"]["time_of_day"])}', '',
        '【保存した世界】', '01_atlas.glb：Atlasの元データ',
        '02_before.blend：ループ前', '03_after.blend：ループ後', '',
        record['note'], '以前のデータで計測値が残っていない項目は「記録なし」です。',
        'A/Bの対応は A_B対応一覧.txt と participants/参加者ID/対応表.txt にあります。',
        'APIキーはこの記録に保存しません。']
    temporary = target / ('制作記録.' + uuid.uuid4().hex + '.tmp')
    temporary.write_text('\n'.join(lines) + '\n', encoding='utf-8-sig')
    temporary.replace(target / '制作記録.txt')
    write_assignment_index(target)
    return record


def export_set(build, final_blend, session, *, root=None, notify=None, capture_result=None):
    """Copy original GLB; pack initial/final scenes without touching source data."""
    from streetlab.quest_runtime import blender_environment
    from streetlab.blender_vr_quality import MAX_TEXTURE_EDGE,PROFILE_NAME
    from streetlab.sky_cleanup import find_blender

    build = Path(build)
    result = capture_result if capture_result is not None else read(build / 'result.json')
    config = read(build / 'build.json')['config']
    sources = {'marble': Path(config['world_dir']) / 'street_textured.glb',
               'before': Path(result['initial_blend']), 'after': Path(final_blend)}
    for path in sources.values():
        if not path.is_file():
            raise ValueError('評価用の元データが見つかりません。世界の処理記録を確認してください。')
    hashes = {key: file_hash(path) for key, path in sources.items()}
    root = Path(root) if root is not None else SETS
    root.mkdir(parents=True, exist_ok=True)
    name = session['settings'].get('world_name') or session['settings'].get('name') or '世界'
    identifier = session['id']
    # A retry uses its own completed set; another person's same-name world is never overwritten.
    for candidate in [root / folder_name(name), *(p for p in root.iterdir()
                                                if p.name.startswith(folder_name(name) + '_'))]:
        if (candidate / 'evaluation.json').is_file():
            previous = load_set(candidate)
            profile=previous.get('display_profile') or {}
            if (previous.get('session_id') == identifier and previous.get('source_hashes') == hashes
                    and profile.get('maximum_texture_edge')==MAX_TEXTURE_EDGE
                    and profile.get('profile')==PROFILE_NAME):
                write_creation_record(candidate, build, final_blend, session)
                return candidate
    target = root / folder_name(name)
    if target.exists():
        target = root / (folder_name(name) + '_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    target.mkdir()
    if notify:
        notify('評価用フォルダへ、Atlasの元データとループ前・後の世界を保存しています。')
    # The manifest is written last; incomplete folders cannot be used as finished studies.
    shutil.copyfile(sources['marble'], target / '01_atlas.glb')
    request = {'before': str(sources['before'].resolve()), 'after': str(sources['after'].resolve()),
               'output': str(target.resolve()), 'camera': None}
    camera_file = Path(result.get('camera_plan_file') or build / 'camera.json')
    if camera_file.is_file():
        request['camera'] = read(camera_file)['matrix_world']
    save(target / 'pack-request.json', request)
    with (target / 'pack.log').open('w', encoding='utf-8') as log:
        completed = subprocess.run([str(find_blender()), '--background', '--factory-startup',
            '--disable-autoexec', '--python-exit-code', '1', '--python', str(CODE_DIR / 'evaluation_pack_blender.py'),
            '--', str(target / 'pack-request.json')], stdout=log, stderr=subprocess.STDOUT,
            env=blender_environment(os.environ), timeout=600,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
    if completed.returncode:
        raise RuntimeError('評価用の世界を保存できませんでした。評価フォルダのpack.logを確認してください。')
    packed = read(target / 'packed.json')
    worlds = {'marble': {'file': '01_atlas.glb', 'sha256': hashes['marble']}}
    for condition, filename in [('before', '02_before.blend'), ('after', '03_after.blend')]:
        path = target / filename
        if not path.is_file() or not packed[condition]['packed_images']:
            raise RuntimeError('評価用のテクスチャ保存が完了していません。')
        worlds[condition] = {'file': filename, 'sha256': file_hash(path), 'scene': packed[condition]['scene']}
    if any(file_hash(path) != hashes[key] for key, path in sources.items()):
        raise RuntimeError('保存中に元の世界が変更されました。処理を停止して再保存してください。')
    manifest = {'schema': 'prague/world-evaluation/v1', 'id': str(uuid.uuid4()), 'world_name': name,
        'provider': 'atlas', 'created_at': stamp(), 'session_id': identifier, 'source_hashes': hashes, 'worlds': worlds,
        'pair': ['before', 'after'], 'display_profile': packed['profile'], 'camera': packed['camera'],
        'conditions': {k: session.get('conditions', {}).get(k) for k in
                       ('world_description', 'season', 'time_of_day', 'local_datetime')},
        'note': 'Atlasは元GLB。比較用の前後2世界は同じ視点・Eevee表示品質。元の研究データは変更しません。'}
    save(target / 'evaluation.json', manifest)
    (target / '研究者向け.txt').write_text(
        f'世界：{name}\n作成：{manifest["created_at"]}\n\n'
        '01_atlas.glb：Atlasから取得した元データ（そのまま保存）\n'
        '02_before.blend：ループ前（太陽・空の初期設定後）\n'
        '03_after.blend：ループ後（最終的に採用された世界）\n\n'
        '標準のA/B比較はループ前とループ後です。\n'
        '参加者ごとの対応は participants/参加者ID/対応表.txt に保存します。\n'
        '回答は participants/参加者ID/response.json と answers.csv に保存します。\n'
        '同じ参加者IDで再開すると、割り当てと回答を引き継ぎます。\n'
        '別の参加者には別IDを使ってください。方法名や対応表を参加者に見せないでください。\n'
        'answers.csvは回答ファイルから再作成できます。フォルダ全体を保管してください。\n', encoding='utf-8-sig')
    (target / 'pack-request.json').unlink()  # remove machine-specific source paths
    provenance = Path(config['world_dir']) / 'atlas_provenance.json'
    if provenance.is_file():
        shutil.copy2(provenance, target / 'atlas_provenance.json')
    write_creation_record(target, build, final_blend, session)
    return target


def new_participant():
    return 'P' + datetime.now().strftime('%Y%m%d_%H%M%S') + '_' + secrets.token_hex(2)


def rebuild_csv(folder):
    columns = ['set_id', 'world_name', 'participant', 'saved_at', 'mode', 'A_condition', 'B_condition',
               'naturalness', 'naturalness_condition', 'wish', 'wish_condition', 'comment']
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=columns)
    writer.writeheader()
    for file in sorted((Path(folder) / 'participants').glob('*/response.json')):
        row = read(file)
        writer.writerow({key: row.get(key, '') for key in columns})
    temporary = Path(folder) / ('answers.' + uuid.uuid4().hex + '.tmp')
    temporary.write_text(stream.getvalue(), encoding='utf-8-sig', newline='')
    try:
        temporary.replace(Path(folder) / 'answers.csv')
    except OSError:
        temporary.unlink(missing_ok=True)
        raise


class Trial:
    def __init__(self, folder, participant, mode='vr'):
        if not re.fullmatch(r'[A-Za-z0-9_-]{1,80}', participant or ''):
            raise ValueError('参加者IDは半角英数字・ハイフン・下線で入力してください。')
        if mode not in {'vr', 'desktop'}:
            raise ValueError('PCまたはQuestを選んでください。')
        self.folder = Path(folder).resolve()
        self.manifest = load_set(self.folder)
        self.directory = self.folder / 'participants' / participant
        path = self.directory / 'assignment.json'
        if path.is_file():
            value = read(path)
            if (value.get('set_id') != self.manifest['id'] or value.get('participant') != participant or
                    set(value.get('mapping', {})) != {'A', 'B'} or
                    sorted(value.get('mapping', {}).values()) != ['after', 'before']):
                raise ValueError('参加者の割り当て記録が一致しません。別の参加者IDを使ってください。')
            if value['mode'] != mode:
                raise ValueError('同じ参加者の評価は前回と同じ表示方式で再開してください。')
        else:
            order = ['before', 'after']
            # Randomize independently for every participant/world. Never regenerate on resume.
            if secrets.randbelow(2):
                order.reverse()
            value = {'schema': 'prague/ab-trial/v1', 'id': str(uuid.uuid4()),
                'set_id': self.manifest['id'], 'participant': participant, 'created_at': stamp(),
                'mode': mode, 'mapping': dict(zip(('A', 'B'), order)), 'views': []}
            save(path, value)
        self.value = value
        mapping = value['mapping']
        (self.directory / '対応表.txt').write_text(
            f'研究者用：参加者には見せないでください\n世界：{self.manifest["world_name"]}\n'
            f'参加者ID：{participant}\n試行ID：{value["id"]}\n表示方式：{mode}\n'
            + ''.join(f'{label} = {CONDITIONS[condition]} ({self.manifest["worlds"][condition]["file"]})\n'
                      for label, condition in mapping.items()), encoding='utf-8-sig')
        write_assignment_index(self.folder)

    def public_state(self):
        response = read(self.directory / 'response.json') if (self.directory / 'response.json').is_file() else {}
        return {'participant': self.value['participant'], 'mode': self.value['mode'],
                'viewed': sorted({row['label'] for row in self.value['views']}),
                'answered': bool(response), 'naturalness': response.get('naturalness', ''),
                'wish': response.get('wish', ''), 'comment': response.get('comment', '')}

    def source(self, label):
        if label not in {'A', 'B'}:
            raise ValueError('AまたはBを選んでください。')
        return self.condition_source(self.value['mapping'][label])

    def condition_source(self, condition):
        row = self.manifest['worlds'][condition]
        path = local_file(self.folder, row['file'])
        if file_hash(path) != row['sha256']:
            raise ValueError('世界のファイルが保存時から変更されています。元の評価フォルダを使ってください。')
        return path, row['scene']

    def viewed(self, label, request_id, settings=None):
        if label not in {'A', 'B'} or not isinstance(request_id, str):
            raise ValueError('表示の確認情報が不正です。')
        if not any(row['request_id'] == request_id for row in self.value['views']):
            self.value['views'].append({'label': label, 'request_id': request_id, 'shown_at': stamp(),
                                        'display_settings': settings or {}})
            save(self.directory / 'assignment.json', self.value)

    def answer(self, naturalness, wish, comment=''):
        if set(self.public_state()['viewed']) != {'A', 'B'}:
            raise ValueError('AとBの両方を表示してから回答してください。')
        if naturalness not in CHOICES or wish not in CHOICES:
            raise ValueError('2つの質問にA・B・同程度のいずれかで回答してください。')
        if not isinstance(comment, str) or len(comment) > 4000:
            raise ValueError('コメントは4000文字以内で入力してください。')
        mapping = self.value['mapping']
        result = {'schema': 'prague/ab-answer/v1', 'trial_id': self.value['id'],
            'set_id': self.manifest['id'], 'world_name': self.manifest['world_name'],
            'participant': self.value['participant'], 'saved_at': stamp(), 'mode': self.value['mode'],
            'A_condition': mapping['A'], 'B_condition': mapping['B'],
            'naturalness': naturalness, 'naturalness_condition': mapping.get(naturalness, 'tie'),
            'wish': wish, 'wish_condition': mapping.get(wish, 'tie'), 'comment': comment,
            'views': list(self.value['views'])}
        save(self.directory / 'response.json', result)
        try:
            rebuild_csv(self.folder)
        except OSError:
            return '回答を保存しました。answers.csvが使用中のため一覧を更新できません。Excelなどで閉じて、もう一度保存してください。'
        return '回答を保存しました。'


class EvaluationViewer:
    """One Blender process for anonymous comparisons and the subsequent preview."""
    def __init__(self):
        self.process = None
        self.trial = None
        self.request_id = None
        self.closing = False

    @property
    def running(self):
        return self.process is not None and self.process.poll() is None

    def show(self, trial, label):
        self.display(trial, label, trial.source(label))

    def show_final(self, trial):
        if set(trial.public_state()['viewed']) != {'A', 'B'}:
            raise ValueError('AとBの両方を表示してから、ループ後の世界に進んでください。')
        self.display(trial, 'ループ後の世界', trial.condition_source('after'))

    def display(self, trial, label, source_and_scene):
        if self.running and self.closing:
            raise ValueError('表示の終了を待ってから、もう一度選んでください。')
        if self.running and self.trial.directory != trial.directory:
            raise ValueError('前の評価の表示を閉じてから、次の参加者へ進んでください。')
        source, scene = source_and_scene
        request_id = str(uuid.uuid4())
        request = {'id': request_id, 'label': label, 'world': str(source), 'scene': scene}
        self.trial = trial
        save(trial.directory / 'display-command.json', request)
        self.request_id = request_id
        save(trial.directory / 'display-status.json', {'status': 'loading', 'id': request_id,
                                                      'label': label, 'message': label + 'を読み込んでいます…'})
        if not self.running:
            self.closing = False
            from streetlab.sky_cleanup import find_blender
            from streetlab.quest_runtime import blender_environment
            command = [str(find_blender()), '--factory-startup', '--disable-autoexec', '--python-exit-code', '1']
            if trial.value['mode'] == 'vr':
                command += ['--gpu-backend', 'opengl']
            command += ['--python', str(CODE_DIR / 'evaluation_viewer_blender.py'), '--',
                        '--trial', str(trial.directory), '--mode', trial.value['mode']]
            with (trial.directory / 'viewer.log').open('a', encoding='utf-8') as log:
                self.process = subprocess.Popen(command, cwd=ROOT, env=blender_environment(os.environ),
                    stdout=log, stderr=subprocess.STDOUT,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)

    def state(self):
        if self.trial is None:
            return {'status': 'idle', 'message': ''}
        try:
            state = read(self.trial.directory / 'display-status.json')
        except (ValueError, OSError):
            state = {'status': 'loading', 'message': '世界を読み込んでいます…'}
        if not self.running:
            if state.get('status') == 'error':
                return state
            return {'status': 'closed', 'message': '表示を閉じました。A・Bを選ぶと再び表示できます。'}
        if self.closing:
            return {'status': 'closing', 'message': '表示を終了しています…'}
        if (state.get('id') == self.request_id and state.get('status') == 'running'
                and state.get('label') in {'A', 'B'}):
            self.trial.viewed(state['label'], self.request_id, state.get('display_settings'))
        return state

    def close(self):
        if self.running:
            self.closing = True
            save(self.trial.directory / 'display-command.json', {'id': str(uuid.uuid4()), 'action': 'close'})

