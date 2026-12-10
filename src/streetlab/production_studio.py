"""Local Windows production UI. Demo is offline; paid generation is opt-in.

The browser never talks to Atlas directly. Live jobs run the existing
conversation/build/search pipeline in an isolated Python process.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import secrets
import signal
import statistics
import subprocess
import sys
import threading
import time
from urllib.parse import urlsplit
import uuid
import webbrowser

from streetlab.paths import ROOT, CODE_DIR
from streetlab.pipeline_errors import PipelineError, error_details

ASSETS = CODE_DIR / 'studio'
SESSIONS = ROOT / 'outputs' / 'studio' / 'sessions'
BUSY = {'preparing', 'generating'}
PHASES = [
    ('extracting', '世界の内容を整理', 50),
    ('lighting_check', '照明評価モデルを確認', 20),
    ('location', '照明の基準地点と日時を確認', 20),
    ('weather', '天気データを取得', 60),
    ('atmosphere', '大気データを取得・待機', 300),
    ('world', 'Atlasで世界を生成', 240),
    ('mesh', '3Dデータを準備', 360),
    ('cleanup', '空と街並みを整える', 900),
    ('inventory', '窓・街灯を見つける', 300),
    ('roads', '道と視点を準備', 600),
    ('initializing', '光と空の初期設定', 300),
    ('lighting_prepare', '照明の比較を準備', 60),
    ('lighting', '照明をくり返し調整', 1800),
    ('finalizing', '最終比較・世界を保存', 300),
    ('evaluation_export', '評価用の世界を保存', 60),
]
LABELS = {name: label for name, label, _ in PHASES}
BUILD_PHASES = {name: name for name in ('location', 'weather', 'atmosphere', 'world', 'mesh', 'cleanup', 'initializing')}
BUILD_PHASES.update(sky_line_detection_and_cleanup='cleanup', detecting_windows_and_fixtures='inventory',
                    road_recognition_and_camera_planning='roads', roads_complete='roads',
                    initializing_and_rendering='initializing')
MISSING = {'world_description': '世界の様子', 'season': '季節', 'time_of_day': '時間帯', 'place': '指定した場所の確認'}
INTRO = 'どんな世界に行ってみたいですか？ 見てみたい景色や雰囲気を、自由に教えてください。'
CHAT_SYSTEM = '''あなたは世界制作の日本語の対話担当です。短く自然に会話してください。
必須条件は「世界の様子」「季節」「時間帯」の3つだけです。
国名・実在する都市名は必須ではなく、地名を埋めるための質問はしないでください。
架空の世界も受け入れ、まずどんな景色や雰囲気を望むかを尋ねてください。
「aaaa」など希望が分からない入力には、地名を要求せず世界のイメージを聞き直してください。
利用者の最新の訂正を優先し、不足している条件を一度に一つだけ尋ねてください。
選択肢を提案できますが、利用者が選ぶまで条件として決めないでください。
条件が揃えば内容を短く確認し、「条件を確認する」ボタンへ案内してください。
API、個人情報、内部設定は尋ねず、世界が生成済みだとは言わないでください。'''


def conversation_prompt():
    path = ROOT / 'config/studio_chat_prompt.txt'
    text = path.read_text(encoding='utf-8-sig').strip() if path.is_file() else ''
    return text or CHAT_SYSTEM


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def save(path, value):
    from streetlab.atomic_json import save_json
    save_json(path,value,allow_nan=False,newline=True)


def now():
    return time.time()


def activity_state(directory, state):
    """Read progress, including older workers, without exposing raw provider logs."""
    result = {}
    activity = list(state.get('activity', []))[-100:]
    build_file = Path(state.get('build_dir') or directory) / 'build.json'
    if state.get('status') in BUSY and build_file.is_file():
        try:
            phase = BUILD_PHASES.get(read(build_file).get('status'))
            if phase:
                result['phase'] = phase
        except (OSError, ValueError):
            pass
    phase = result.get('phase', state.get('phase'))
    log = directory / 'pipeline.log'
    if log.is_file():
        try:
            with log.open('rb') as handle:
                handle.seek(0, 2)
                end = handle.tell()
                start = max(state.get('pipeline_log_offset', 0), end - 32768)
                handle.seek(start)
                lines = handle.read(32768).decode('utf-8', errors='replace').splitlines()
            # Old workers had no structured events. Only exact known lines are shown.
            if not activity:
                for line in lines:
                    if line in BUILD_PHASES:
                        message = LABELS[BUILD_PHASES[line]]
                        if not activity or activity[-1]['message'] != message:
                            activity.append({'time': None, 'message': message})
            if phase == 'atmosphere' and any(re.fullmatch(r'EAC4: [0-9T:+.Z-]+（処理待ち・ダウンロード）', line) for line in lines):
                activity.append({'time': None, 'message': '外部の大気データサービス（EAC4）の処理・ダウンロードを待っています。'})
            if phase == 'atmosphere' and any(line.startswith('EAC4: ') and 'HPCで' in line for line in lines):
                activity.append({'time': None, 'message': 'EAC4が時間内に返らないため、HPCで大気の値を推定しています。'})
        except OSError:
            pass
    if not activity and phase in LABELS:
        activity = [{'time': state.get('phase_started_at'), 'message': LABELS[phase]}]
    result['activity'] = activity[-100:]
    try:
        from streetlab.studio_logs import progress_details
        details = progress_details(directory, {**state, **result})
        if details['records']:
            result['activity'] = [*activity[-20:], {'time': None, 'message': '── 詳細な処理ログ ──'},
                                  *({'time': None, 'message': text} for text in details['records'][-100:])]
        result['cleanup_detail'] = details['cleanup_summary']
        result['log_updated_at'] = details['updated_at']
    except (OSError, ValueError, KeyError):
        pass
    return result


def guided_conditions(messages):
    """Offline demonstration only. Live generation always uses HPC extraction."""
    users = [m['content'] for m in messages if m['role'] == 'user']
    description = next((text for text in users if text.strip() and not re.fullmatch(r'(.)\1{2,}', text.strip())), None)
    result = {'world_description': description, 'season': None, 'time_of_day': None}
    for text in users:
        for field, choices in (
            ('season', [('春', 'spring'), ('夏', 'summer'), ('秋', 'autumn'), ('冬', 'winter')]),
            ('time_of_day', [('明け方', 'dawn'), ('早朝', 'early_morning'), ('朝', 'morning'),
                             ('正午|昼', 'noon'), ('午後', 'afternoon'), ('夕方|夕暮れ', 'evening'),
                             ('深夜', 'midnight'), ('夜', 'night')]),
        ):
            matches = []
            # Longer terms must win over contained terms (深夜 vs 夜, 早朝 vs 朝).
            for pattern, value in choices:
                matches.extend((m.start(), len(m.group()), value) for m in re.finditer(pattern, text))
            if matches:
                # Prefer a longer overlapping phrase, then the latest separate mention.
                selected = max(matches, key=lambda x: (x[0] + x[1], x[1]))
                result[field] = selected[2]
    return result


def chat_reply(messages, mode):
    if mode == 'hpc':
        from openai import OpenAI
        from streetlab.conversation import _complete, DEFAULT_MODEL
        from streetlab.sky_cleanup import hpc_settings
        key, base, model = hpc_settings(model=DEFAULT_MODEL)
        with OpenAI(api_key=key, base_url=base, timeout=120, max_retries=0,
                    default_headers={'User-Agent': 'curl/8.5.0'}) as client:
            return _complete(client, model, [{'role': 'system', 'content': conversation_prompt()}, *messages])
    conditions = guided_conditions(messages)
    if not conditions['world_description']:
        return 'どんな景色を見てみたいですか？ 建物や自然、雰囲気など、思い浮かぶものを自由に教えてください。'
    if not conditions['season']:
        return 'いいですね。どの季節に訪れたいですか？ 春・夏・秋・冬から教えてください。'
    if not conditions['time_of_day']:
        return '時間帯はいつにしましょう？ 朝・昼・夕方・夜など、見てみたい時間を教えてください。'
    return '希望を受け取りました。「条件を確認する」から内容を確かめて、世界の準備へ進みましょう。'


def limit_minutes(value, label):
    if isinstance(value, bool):
        raise ValueError(f'{label}を数値で入力してください。')
    try:
        minutes = float(value)
    except (ValueError, TypeError):
        raise ValueError(f'{label}を数値で入力してください。') from None
    if not 0.1 <= minutes <= 1440:
        raise ValueError(f'{label}は0.1〜1440分で入力してください。')
    return minutes


def validate_time_limits(preparation, lighting):
    minutes = limit_minutes(lighting, '照明ループの時間')
    preparation = limit_minutes(preparation, '準備全体の時間')
    return {'minutes': minutes, 'sky_minutes': preparation, 'preparation_minutes': preparation}


def validate_settings(data):
    world = data.get('world_name')
    name = world if world is not None else data.get('name', '')
    student = data.get('student_id', '')
    if not isinstance(name, str) or not name.strip() or len(name) > 100:
        raise ValueError('世界の名前を100文字以内で入力してください。' if world is not None else '名前を100文字以内で入力してください。')
    if world is None and (not isinstance(student, str) or not student.strip() or len(student) > 80):
        raise ValueError('学籍番号を80文字以内で入力してください。')
    limits = validate_time_limits(data.get('preparation_minutes', data.get('sky_minutes', 20)),
                                  data.get('minutes', 30))
    mode, chat = data.get('mode', 'demo'), data.get('chat_mode', 'guided')
    if mode not in {'demo', 'live'} or chat not in {'guided', 'hpc'}:
        raise ValueError('実行モードを選び直してください。')
    if mode == 'demo' and chat != 'guided':
        raise ValueError('体験モードでは案内会話を使います。')
    key = data.get('api_key', '')
    if not isinstance(key, str) or len(key) > 1000 or any(ord(c) < 32 for c in key):
        raise ValueError('APIキーを確認してください。')
    result = {**limits, 'mode': mode, 'chat_mode': chat}
    if world is None:
        result.update(name=name.strip(), student_id=student.strip())
    else:
        method = data.get('input_method', 'conversation')
        if method not in {'conversation', 'direct', 'voice', 'prompt'}:
            raise ValueError('会話・入力・プロンプトから選んでください。')
        if method == 'voice' and mode == 'demo':
            raise ValueError('音声会話は通常のpragueで利用してください。')
        model = data.get('lighting_model', '')
        if not isinstance(model, str) or not re.fullmatch(r'[A-Za-z0-9_.:/-]{1,160}', model):
            raise ValueError('評価モデル名を選択または入力してください。')
        result.update(world_name=name.strip(), input_method=method, lighting_model=model)
    return result, key.strip()


def runtime_info():
    from streetlab.sky_cleanup import find_blender
    try:
        blender = str(find_blender())
    except ValueError:
        blender = None
    runtime = None
    if sys.platform == 'win32':
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r'SOFTWARE\Khronos\OpenXR\1') as key:
                value, _ = winreg.QueryValueEx(key, 'ActiveRuntime')
                if Path(value).is_file():
                    runtime = 'Meta Quest Link' if any(x in value.lower() for x in ('oculus', 'meta')) else 'OpenXR'
        except OSError:
            pass
    from streetlab.world_api import load_api_key
    return {'blender': bool(blender), 'openxr_runtime': runtime,
            'has_api_key': bool(load_api_key()), 'phases': [{'id': p, 'label': t} for p, t, _ in PHASES]}


class Studio:
    def __init__(self, root=SESSIONS):
        self.root = Path(root)
        self.lock = threading.RLock()
        self.keys = {}
        self.processes = {}
        self.roof_processes = {}
        self.viewers = {}
        self.chat_busy = set()

    def directory(self, identifier):
        if not isinstance(identifier, str) or str(uuid.UUID(identifier)) != identifier:
            raise ValueError('セッションが見つかりません。')
        return self.root / identifier

    def session(self, identifier):
        path = self.directory(identifier) / 'session.json'
        if not path.is_file():
            raise ValueError('セッションが見つかりません。')
        return read(path)

    def create(self, data):
        if 'source_handoff' in data:
            from streetlab.atlas_prompt_input import handoff
            if data.get('input_method')!='prompt':raise ValueError('一括JSONは「プロンプト」で読み込んでください。')
            supplied=data.get('prompt_conditions')
            imported=handoff(json.dumps(data['source_handoff'],ensure_ascii=False))
            if isinstance(supplied,dict) and supplied.get('reference_place'):
                imported['prompt_conditions']['reference_place']=supplied['reference_place']
            data={**data,**imported}
        settings, key = validate_settings(data)
        prompt=data.get('prompt','')
        if settings.get('input_method')=='prompt':
            if not isinstance(prompt,str) or not prompt.strip() or len(prompt)>12000:
                raise ValueError('プロンプトを1〜12000文字で入力してください。')
            messages=[{'role':'user','content':prompt.strip()}]
            if 'prompt_conditions' in data:
                from streetlab.atlas_prompt_input import conditions,prompt_text
                prompt=prompt_text(prompt)
                settings.update(prompt_mode='atlas_ready',prompt_conditions=conditions(data['prompt_conditions']))
        else:
            messages=[{'role':'assistant','content':INTRO}]
        identifier = str(uuid.uuid4())
        session = {'id': identifier, 'created_at': datetime.now(timezone.utc).isoformat(),
                   'settings': settings, 'messages': messages}
        if 'source_handoff' in data:session['source_handoff']=data['source_handoff']
        with self.lock:
            self.keys[identifier] = key
            save(self.directory(identifier) / 'session.json', session)
            if 'source_handoff' in data:save(self.directory(identifier)/'source_handoff.json',data['source_handoff'])
            if settings.get('input_method')=='prompt':
                (self.directory(identifier)/'prompt.txt').write_text(prompt.strip()+'\n',encoding='utf-8')
        return self.state(identifier)

    def export_evaluation(self, identifier):
        """Add evaluation copies to an already completed local job without APIs."""
        with self.lock:
            state = self.state(identifier)
            if state['status'] != 'ready' or not state.get('build_dir') or not state.get('blend'):
                raise ValueError('初期設定と照明ループが完了した世界を選んでください。')
            session = self.session(identifier)
        from streetlab.world_evaluation import export_set
        folder = export_set(Path(state['build_dir']), Path(state['blend']),
                            {**session, 'conditions': state.get('conditions', {}),
                             'production': {k: state.get(k) for k in ('started_at', 'durations')}})
        with self.lock:
            path = self.directory(identifier) / 'worker.json'
            worker_state = read(path)
            worker_state['evaluation_dir'] = str(folder)
            save(path, worker_state)
            return self.state(identifier)

    def state(self, identifier):
        with self.lock:
            session = self.session(identifier)
            directory = self.directory(identifier)
            state = read(directory / 'worker.json') if (directory / 'worker.json').is_file() else {'status': 'chat'}
            process = self.processes.get(identifier)
            if state['status'] in BUSY and (process is None or process.poll() is not None):
                state.update(status='interrupted', error='処理が中断されました。会話と設定は保存されています。条件確認から再開できます。')
                save(directory / 'worker.json', state)
            if state['status'] not in BUSY and state['status'] not in {'prepared', 'chat', 'queued','ready'}:
                self.keys.pop(identifier, None)
            viewer = read(directory / 'viewer.json') if (directory / 'viewer.json').is_file() else None
            if viewer and viewer.get('status') in {'starting', 'running'}:
                instance = self.viewers.get(identifier)
                if instance is None or instance.poll() is not None:
                    viewer = {**viewer, 'status': 'closed'}
            state = {**session, **state, 'viewer': viewer, 'chat_busy': identifier in self.chat_busy}
            roof_file=directory/'roof_worker.json'
            roof=read(roof_file) if roof_file.is_file() else {'status':'idle'}
            roof_process=self.roof_processes.get(identifier)
            if roof.get('status')=='running' and (roof_process is None or roof_process.poll() is not None):
                roof.update(status='interrupted',error='上空の処理が中断しました。保存記録から再開できます。')
                save(roof_file,roof)
            state['roof']=roof
            state.update(activity_state(directory, state))
            state['worker_running'] = process is not None and process.poll() is None
            if state['status']=='ready' and state.get('build_dir'):
                from streetlab.sky_completion import result_needs_sky_audit
                try:
                    state['sky_audit_missing']=result_needs_sky_audit(read(Path(state['build_dir'])/'result.json'))
                except (OSError,ValueError):
                    pass
            self.estimate(state)
            if state['status'] not in BUSY and state['status']!='queued':
                from streetlab.studio_recovery import describe
                state['recovery']=describe(directory,state)
            return state

    def estimate(self, state):
        phase = state.get('phase')
        if phase not in LABELS or state['status'] not in BUSY:
            state['eta_seconds'] = 0 if state['status'] == 'ready' else None
            return
        index = list(LABELS).index(phase)
        elapsed = max(0, now() - state.get('phase_started_at', now()))
        minutes = state['settings']['minutes']
        estimates = {name: seconds for name, _, seconds in PHASES}
        if state['settings']['mode'] == 'demo':
            estimates = {name: 1.2 for name in LABELS}
            estimates.update(lighting=4, finalizing=8)
            state['eta_source'] = 'demo'
        else:
            history = {name: [] for name in LABELS}
            for file in sorted(self.root.glob('*/worker.json'), key=lambda p: p.stat().st_mtime, reverse=True)[:30]:
                try:
                    item = read(file)
                    if item.get('status') == 'ready' and item.get('mode') == 'live':
                        for name, duration in item.get('durations', {}).items():
                            if name in history and name != 'lighting':
                                history[name].append(duration)
                except (OSError, ValueError):
                    continue
            measured = any(history.values())
            for name, values in history.items():
                if values:
                    estimates[name] = statistics.median(values)
            estimates['lighting'] = minutes * 60
            state['eta_source'] = 'history' if measured else 'initial'
            if phase == 'lighting' and state.get('search_dir'):
                from streetlab.lighting_status import read as read_lighting
                from streetlab.work_clock import remaining
                clock = read_lighting(Path(state['search_dir']) / 'lighting_clock.json')
                if 'elapsed_seconds' in clock:
                    elapsed = estimates['lighting'] - remaining(clock, estimates['lighting'], now())
        state['phase_label'] = LABELS[phase]
        state['progress'] = min(98, round(index / len(PHASES) * 100 + min(1, elapsed / estimates[phase]) * 7))
        # Never invent a zero-second completion while work is still running.
        state['eta_seconds'] = (sum(estimates[p] for p in list(LABELS)[index:]) - elapsed
                                if elapsed < estimates[phase] else None)
        if phase == 'lighting':
            state['loop_remaining_seconds'] = max(0, estimates['lighting'] - elapsed)

    def chat(self, identifier, text):
        if not isinstance(text, str) or not text.strip() or len(text) > 12000:
            raise ValueError('会話は1〜12000文字で入力してください。')
        with self.lock:
            state = self.state(identifier)
            if state['status'] in BUSY or identifier in self.chat_busy or state['status'] in {'ready', 'queued'}:
                raise ValueError('現在の処理が終わるまでお待ちください。')
            self.chat_busy.add(identifier)
            session = self.session(identifier)
            messages = [*session['messages'], {'role': 'user', 'content': text.strip()}]
            if len(json.dumps(messages, ensure_ascii=False).encode('utf-8')) > 900000:
                self.chat_busy.discard(identifier)
                raise ValueError('会話が長すぎます。新しい制作を始めてください。')
        try:
            reply = chat_reply(messages, session['settings']['chat_mode'])
            with self.lock:
                session['messages'] = [*messages, {'role': 'assistant', 'content': reply}]
                save(self.directory(identifier) / 'session.json', session)
                save(self.directory(identifier) / 'worker.json', {'status': 'chat'})
        finally:
            with self.lock:
                self.chat_busy.discard(identifier)
        return self.state(identifier)

    def start(self, identifier, action, data):
        if action not in {'prepare', 'generate', 'auto'}:
            raise ValueError('不明な操作です。')
        with self.lock:
            state = self.state(identifier)
            if state['status'] in BUSY or identifier in self.chat_busy:
                raise ValueError('すでに処理中です。')
            session = self.session(identifier)
            directory = self.directory(identifier)
            recovery_mode=data.get('recovery_mode')
            recovery=None
            if recovery_mode is not None:
                from streetlab.studio_recovery import describe
                recovery=describe(directory,state)
                if action!='generate' or recovery_mode not in {'resume','restart'} or recovery is None:
                    raise ValueError('再開できる保存済み世界がありません。世界の再生成は行いません。')
            if action in {'prepare', 'auto'}:
                if not any(m['role'] == 'user' for m in session['messages']):
                    raise ValueError('行きたい世界を会話で教えてください。')
                save(directory / 'conversation.json', {'conversation_id': identifier, 'messages': session['messages']})
            else:
                if state['status'] != 'prepared':
                    raise ValueError('先に条件を確認してください。')
            paid = (action in {'generate', 'auto'} and session['settings']['mode'] == 'live'
                    and not session['settings'].get('existing_source') and not recovery)
            if paid:
                if data.get('confirm_paid') is not True:
                    raise ValueError('Atlasのクレジット使用を確認してください。')
                from streetlab.world_api import load_api_key
                key = self.keys.get(identifier) or load_api_key()
                if not key:
                    raise ValueError('APIキーを入力してから、もう一度生成してください。')
            if self.has_running_jobs():
                raise ValueError('別の制作を処理中です。完了後に実行してください。')
            initial = {k: v for k, v in state.items() if k in {'conditions', 'request', 'conversation_dir'}}
            if state.get('queued_at') is not None:
                initial.update(queue_action=action, queued_at=state['queued_at'])
            initial.update(status='preparing' if action == 'prepare' else 'generating',
                           phase='extracting' if action in {'prepare', 'auto'} else 'lighting_check', phase_started_at=now(),
                           started_at=now(), mode=session['settings']['mode'])
            if recovery:
                initial.update(recovery_mode=recovery_mode,recovery_build_dir=recovery['build_dir'],
                               build_dir=recovery['build_dir'])
                if recovery_mode == 'resume':
                    from streetlab.studio_recovery import prior_attempt
                    initial['resume_timing'] = prior_attempt(directory, state)
                    if data.get('lighting_run'):
                        initial['lighting_resume_run'] = data['lighting_run']
            log_path = directory / 'pipeline.log'
            initial['pipeline_log_offset'] = log_path.stat().st_size if log_path.is_file() else 0
            save(directory / 'worker.json', initial)
            environment = os.environ.copy()
            environment['PYTHONPATH'] = str(ROOT / 'src')
            environment['PYTHONUTF8'] = '1'
            if paid:
                environment['ATLAS_API_KEY'] = key
            else:
                environment.pop('ATLAS_API_KEY', None)
                if recovery:environment.pop('WLT_API_KEY',None)
            with (directory / 'pipeline.log').open('a', encoding='utf-8') as log:
                try:
                    process = subprocess.Popen([sys.executable, '-u', '-X', 'utf8', '-m',
                        'streetlab.production_studio', '--worker', str(directory), '--action', action],
                        cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT,
                        creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == 'win32' else 0,
                        start_new_session=sys.platform != 'win32')
                except OSError:
                    save(directory / 'worker.json', {'status': 'error', 'error': '制作処理を起動できませんでした。'})
                    raise ValueError('制作処理を起動できませんでした。') from None
            self.processes[identifier] = process
        return self.state(identifier)

    def has_running_jobs(self):
        return any(p.poll() is None for p in (*self.processes.values(),*self.roof_processes.values()))

    def start_roofs(self,identifier,action,*,api_key=''):
        if action not in {'preview','rebuild'}:raise ValueError('不明な上空処理です。')
        if not isinstance(api_key,str) or len(api_key)>1000 or any(ord(c)<32 for c in api_key):
            raise ValueError('APIキーを確認してください。')
        with self.lock:
            state=self.state(identifier)
            if state['status']!='ready' or state['settings']['mode']!='live':
                raise ValueError('完成したAtlasの世界を選んでください。')
            if self.has_running_jobs():raise ValueError('実行中の処理が終わってから操作してください。')
            from streetlab.atlas_roofs import session_world
            world=session_world(self.directory(identifier))
            if not (world/'capture_frames.json').is_file() or not (world/'pose_operation.json').is_file():
                raise ValueError('元の撮影画像とカメラの記録がありません。')
            if action=='rebuild' and not (world/'roof_preview_v1/roof_frames.json').is_file():
                raise ValueError('先に上空4視点を生成し、画像を確認してください。')
            from streetlab.world_api import load_api_key
            key=api_key.strip() or self.keys.get(identifier) or load_api_key()
            if not key:raise ValueError('この世界を生成したAtlasプロジェクトのAPIキーを入力してください。')
            self.keys[identifier]=key
            directory=self.directory(identifier)
            prior=state.get('roof',{})
            initial={k:prior[k] for k in ('preview','glb','world_dir') if k in prior}
            initial.update(status='running',phase='starting',action=action,started_at=now())
            save(directory/'roof_worker.json',initial)
            environment=os.environ.copy()
            environment.update(ATLAS_API_KEY=key,PYTHONPATH=str(ROOT/'src'),PYTHONUTF8='1')
            environment.pop('WLT_API_KEY',None)
            with (directory/'roof_pipeline.log').open('a',encoding='utf-8') as log:
                try:
                    process=subprocess.Popen([sys.executable,'-u','-X','utf8','-m','streetlab.atlas_roofs',
                        '--session-dir',str(directory),'--action',action],cwd=ROOT,env=environment,
                        stdout=log,stderr=subprocess.STDOUT,
                        creationflags=subprocess.CREATE_NO_WINDOW if sys.platform=='win32' else 0,
                        start_new_session=sys.platform!='win32')
                except OSError:
                    save(directory/'roof_worker.json',{**initial,'status':'error','error':'上空処理を起動できませんでした。'})
                    raise ValueError('上空処理を起動できませんでした。') from None
            self.roof_processes[identifier]=process
        return self.state(identifier)

    def cancel_roofs(self,identifier):
        with self.lock:
            process=self.roof_processes.get(identifier)
            if process is not None and process.poll() is None:stop_process(process)
            path=self.directory(identifier)/'roof_worker.json'
            if path.exists():
                value=read(path)
                value.update(status='cancelled',error='PC側の上空処理を停止しました。依頼済み処理はサーバー側で続く場合があります。同じ記録から再開できます。')
                save(path,value)
        return self.state(identifier)

    def cancel(self, identifier):
        with self.lock:
            process = self.processes.get(identifier)
            stopped_at = now()
            if process is not None and process.poll() is None:
                stop_process(process)
            state = self.state(identifier)
            if state['status'] in BUSY or state['status'] == 'interrupted':
                path = self.directory(identifier) / 'worker.json'
                item = read(path)
                item.update(status='cancelled', stopped_at=stopped_at,
                    error='PC側の処理を停止しました。依頼済みのAtlas処理はサーバー側で続く場合があります。会話と生成記録は保持しています。')
                save(path, item)
            self.keys.pop(identifier, None)
        return self.state(identifier)

    def enter(self, identifier, vr=True):
        from streetlab.sky_cleanup import find_blender
        from streetlab.quest_runtime import blender_environment
        from streetlab.world_viewer import display_command
        with self.lock:
            state = self.state(identifier)
            if state['status'] != 'ready':
                raise ValueError('世界の保存が完了するまでお待ちください。')
            previous = self.viewers.get(identifier)
            if previous is not None and previous.poll() is None:
                raise ValueError('世界はすでに開いています。Blenderのウィンドウを確認してください。')
            blend = Path(state['blend']).resolve(strict=True)
            if blend.suffix != '.blend' or not blend.is_relative_to((ROOT / 'outputs').resolve()):
                raise ValueError('世界データの保存先を確認してください。')
            directory = self.directory(identifier)
            save(directory / 'viewer.json', {'status': 'starting', 'vr': vr})
            environment = blender_environment(os.environ)
            with (directory / 'viewer.log').open('a', encoding='utf-8') as log:
                process = subprocess.Popen(display_command(find_blender(),blend,directory/'viewer.json',vr=vr),
                    cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
            self.viewers[identifier] = process
        return self.state(identifier)


def stop_process(process):
    if sys.platform == 'win32':
        subprocess.run(['taskkill', '/PID', str(process.pid), '/T', '/F'],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
                       creationflags=subprocess.CREATE_NO_WINDOW)
    else:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)


class Progress:
    def __init__(self, directory):
        self.directory = directory
        self.lock = threading.RLock()
        self.value = read(directory / 'worker.json')

    def update(self, **changes):
        with self.lock:
            if changes.get('status') in {'prepared', 'ready'}:
                for key in list(self.value):
                    if key == 'error' or key.startswith('error_'):
                        self.value.pop(key)
            if changes.get('status') != self.value.get('status'):
                message = {'prepared': '内容の整理と条件の確認が完了しました。', 'ready': '世界の保存が完了しました。',
                           'error': '処理がエラーで停止しました。', 'needs_review': '条件の追加が必要です。'}.get(changes.get('status'))
                if message:
                    self.value.setdefault('activity', []).append({'time': now(), 'message': message})
            self.value.update(changes)
            self.value['activity'] = self.value.get('activity', [])[-100:]
            self.value['updated_at'] = now()
            save(self.directory / 'worker.json', self.value)

    def note(self, message):
        with self.lock:
            self.value.setdefault('activity', []).append({'time': now(), 'message': message})
            self.update()

    def phase(self, phase):
        with self.lock:
            if self.value.get('phase') != phase:
                old = self.value.get('phase')
                durations = self.value.setdefault('durations', {})
                if old:
                    durations[old] = durations.get(old, 0) + max(0, now() - self.value.get('phase_started_at', now()))
                self.value.setdefault('activity', []).append({'time': now(), 'message': LABELS.get(phase, '世界の準備')})
                self.update(phase=phase, phase_started_at=now())


def prepare_job(directory, session, progress, *, auto=False):
    data = read(directory / 'conversation.json')
    next_status = 'generating' if auto else 'prepared'
    if session['settings'].get('prompt_mode')=='atlas_ready':
        from streetlab.atlas_prompt_input import prepare
        from streetlab.conversation import PlaceNeedsReview
        progress.note('入力した英文と街の構造、季節・現地時刻と照明の基準地点を確認しています。')
        try:
            source,conditions,request=prepare(directory,session)
        except PlaceNeedsReview as exc:
            progress.phase('location')
            raise PipelineError('lighting_reference_unresolved','local',
                '照明の基準地点を確認できませんでした。作成画面の「照明の基準地点」に、'
                '施設名の代わりに所在する市区町村名を入力してください。') from exc
        progress.update(status=next_status, conditions=conditions, request=request, conversation_dir=str(source))
        return
    if session['settings']['mode'] == 'demo':
        conditions = guided_conditions(data['messages'])
        missing = [k for k, v in conditions.items() if not v]
        if missing:
            progress.update(status='needs_review', missing=missing,
                            error=('プロンプトに' if session['settings'].get('input_method')=='prompt' else '会話で')
                            + '・'.join(MISSING[k] for k in missing) + 'を追加してください。')
            return
        prompt = ('A narrow cobblestone lane with weathered plaster buildings, wooden doors, '
                  'stone arches and wrought-iron details. This is an offline demonstration scene.')
        request = {'display_name': 'Studio demo', 'model': 'atlas-refined',
                   'permission': {'public': False}, 'seed': 42,
                   'world_prompt': {'type': 'text', 'text_prompt': prompt}}
        # This sample is explicitly not an HPC interpretation of the conversation.
        save(directory / 'marble_request.preview.json', request)
        progress.update(status=next_status, conditions=conditions, request=request, demo_fixed_scene=True)
        return
    from streetlab import conversation, build_world
    model = read(ROOT / 'config/build_world.json')['model']
    progress.note('貼り付けたプロンプトから世界の様子・季節・時間帯を整理しています。'
                  if session['settings'].get('input_method')=='prompt' else
                  'AIに会話を送り、世界の様子・季節・時間帯を整理しています。')
    from streetlab.atlas_world import settings as atlas_settings
    result = conversation.process(data, generate=False, marble_model=model,generation_profile=atlas_settings())
    if result['status'] == 'needs_review':
        progress.update(status='needs_review', missing=result.get('missing', []),
                        error='条件を追加してください: ' + '・'.join(MISSING.get(k, k) for k in result.get('missing', [])))
        return
    source = Path(result['run_dir'])
    location = read(source / 'location.json')
    if location['location'].get('elevation') is None:
        raise RuntimeError('照明計算の基準地点に標高が設定されていません。地点の設定を確認してください。')
    conditions = read(source / 'extraction.json')
    conditions['location'] = location['location']['name']
    # The existing default location is a solar/weather reference, not a user preference.
    conditions['location_usage'] = 'lighting_reference' if location.get('source') == 'config_default' else 'requested_place'
    conditions['local_datetime'] = read(source / 'time_selection.json')['local_datetime']
    progress.update(status=next_status, conditions=conditions, request=read(source / 'marble_request.json'),
                    conversation_dir=str(source))


def check_lighting_model(name):
    if name == 'brightness_four':
        raise PipelineError('lighting_model_not_vlm', 'lighting',
            '通常の光ループには画像を比較するVLMを選んでください。brightness_fourは数値モデルの比較実験用です。')
    from streetlab.lighting_api_client import LightingAPI, settings
    config = settings(ROOT / '.env')
    if not config.get('LIGHTING_API_URL'):
        raise PipelineError('lighting_config', 'lighting', '評価モデルの接続先が未設定です。照明APIの設定を確認してください。')
    try:
        LightingAPI(config, name)
    except PipelineError:
        raise
    except (ValueError, RuntimeError, KeyError):
        raise PipelineError('lighting_config', 'lighting', '照明APIの接続設定が不正です。公開URL・照明APIトークン・JupyterHubトークン・Cloudflare認証の設定を確認してください。') from None


def generate_job(directory, session, progress):
    if progress.value.get('recovery_mode'):
        from streetlab.studio_recovery import run
        return run(directory,session,progress)
    from streetlab.sky_cleanup import find_blender
    if session['settings'].get('existing_source'):
        from streetlab.existing_world_studio import generate_existing
        return generate_existing(directory, session, progress)
    if session['settings']['mode'] == 'demo':
        for name, _, _ in PHASES[1:]:
            progress.phase(name)
            time.sleep(4 if name == 'lighting' else 1.2)
        blend = directory / 'demo_world.blend'
        result = subprocess.run([str(find_blender()), '--background', '--factory-startup',
            '--python-exit-code', '1', '--python', str(CODE_DIR / 'studio_demo_blender.py'),
            '--', '--output', str(blend)], check=False)
        if result.returncode or not blend.is_file():
            raise RuntimeError('デモ世界を保存できませんでした。Blenderのインストールを確認してください。')
        progress.update(status='ready', blend=str(blend), completed_at=now())
        return
    if session['settings'].get('lighting_model'):
        # Check registration before spending credits on a new world.
        progress.phase('lighting_check')
        progress.note('選択した照明評価モデルを確認しています。')
        check_lighting_model(session['settings']['lighting_model'])
        progress.note('照明評価モデルの確認が完了しました。')
    from streetlab import conversation_build, build_world, lighting_search
    source = Path(progress.value['conversation_dir'])
    with build_world.run_lock(source):
        folder = conversation_build.prepare_build(source, directory / 'conversation.json', capture=True,
                                                  allow_default_location=True)
        progress.update(build_dir=str(folder))
        return run_studio_build(folder, session, progress)


def run_studio_build(folder, session, progress):
    """Shared cleanup, capture and lighting pipeline for generated/imported worlds."""
    from contextlib import nullcontext
    from streetlab import build_world, lighting_search
    from streetlab.lighting_status import resume_source, active_run, annotate, compatible_captures
    from streetlab.lighting_checkpoint import preserve_capture
    from streetlab.work_clock import watched_number
    settings = session['settings']
    session_file = progress.directory / 'session.json'
    preparation = watched_number(session_file, 'preparation_minutes',
                                 settings.get('preparation_minutes', settings.get('sky_minutes', 20)), section='settings')
    lighting = watched_number(session_file, 'minutes', settings['minutes'], section='settings')

    def preparation_limit():
        return preparation() * 60

    def lighting_limit():
        return lighting() * 60

    with build_world.run_lock(folder):
        job = build_world.read(folder / 'build.json')
        job['config']['sky_minutes'] = job['config']['preparation_minutes'] = preparation()
        build_world.capture_mode(job['config'], True)
        job['config'].setdefault('inventory', {})['enabled'] = False
        build_world.save(folder / 'build.json', job)
        timing = progress.value.get('resume_timing') or {}
        model = session['settings'].get('lighting_model')
        continuing = progress.value.get('recovery_mode') == 'resume'
        resume = None
        requested = progress.value.get('lighting_resume_run') if continuing else None
        if requested:
            resume = resume_source(folder, model, placement='off', strict=True, timing=timing, requested=requested)
        elif continuing and not (folder / 'preparation' / 'skip_requested.json').is_file():
            if job['status'] == 'complete' and build_world.result_exists(folder):
                was_lighting = timing.get('phase') in {'lighting', 'finalizing', 'evaluation_export'}
                resume = resume_source(folder, model, placement='off', strict=was_lighting, timing=timing)
        done = threading.Event()
        mapping = BUILD_PHASES

        def observe():
            while not done.wait(.5):
                try:
                    phase = mapping.get(read(folder / 'build.json')['status'])
                    if phase:
                        progress.phase(phase)
                except (OSError, ValueError):
                    pass
        observer = threading.Thread(target=observe, daemon=True)
        observer.start()
        execute_options = {'preparation_limit': preparation_limit}
        if timing.get('stopped_at'):
            execute_options['stopped_at'] = timing['stopped_at']
        try:
            if resume is None:
                with (nullcontext() if session['settings'].get('existing_source') or progress.value.get('recovery_mode') else build_world.pinned_world_key()):
                    build_world.execute(folder, **execute_options)
        finally:
            done.set()
            observer.join(timeout=2)
        progress.phase('lighting_prepare')
        lighting_started = now()
        lighting_timer = time.monotonic()
        loop_timer = None
        loop_seconds = None
        if resume is None:
            resume = resume_source(folder, model, placement='off', strict=continuing, timing=timing)
        capture, capture_result = None, None
        if resume:
            progress.note('同じ世界の保存済み照明判定・撮影画像を引き継いで再開します。')
            capture, capture_result = compatible_captures(folder, model, placement='off')[resume]
        elif (folder / 'result.json').is_file():
            capture_result = read(folder / 'result.json')
            if capture_result.get('render_settings'):
                capture = lighting_search.capture_context(folder, placement='off')
        capture_options = {}
        if capture is not None:
            if capture_result.get('render_settings'):
                preserve_capture(folder, capture, capture_result, 'off')
            capture_options['saved_capture'] = capture
        def lighting_progress(stage):
            nonlocal loop_timer, loop_seconds
            if stage == 'searching':
                loop_timer = time.monotonic()
                current_run=active_run(folder,lighting_started)
                if current_run:progress.update(search_dir=str(current_run))
            elif stage == 'finalizing' and loop_timer is not None:
                loop_seconds = max(0, time.monotonic() - loop_timer)
            progress.phase('lighting' if stage == 'searching' else 'finalizing')
        output = lighting_search.run_search(folder, resume=resume, minutes=lighting(),
            model=model, placement='off', progress=lighting_progress,
            studio_timing=timing, live_limit=lighting_limit, **capture_options)
        if output != resume:
            save(output / 'studio_timing.json', {'started_at': lighting_started, 'completed_at': now(),
                'loop_seconds': loop_seconds, 'total_seconds': max(0, time.monotonic() - lighting_timer)})
    summary = read(output / 'summary.json')
    lighting_counts=annotate(output)
    if lighting_counts['initial_only']:
        progress.note('照明探索は周回の途中で終了しました。画像判定は保存済みで、初期設定の世界を表示します。')
    selected = next(item for item in summary['finalists'] if item['id'] == summary['recommended'])
    blend = Path(selected['blend']).resolve(strict=True)
    budget_file = folder / 'preparation_budget.json'
    if not budget_file.is_file():budget_file = folder / 'sky_budget.json'
    budget = read(budget_file) if budget_file.is_file() else {}
    result_file = folder / 'result.json'
    live_result = read(result_file) if result_file.is_file() else {}
    result = capture_result if capture_result is not None else live_result
    cleanup = result.get('cleanup_summary', {})
    from streetlab.sky_completion import result_needs_sky_audit
    progress.phase('evaluation_export')
    from streetlab.world_evaluation import export_set
    export_options = {'capture_result': result} if result != live_result else {}
    evaluation_folder = export_set(folder, blend, {**session, 'conditions': progress.value.get('conditions', {}),
        'production': {k: progress.value.get(k) for k in ('started_at', 'durations')}},
                                   notify=progress.note, **export_options)
    progress.update(status='ready', blend=str(blend), search_dir=str(output),
                    evaluation_dir=str(evaluation_folder),
                    recommended=summary['recommended'], completed_at=now(),
                    lighting_progress_counts=lighting_counts,
                    manual_preparation_skip=budget.get('status') == 'skipped',
                    sky_audit_missing=result_needs_sky_audit(result),
                    preparation_time_limited=budget.get('status')=='time_limit',
                    sky_time_limited='time_limit' in (cleanup.get('termination_reason'),
                        cleanup.get('residual_termination_reason')),
                    sky_verified=False if budget.get('status') == 'skipped' else cleanup.get('sky_verified'))


def worker(directory, action):
    progress = Progress(directory)
    try:
        session = read(directory / 'session.json')
        if action == 'auto':
            prepare_job(directory, session, progress, auto=True)
            if progress.value['status'] == 'generating':
                progress.note('条件の整理が完了したため、自動で世界の生成に進みます。')
                generate_job(directory, session, progress)
        else:
            (prepare_job if action == 'prepare' else generate_job)(directory, session, progress)
        return 0
    except Exception as exc:
        # Keep safe metadata across the pipeline; never expose provider bodies.
        stage = progress.value.get('phase', 'extracting')
        build_file = Path(progress.value.get('build_dir', directory)) / 'build.json'
        try:
            build_state = read(build_file) if build_file.is_file() else {}
            stage = build_state.get('failed_stage') or stage
        except (OSError, ValueError):
            pass
        details = error_details(exc, stage)
        stage = details['error_stage']
        stage_label = {'date_time_selection': '日付・時刻を整理',
                       'location': '照明の基準地点を確認', 'weather': '天気データを取得',
                       'atmosphere': '大気データを取得', 'initializing_and_rendering': '光と空の初期設定',
                       'detecting_windows_and_fixtures': '窓・街灯を見つける',
                       'road_recognition_and_camera_planning': '道と視点を準備',
                       'sky_line_detection_and_cleanup': '空と街並みを整える'}.get(stage, LABELS.get(stage, '世界の準備'))
        if details['error_service'] == 'lighting' and stage == 'world':
            stage_label = '照明評価モデルを確認'
        details['error'] = ('停止した処理：' + stage_label + '\n' + details['error'] +
                            '\nエラー番号：' + details['error_code'])
        progress.update(status='error', error_type=type(exc).__name__, **details)
        run = progress.value.get('search_dir')
        if run and stage in {'lighting', 'finalizing', 'evaluation_export'}:
            from streetlab.lighting_status import owned_runs

            path = Path(run).resolve()
            if any(folder == path for folder, _, _ in owned_runs(build_file.parent)):
                try:
                    save(path / 'studio_error.json', {'error_code': details['error_code'], 'stage': stage, 'stopped_at': now()})
                except OSError:
                    pass
        print('Studio stopped:', details['error_code'], details.get('error_http_status') or '', flush=True)
        return 1


def handler(studio, token):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def reply(self, code, value, content_type='application/json; charset=utf-8'):
            payload = json.dumps(value, ensure_ascii=False).encode('utf-8') if isinstance(value, (dict, list)) else value
            self.send_response(code)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(payload)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('Referrer-Policy', 'no-referrer')
            self.send_header('Content-Security-Policy', "default-src 'self'; style-src 'self'; script-src 'self'; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'")
            self.end_headers()
            self.wfile.write(payload)

        def authenticated(self):
            allowed = {f'127.0.0.1:{self.server.server_port}', f'localhost:{self.server.server_port}'}
            origin = self.headers.get('Origin')
            return (self.headers.get('Host') in allowed
                    and (not origin or origin in {'http://' + host for host in allowed})
                    and hmac.compare_digest(self.headers.get('X-Studio-Token', ''), token))

        def do_GET(self):
            path = urlsplit(self.path).path
            files = {'/': ('index.html', 'text/html; charset=utf-8'),
                     '/app.js': ('app.js', 'text/javascript; charset=utf-8'),
                     '/style.css': ('style.css', 'text/css; charset=utf-8'),
                     '/scene.svg': ('scene.svg', 'image/svg+xml')}
            if path in files:
                name, mime = files[path]
                return self.reply(200, (ASSETS / name).read_bytes(), mime)
            if not self.authenticated():
                return self.reply(403, {'error': '起動ファイルから画面を開き直してください。'})
            try:
                if path == '/api/config':
                    return self.reply(200, runtime_info())
                parts = path.strip('/').split('/')
                if len(parts) == 3 and parts[:2] == ['api', 'sessions']:
                    return self.reply(200, studio.state(parts[2]))
                if len(parts) == 4 and parts[:2] == ['api', 'sessions'] and parts[3] == 'conversation':
                    item = studio.session(parts[2])
                    return self.reply(200, {'conversation_id': item['id'], 'messages': item['messages']})
            except (ValueError, OSError):
                return self.reply(404, {'error': 'セッションが見つかりません。'})
            self.reply(404, {'error': '見つかりません。'})

        def do_POST(self):
            if not self.authenticated():
                return self.reply(403, {'error': '起動ファイルから画面を開き直してください。'})
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= 1024 * 1024:
                    return self.reply(413, {'error': '入力データが大きすぎます。'})
                data = json.loads(self.rfile.read(length))
                if not isinstance(data, dict):
                    raise ValueError('入力を確認してください。')
                path = urlsplit(self.path).path
                if path == '/api/sessions':
                    return self.reply(201, studio.create(data))
                parts = path.strip('/').split('/')
                if len(parts) != 4 or parts[:2] != ['api', 'sessions']:
                    return self.reply(404, {'error': '見つかりません。'})
                identifier, action = parts[2:]
                if action == 'chat':
                    result = studio.chat(identifier, data.get('text'))
                elif action in {'prepare', 'generate'}:
                    result = studio.start(identifier, action, data)
                elif action == 'cancel':
                    result = studio.cancel(identifier)
                elif action == 'enter':
                    result = studio.enter(identifier, vr=data.get('vr', True) is not False)
                elif action == 'key':
                    _, key = validate_settings({**studio.session(identifier)['settings'], 'api_key': data.get('api_key', '')})
                    studio.keys[identifier] = key
                    result = studio.state(identifier)
                else:
                    return self.reply(404, {'error': '見つかりません。'})
                self.reply(200, result)
            except (ValueError, TypeError, KeyError):
                # Only explicit validation messages are safe; external exceptions are not.
                error = sys.exc_info()[1]
                message = str(error) if isinstance(error, ValueError) and not isinstance(error, json.JSONDecodeError) else '入力内容を確認してください。'
                self.reply(400, {'error': message})
            except Exception as error:
                self.reply(500, {'error': '処理できませんでした（' + type(error).__name__ + '）。接続や設定を確認して再試行してください。'})
    return Handler


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8770)
    parser.add_argument('--no-browser', action='store_true')
    parser.add_argument('--worker', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--action', choices=('prepare', 'generate', 'auto'), help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.worker:
        return worker(args.worker, args.action)
    token = secrets.token_urlsafe(32)
    studio = Studio()
    try:
        server = ThreadingHTTPServer(('127.0.0.1', args.port), handler(studio, token))
    except OSError:
        print('ポートを使用中です。別の --port を指定してください。', flush=True)
        return 1
    url = f'http://127.0.0.1:{server.server_port}/#token={token}'
    save(ROOT / 'outputs/studio/runtime.json', {'pid': os.getpid(), 'url': url})
    print(f'Studio: http://127.0.0.1:{server.server_port}/', flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever(poll_interval=.25)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        for process in studio.processes.values():
            if process.poll() is None:
                stop_process(process)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
