"""Single-PC world catalogue and serial queue for the native research UI."""
from datetime import datetime, timezone
from pathlib import Path
import uuid

from streetlab import production_studio as backend


PREPARATION_STAGES = {'created', 'location', 'weather', 'atmosphere', 'world', 'mesh', 'cleanup',
                      'detecting_windows_and_fixtures', 'road_recognition_and_camera_planning',
                      'sky_line_detection_and_cleanup'}


def preparation_skip_target(state):
    running = state['status'] == 'generating' and state.get('worker_running')
    recovery = state.get('recovery') if state['status'] in {'prepared', 'interrupted', 'error', 'cancelled'} else None
    folder = state.get('build_dir') if running else (recovery or {}).get('build_dir')
    if not folder:
        return None
    path = Path(folder)
    try:
        job = backend.read(path / 'build.json')
    except (OSError, ValueError):
        return None
    stage = job.get('failed_stage') if job.get('status') == 'interrupted' else job.get('status')
    # An invalid saved road plan can surface during initial capture. A retry
    # with the preparation override can use the fixed-view capture instead.
    if not running and stage in {'initializing', 'initializing_and_rendering'}:
        try:
            budget = backend.read(path / 'preparation_budget.json')
        except (OSError, ValueError):
            budget = {}
        if budget.get('status') != 'skipped':
            return path / 'preparation/skip_requested.json'
    return path / 'preparation/skip_requested.json' if stage in PREPARATION_STAGES else None


def model_choices(catalogue=None):
    from streetlab.lighting_api_client import settings
    configured = settings(backend.ROOT / '.env').get('LIGHTING_MODEL', '')
    # Offline/Quest draft defaults are configuration only, never a hard-coded claim of registration.
    if catalogue is None:
        if configured == 'brightness_four':
            raise ValueError('通常の光ループにはVLMを指定してください。数値モデルは比較用のlighting-feature-searchで実行できます。')
        name = configured or 'a_all'
        return {name: name}, name
    choices = {row['id']: row['id'] for row in catalogue['models']}
    selected = configured if configured in choices else catalogue.get('default_model')
    if selected not in choices:
        selected = next(iter(choices), '')
    return choices, selected


def fetch_model_choices():
    from streetlab.lighting_api_client import LightingAPI, settings
    config = settings(backend.ROOT / '.env')
    if not config.get('LIGHTING_API_URL'):
        raise ValueError('照明APIの接続先が未設定です。LIGHTING_API_URLを確認してください。')
    catalogue = LightingAPI.catalogue(config)
    choices, selected = model_choices(catalogue)
    return {'choices': choices, 'selected': selected, 'catalogue': catalogue}


class WorldQueue(backend.Studio):
    def __init__(self, root=backend.SESSIONS):
        super().__init__(root)
        self.waiting = []
        # Explicit review after restart: never silently replay paid requests.
        for file in self.root.glob('*/worker.json'):
            try:
                item = backend.read(file)
                if item.get('status') == 'queued':
                    item.update(status='interrupted', error='アプリが終了したため待機を中断しました。内容を確認して再開してください。')
                    backend.save(file, item)
            except (ValueError, OSError):
                continue

    def state(self, identifier):
        with self.lock:
            state = super().state(identifier)
            if state['status'] == 'queued':
                state['queue_position'] = next((i + 1 for i, job in enumerate(self.waiting) if job[0] == identifier), None)
            target = preparation_skip_target(state)
            if target is not None:
                state['preparation_skip_requested'] = target.is_file()
                state['can_skip_preparation'] = not target.is_file() or state['status'] != 'generating'
            return state

    def catalogue(self):
        with self.lock:
            worlds = []
            for path in self.root.glob('*/session.json'):
                try:
                    worlds.append(self.state(path.parent.name))
                except (OSError, ValueError, KeyError):
                    continue
            return sorted(worlds, key=lambda row: row.get('created_at', ''), reverse=True)

    def input(self, identifier, text, prompt_conditions=None):
        if not isinstance(text, str) or not text.strip() or len(text) > 12000:
            raise ValueError('世界の内容を1〜12000文字で入力してください。')
        with self.lock:
            state = self.state(identifier)
            if state['status'] in backend.BUSY | {'queued','ready'} or identifier in self.chat_busy:
                raise ValueError('現在の処理が終わるまでお待ちください。')
            session = self.session(identifier)
            if session['settings'].get('prompt_mode')=='atlas_ready':
                from streetlab.atlas_prompt_input import conditions,prompt_text
                text=prompt_text(text)
                if prompt_conditions is not None:session['settings']['prompt_conditions']=conditions(prompt_conditions)
            if session['settings'].get('input_method')=='prompt':
                session['messages']=[{'role':'user','content':text.strip()}]
            else:
                session['messages'].append({'role': 'user', 'content': text.strip()})
            if len(__import__('json').dumps(session['messages']).encode()) > 900000:
                raise ValueError('入力が長すぎます。')
            backend.save(self.directory(identifier) / 'session.json', session)
            if session['settings'].get('input_method')=='prompt':
                (self.directory(identifier)/'prompt.txt').write_text(text.strip()+'\n',encoding='utf-8')
            backend.save(self.directory(identifier) / 'worker.json', {'status': 'chat'})
            return self.state(identifier)

    def voice_fragments(self, identifier, run_id, fragments):
        """Keep Live timestamps/deltas intact and feed text to the existing prepare worker."""
        import json
        import re
        from streetlab.desktop_voice import transcript_messages

        if not isinstance(run_id, str) or not re.fullmatch(r'[0-9a-f-]{36}', run_id):
            raise ValueError('音声会話の記録IDが不正です。')
        clean = []
        for row in fragments:
            if (row.get('role') not in {'user', 'assistant'} or
                    not isinstance(row.get('event_id'), str) or not 1 <= len(row['event_id']) <= 512 or
                    not isinstance(row.get('delta'), str) or len(row['delta']) > 12000 or
                    type(row.get('start_ms')) is not int or type(row.get('end_ms')) is not int or
                    not 0 <= row['start_ms'] <= row['end_ms']):
                raise ValueError('音声会話の文字記録を確認してください。')
            clean.append({k: row[k] for k in ('role', 'event_id', 'delta', 'start_ms', 'end_ms')})
        with self.lock:
            state = self.state(identifier)
            if (state['settings'].get('input_method') != 'voice' or
                    state['status'] in backend.BUSY | {'queued', 'ready'} or identifier in self.chat_busy):
                raise ValueError('音声会話の保存先を確認してください。')
            session = self.session(identifier)
            runs = session.setdefault('voice_transcripts', [])
            if not runs or runs[-1]['id'] != run_id:
                if any(run['id'] == run_id for run in runs):
                    raise ValueError('終了した音声会話へ追記できません。')
                runs.append({'id': run_id, 'base_count': len(session['messages']), 'segments': []})
            run = runs[-1]
            seen = {row['event_id'] for row in run['segments']}
            for row in clean:
                if row['event_id'] not in seen:
                    run['segments'].append(row)
                    seen.add(row['event_id'])
            session['messages'] = session['messages'][:run['base_count']] + transcript_messages(run['segments'])
            if len(json.dumps(session, ensure_ascii=False).encode()) > 900000:
                raise ValueError('会話が長すぎます。新しい制作を始めてください。')
            backend.save(self.directory(identifier) / 'session.json', session)
            return self.state(identifier)

    def enqueue(self, identifier, action, data=None):
        data = data or {}
        if action not in {'prepare', 'generate', 'auto'}:
            raise ValueError('不明な操作です。')
        with self.lock:
            state = self.state(identifier)
            recovery=None
            if data.get('recovery_mode') is not None:
                from streetlab.studio_recovery import describe
                recovery=describe(self.directory(identifier),state)
                if (action!='generate' or data['recovery_mode'] not in {'resume','restart'} or recovery is None
                        or state['status'] not in {'prepared','error','interrupted','cancelled','ready'}):
                    raise ValueError('再開できる保存済み世界がありません。世界の再生成は行いません。')
            lighting_run = data.get('lighting_run')
            if lighting_run and (not isinstance(lighting_run, str) or data.get('recovery_mode') != 'resume'):
                raise ValueError('照明の履歴にある保存済みの記録を選んでください。')
            if state['status'] in backend.BUSY | {'queued'} or (state['status']=='ready' and not recovery) or identifier in self.chat_busy:
                raise ValueError('この世界はすでに処理中、待機中、または完成しています。')
            if action in {'prepare', 'auto'} and not any(m['role'] == 'user' for m in state['messages']):
                raise ValueError('世界の内容を入力してください。')
            review = data.get('review_settings')
            changed_settings, review_key = {}, ''
            if review is not None:
                if (action != 'generate' or state['status'] != 'prepared' or recovery
                        or state['settings'].get('existing_source') or not isinstance(review, dict)
                        or set(review) - {'world_name', 'lighting_model', 'api_key'}):
                    raise ValueError('設定は新しい世界の内容確認画面から変更してください。')
                validated, review_key = backend.validate_settings({**state['settings'], **review})
                changed_settings = {key: validated[key] for key in ('world_name', 'lighting_model')
                                    if key in review and validated[key] != state['settings'].get(key)}
            if action == 'generate':
                if state['status'] != 'prepared' and not recovery:
                    raise ValueError('先に内容を確認してください。')
            if action in {'generate', 'auto'} and state['settings']['mode'] == 'live' and not state['settings'].get('existing_source') and not recovery:
                if data.get('confirm_paid') is not True:
                    raise ValueError('Atlasのクレジット使用を確認してください。')
                from streetlab.world_api import load_api_key
                if not (review_key or self.keys.get(identifier) or load_api_key()):
                    raise ValueError('APIキーを入力してください。')
            saved = {key: value for key, value in state.items()
                     if key in {'conditions', 'request', 'conversation_dir','build_dir','phase','error_stage'}}
            if recovery:
                saved.update(recovery_mode=data['recovery_mode'],build_dir=recovery['build_dir'])
                if data['recovery_mode'] == 'resume':
                    from streetlab.studio_recovery import prior_attempt
                    saved['resume_timing'] = prior_attempt(self.directory(identifier), state)
            saved.update(status='queued', queued_action=action, queued_at=backend.now(), mode=state['settings']['mode'])
            if changed_settings:
                session = self.session(identifier)
                session['settings'].update(changed_settings)
                backend.save(self.directory(identifier) / 'session.json', session)
            backend.save(self.directory(identifier) / 'worker.json', saved)
            if review_key:
                self.keys[identifier] = review_key
            dispatch_data={'confirm_paid': data.get('confirm_paid') is True}
            if recovery:dispatch_data['recovery_mode']=data['recovery_mode']
            if lighting_run:dispatch_data['lighting_run']=lighting_run
            self.waiting.append((identifier, action, dispatch_data))
            return self.state(identifier)

    def lighting_history(self, identifier):
        from streetlab.studio_recovery import build_directory, lighting_history

        state = self.state(identifier)
        directory = self.directory(identifier)
        build = build_directory(directory, state)
        if not build:
            return []
        return lighting_history(build, directory, state['settings'], state)

    def dispatch(self):
        with self.lock:
            if self.has_running_jobs():
                return
            if not self.waiting:
                return
            identifier, action, data = self.waiting.pop(0)
            path = self.directory(identifier) / 'worker.json'
            item = backend.read(path)
            if item.get('status') != 'queued':
                return
            item['status'] = 'prepared' if action == 'generate' else 'chat'
            backend.save(path, item)
            try:
                super().start(identifier, action, data)
            except Exception as error:
                # Keep generated files and brief for a user-reviewed retry.
                item.update(status='interrupted', error=str(error) if isinstance(error, ValueError) else '処理を開始できませんでした。設定を確認してください。')
                backend.save(path, item)

    def cancel(self, identifier):
        with self.lock:
            self.waiting[:] = [job for job in self.waiting if job[0] != identifier]
            state = self.state(identifier)
            if state['status'] == 'queued':
                path = self.directory(identifier) / 'worker.json'
                item = backend.read(path)
                item.update(status='cancelled', error='待機を取り消しました。')
                backend.save(path, item)
            return super().cancel(identifier)

    def set_time_limits(self, identifier, preparation, lighting):
        limits = backend.validate_time_limits(preparation, lighting)
        with self.lock:
            session = self.session(identifier)
            session['settings'].update(limits)
            backend.save(self.directory(identifier) / 'session.json', session)
            return self.state(identifier)

    def skip_preparation(self, identifier):
        with self.lock:
            state = self.state(identifier)
            target = preparation_skip_target(state)
            if target is None:
                raise ValueError('スキップできる準備工程が見つかりません。')
            backend.save(target, {'requested_at': backend.now()})
            if state['status'] == 'generating':
                return self.state(identifier)
            return self.enqueue(identifier, 'generate', {'recovery_mode': 'resume'})

    def queue_relight(self, identifier, clock):
        from streetlab.studio_recovery import retime_build

        with self.lock:
            source = self.state(identifier)
            recovery = source.get('recovery')
            if not recovery or source['status'] not in {'ready', 'prepared', 'error', 'interrupted', 'cancelled'}:
                raise ValueError('時刻を変更できる保存済みの世界を選んでください。')
            original = self.session(identifier)
            new_id = str(uuid.uuid4())
            directory = self.directory(new_id)
            build = directory / 'build'
            when = retime_build(build, recovery['build_dir'], clock)
            suffix = f'（{when["local_datetime"][11:16]}）'
            settings = original['settings'].copy()
            title = settings.get('world_name', settings.get('name', '世界'))
            settings['world_name'] = title[:100-len(suffix)] + suffix
            conditions = {**(source.get('conditions') or {}), 'time_of_day': when['period'],
                          'local_datetime': when['local_datetime']}
            backend.save(directory / 'session.json', {'id': new_id, 'settings': settings,
                'created_at': datetime.now(timezone.utc).isoformat(), 'messages': original['messages']})
            backend.save(directory / 'worker.json', {'status': 'prepared', 'build_dir': str(build),
                'request': {'kind': 'saved_world_relight'}, 'conditions': conditions})
            return self.enqueue(new_id, 'generate', {'recovery_mode': 'resume'})

    def reopen(self, identifier):
        with self.lock:
            state = self.state(identifier)
            resumable_ready=state['status']=='ready' and (
                (state.get('lighting_progress_counts') or {}).get('initial_only') or state.get('sky_audit_missing'))
            if (state['status'] in {'interrupted', 'cancelled', 'error'} or resumable_ready) and state.get('request'):
                item = backend.read(self.directory(identifier) / 'worker.json')
                item.update(status='prepared', error='')
                backend.save(self.directory(identifier) / 'worker.json', item)
                state = self.state(identifier)
            return state
