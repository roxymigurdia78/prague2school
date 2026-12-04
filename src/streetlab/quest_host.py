"""PC host for the in-headset UI, using Blender/OpenXR and anonymous pipes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import time

from streetlab import production_studio as backend
from streetlab.quest_protocol import encode, decode
from streetlab import quest_voice
from streetlab import desktop_voice
from streetlab.quest_live import QuestLive, preferred
from streetlab.studio_queue import WorldQueue, model_choices
from streetlab.quest_runtime import Startup, blender_command, blender_environment


class Host:
    def __init__(self, studio=None, voice=None, demo=False):
        self.studio = studio or WorldQueue(backend.SESSIONS / 'demo' if demo else backend.SESSIONS)
        self.voice = voice or quest_voice.Voice()
        self.demo = demo
        self.selected = None
        self.draft = ''
        self.stopping = False
        self.live = QuestLive(self.studio)

    def snapshot(self):
        live_state = self.live.state()
        rows = [{key: row[key] for key in ('id', 'settings', 'status', 'queue_position', 'eta_seconds') if key in row}
                for row in self.studio.catalogue()]
        microphones = quest_voice.devices()
        try:
            live_devices = desktop_voice.devices()
        except ValueError:
            live_devices = []
        session = self.studio.state(self.selected) if self.selected else None
        if session and session['status'] in backend.BUSY | {'queued', 'error', 'interrupted', 'cancelled'}:
            from streetlab.studio_logs import progress_details
            details = progress_details(self.studio.directory(self.selected), session)
            session['progress_log'] = details['records'][-80:]
            session['progress_updated_at'] = details['updated_at']
            session['progress_summary'] = details['cleanup_summary']
            if details['phase_label']:
                session['phase_label'] = details['phase_label']
        choices, selected = model_choices()
        return {'type': 'state', 'worlds': rows,
                'session': session, **live_state,
                'live_microphones': [r for r in live_devices if r['input']],
                'speakers': [r for r in live_devices if r['output']],
                'live_default_microphone': preferred(live_devices, 'input'),
                'default_speaker': preferred(live_devices, 'output'),
                'models': [{'label': k, 'id': v} for k, v in choices.items()],
                'default_model': choices[selected], 'microphones': microphones,
                'default_microphone': quest_voice.preferred_device(microphones),
                'voice_ready': quest_voice.ready(), 'recording': self.voice.recording,
                'draft': self.draft, 'demo': self.demo}

    def command(self, action, payload):
        if self.stopping:
            raise ValueError('アプリを終了しています。')
        if not isinstance(payload, dict):
            raise ValueError('入力を確認してください。')
        if action == 'create':
            self.live.finish()
            self.voice.close_device()
            self.voice.chunks.clear()
            method = payload.get('input_method', 'conversation')
            state = self.studio.create({**payload, 'mode': 'demo' if self.demo else 'live',
                                        'chat_mode': 'hpc' if method == 'conversation' and not self.demo else 'guided'})
            self.selected = state['id']
            self.draft = ''
            return {'session': state}
        if action == 'select':
            self.live.finish()
            state = self.studio.reopen(payload['id'])
            self.selected = state['id']
            self.draft = ''
            return {'session': state}
        if action == 'voice_prepare':
            quest_voice.install()
            return {'voice_ready': True}
        if action == 'record_start':
            self.voice.start(payload['device'])
            return {'recording': True}
        if action == 'record_stop':
            self.draft = self.voice.stop()
            return {'draft': self.draft}
        if action == 'record_cancel':
            self.voice.close_device()
            self.voice.chunks.clear()
            return {'recording': False}
        if not self.selected:
            raise ValueError('世界を選んでください。')
        if action == 'live_start':
            if self.demo:
                raise ValueError('音声会話は通常のprague-questで利用してください。')
            self.voice.close_device()
            self.voice.chunks.clear()
            self.live.start(self.selected, payload.get('microphone'), payload.get('speaker'))
            return self.live.state()
        if action == 'live_stop':
            self.live.stop()
            return self.live.state()
        if action == 'chat':
            state = self.studio.state(self.selected)
            method = state['settings'].get('input_method')
            text = payload.get('text', '')
            result = self.studio.input(self.selected, text) if method == 'direct' else self.studio.chat(self.selected, text)
            self.draft = ''
            return {'session': result}
        if action in {'prepare', 'generate'}:
            self.live.finish()
            if action == 'prepare' and not any(m['role']=='user' and m['content'].strip()
                                              for m in self.studio.state(self.selected)['messages']):
                raise ValueError('どんな世界に行きたいか、会話または入力で教えてください。')
            return {'session': self.studio.enqueue(self.selected, action, payload)}
        if action == 'cancel':
            return {'session': self.studio.cancel(self.selected)}
        if action == 'key':
            _, key = backend.validate_settings({**self.studio.session(self.selected)['settings'], 'api_key': payload.get('key', '')})
            self.studio.keys[self.selected] = key
            return {}
        if action == 'enter':
            self.live.finish()
            self.voice.close_device()
            self.voice.chunks.clear()
            state = self.studio.state(self.selected)
            if state['status'] != 'ready':
                raise ValueError('世界の完成を待ってください。')
            path = Path(state['blend']).resolve(strict=True)
            if path.suffix.lower() != '.blend' or not path.is_relative_to((backend.ROOT / 'outputs').resolve()):
                raise ValueError('世界の保存先を確認してください。')
            # The same Blender process opens the world; don't start another XR session.
            return {'enter_world': str(path)}
        raise ValueError('不明な操作です。')

    def close(self):
        self.stopping = True
        try:
            self.live.finish()
        except ValueError:
            self.live.stop()
        self.voice.close_device()
        for identifier, _action, _data in list(self.studio.waiting):
            self.studio.cancel(identifier)
        for identifier, process in list(self.studio.processes.items()):
            if process.poll() is None:
                self.studio.cancel(identifier)
        self.studio.keys.clear()


def stop_child(child):
    """Only stop the Blender started by this app, never unrelated processes."""
    if child.poll() is None:
        child.terminate()
    try:
        child.wait(timeout=5)
    except subprocess.TimeoutExpired:
        child.kill()
        child.wait(timeout=5)


def run_attempt(blender, folder, log, demo=False):
    """No studio, microphone enumeration or generation until XR confirms ready."""
    import threading
    startup = Startup(blender)
    report_path = folder / 'quest-startup.json'
    startup.save(report_path)
    log.write('Blender executable: ' + str(blender) + '\n')
    log.flush()
    child = subprocess.Popen(blender_command(blender, backend.CODE_DIR / 'quest_blender.py'),
                             cwd=backend.ROOT, env=blender_environment(os.environ),
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
                             text=True, encoding='utf-8', errors='replace', bufsize=1,
                             creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
    incoming, commands, results = queue.Queue(), queue.Queue(), queue.Queue()

    def read_messages():
        for line in child.stdout:
            try:
                message = decode(line)
                if message:
                    incoming.put(message)
                else:
                    log.write(line)
                    if 'OpenXR error value:' in line:
                        incoming.put({'type': 'xr_log', 'line': line})
            except ValueError:
                log.write('Invalid UI message\n')
    reader = threading.Thread(target=read_messages, daemon=True)
    reader.start()

    def send(message):
        child.stdin.write(encode(message))
        child.stdin.flush()

    host = None
    busy, last_state, auto_stopping = False, 0, False
    deadline = time.monotonic() + 35
    try:
        with ThreadPoolExecutor(max_workers=1) as executor:
            while child.poll() is None and startup.phase != 'failed':
                for _ in range(200):
                    try:
                        message = incoming.get_nowait()
                    except queue.Empty:
                        break
                    if message.get('type') == 'xr_status':
                        startup.update(message)
                        startup.save(report_path)
                    elif message.get('type') == 'xr_log':
                        startup.observe_log(message['line'])
                    elif startup.ready and message.get('action'):
                        commands.put(message)
                if startup.phase == 'failed':
                    break
                if not startup.ready:
                    if time.monotonic() > deadline:
                        startup.fail('VR起動の確認がタイムアウトしました。', 'connect')
                    time.sleep(.05)
                    continue
                if host is None:
                    host = Host(demo=demo)
                try:
                    response = results.get_nowait()
                    busy = False
                    send(response)
                except queue.Empty:
                    pass
                if not busy:
                    try:
                        command = commands.get_nowait()
                    except queue.Empty:
                        command = None
                    if command:
                        busy = True

                        def process(command=command):
                            response = {'type': 'reply', 'id': command.get('id')}
                            try:
                                response['result'] = host.command(command.get('action'), command.get('payload', {}))
                            except Exception as error:
                                response['error'] = str(error) if isinstance(error, ValueError) else f'処理できませんでした（{type(error).__name__}）。設定を確認してください。'
                            results.put(response)
                        executor.submit(process)
                host.live.poll()
                host.studio.dispatch()
                if host.voice.recording and time.monotonic() - host.voice.started > 60 and not busy and not auto_stopping:
                    commands.put({'id': 'auto-stop', 'action': 'record_stop', 'payload': {}})
                    auto_stopping = True
                if not host.voice.recording:
                    auto_stopping = False
                if time.monotonic() - last_state > 1:
                    send({**host.snapshot(), 'busy': busy})
                    last_state = time.monotonic()
                time.sleep(.05)
    except (BrokenPipeError, OSError):
        if not startup.ready:
            startup.fail('Blenderとの起動確認が中断されました。', 'connect')
    finally:
        if host is not None:
            host.close()
        stop_child(child)
        reader.join(timeout=2)
        # stderr is separate from the protocol; catch its native XR error code.
        log.flush()
        for line in Path(log.name).read_text(encoding='utf-8', errors='replace').splitlines():
            startup.observe_log(line)
        if not startup.ready and startup.phase != 'failed':
            startup.fail('BlenderがVR接続を確認する前に終了しました。', 'connect')
        startup.save(report_path)
        child.stdin.close()
        child.stdout.close()
    return startup


def main(argv=None):
    from streetlab.studio_desktop import instance_lock
    from streetlab.sky_cleanup import find_blender
    import ctypes
    parser = argparse.ArgumentParser()
    parser.add_argument('--demo', action='store_true')
    args = parser.parse_args(argv)
    executable = Path(sys.executable).with_name('python.exe')
    if executable.is_file():
        sys.executable = str(executable)
    folder = backend.ROOT / 'outputs/studio'
    folder.mkdir(parents=True, exist_ok=True)
    if sys.stdout is None:
        sys.stdout = sys.stderr = (folder / f'quest-host-{os.getpid()}.log').open('a', encoding='utf-8', buffering=1)
    try:
        with instance_lock(folder):
            attempt = 0
            while True:
                attempt += 1
                with (folder / f'quest-{os.getpid()}-{attempt}.log').open('a', encoding='utf-8', buffering=1) as log:
                    startup = run_attempt(find_blender(), folder, log, demo=args.demo)
                if startup.ready:
                    return 0
                # Retry is explicit, and does not touch global Meta/Windows settings.
                if ctypes.windll.user32.MessageBoxW(None, startup.explanation(), 'prague — VR接続', 0x15) != 4:
                    return 1
    except Exception as error:
        text = str(error) if isinstance(error, ValueError) else f'起動できませんでした（{type(error).__name__}）。outputs\\studio のログを確認してください。'
        ctypes.windll.user32.MessageBoxW(None, text, 'prague', 0x10)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
