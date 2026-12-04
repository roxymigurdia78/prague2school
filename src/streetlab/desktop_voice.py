"""Explicit-start PC microphone and speaker conversation using GPT-Live.

Only transcript fragments are saved by the studio. Audio stays in bounded RAM buffers.
Protocol: https://developers.openai.com/api/docs/guides/voice-websockets
"""
from __future__ import annotations

import base64
import json
import math
import os
from pathlib import Path
import queue
import threading
import time
import uuid

from streetlab.paths import ROOT

RATE = 24000
URL = 'wss://api.openai.com/v1/live/sessions'
KEYS = ('OPENAI_API_KEY', 'OPENAI_LIVE_MODEL', 'OPENAI_LIVE_VOICE')


def settings(path=None):
    values = {}
    path = Path(path) if path is not None else ROOT / '.env'
    if path.is_file():
        for line in path.read_text(encoding='utf-8-sig').splitlines():
            name, sep, value = line.partition('=')
            if sep and name.strip() in KEYS:
                values[name.strip()] = value.strip().strip('"\'')
    values.update({key: os.environ[key].strip() for key in KEYS if key in os.environ})
    return values


def devices():
    try:
        import sounddevice as sd
        return [{'id': i, 'name': row['name'], 'input': row['max_input_channels'] > 0,
                 'output': row['max_output_channels'] > 0}
                for i, row in enumerate(sd.query_devices())]
    except ImportError:
        raise ValueError('音声ライブラリがありません。pragueの依存ライブラリを更新してください。') from None
    except Exception:
        raise ValueError('マイク・スピーカーを確認できません。Windowsの音声設定を確認してください。') from None


def session_config(config, messages):
    from streetlab.production_studio import conversation_prompt
    history = [{'type': 'message', 'role': m['role'], 'content': [
        {'type': 'output_text' if m['role'] == 'assistant' else 'input_text', 'text': m['content']}]}
        for m in messages if m.get('role') in {'user', 'assistant'} and m.get('content')]
    history.append({'type': 'message', 'role': 'developer', 'content': [{'type': 'input_text',
        'text': '日本語で今すぐ短く挨拶してから聞き役になってください。履歴があればその続きを、なければ「どんな世界に行ってみたいですか？」と尋ねてください。'}]})
    return {'model': config.get('OPENAI_LIVE_MODEL') or 'gpt-live-1.1',
            'instructions': conversation_prompt() + '\n日本語の音声で短く話します。希望を聞く会話に専念し、外部の処理は依頼しません。',
            'input': history, 'audio': {'format': {'type': 'audio/pcm', 'rate': RATE},
                                       'output': {'voice': config.get('OPENAI_LIVE_VOICE') or 'marin'}},
            'delegation': {'type': 'client'}, 'store': False}


def transcript_messages(segments):
    """Order by the server timeline, never by network arrival or guessed turn-end events."""
    messages = []
    ordered = sorted(enumerate(segments), key=lambda pair: (pair[1]['start_ms'], pair[0]))
    for _, row in ordered:
        role = row['role']
        if messages and messages[-1]['role'] == role:
            messages[-1]['content'] += row['delta']
        else:
            messages.append({'role': role, 'content': row['delta']})
    return messages


def resample(data, source, target):
    if source == target:
        return data
    import numpy as np
    from scipy.signal import resample_poly
    divisor = math.gcd(source, target)
    values = np.frombuffer(data, dtype='<i2').astype(np.float32)
    samples = resample_poly(values, target // divisor, source // divisor)
    return np.clip(np.rint(samples), -32768, 32767).astype('<i2').tobytes()


class Audio:
    def __init__(self, microphone=None, speaker=None):
        self.microphone, self.speaker = microphone, speaker
        self.input = queue.Queue(maxsize=100)
        self.output = bytearray()
        self.lock = threading.Lock()
        self.streams = []
        self.fault = threading.Event()

    def check(self):
        import sounddevice as sd
        self.input_rate = round(sd.query_devices(self.microphone, 'input')['default_samplerate'])
        self.output_rate = round(sd.query_devices(self.speaker, 'output')['default_samplerate'])
        sd.check_input_settings(device=self.microphone, channels=1, dtype='int16', samplerate=self.input_rate)
        sd.check_output_settings(device=self.speaker, channels=1, dtype='int16', samplerate=self.output_rate)

    def capture(self, data, frames, timing, status):
        if status:
            self.fault.set()
        try:
            self.input.put_nowait(bytes(data))
        except queue.Full:
            self.fault.set()

    def playback(self, data, frames, timing, status):
        if status.output_underflow:
            self.fault.set()
        length = len(data)
        with self.lock:
            count = min(length, len(self.output))
            data[:count] = self.output[:count]
            del self.output[:count]
        data[count:] = bytes(length - count)

    def start(self):
        import sounddevice as sd
        try:
            self.streams.append(sd.RawOutputStream(device=self.speaker, channels=1, dtype='int16',
                samplerate=self.output_rate, blocksize=round(self.output_rate / 50), callback=self.playback))
            self.streams.append(sd.RawInputStream(device=self.microphone, channels=1, dtype='int16',
                samplerate=self.input_rate, blocksize=round(self.input_rate / 50), callback=self.capture))
            for stream in self.streams:
                stream.start()
        except Exception:
            self.close()
            raise ValueError('マイク・スピーカーを開けません。接続とWindowsのマイク許可を確認してください。') from None

    def play(self, data):
        raw = resample(data, RATE, self.output_rate)
        with self.lock:
            if len(self.output) + len(raw) > self.output_rate * 2 * 15:
                raise ValueError('音声の再生が追いつきません。出力機器を確認して会話を再開してください。')
            self.output.extend(raw)

    def read(self):
        if self.fault.is_set():
            raise ValueError('音声の入出力が途切れました。機器の接続を確認して会話を再開してください。')
        try:
            return resample(self.input.get_nowait(), self.input_rate, RATE)
        except queue.Empty:
            return None

    def close(self):
        for stream in self.streams:
            try:
                stream.abort()
                stream.close()
            except Exception:
                pass
        self.streams = []
        with self.lock:
            self.output.clear()
        while not self.input.empty():
            try:
                self.input.get_nowait()
            except queue.Empty:
                break


def error_message(code=None, status=None):
    if status == 401 or code in {'invalid_api_key', 'authentication_error'}:
        return 'OpenAIのAPIキー認証に失敗しました。OPENAI_API_KEYを確認してください。'
    if status == 403:
        return 'GPT-Liveの利用が許可されていません。OpenAIのプロジェクト権限を確認してください。'
    if status == 404 or code in {'model_not_found', 'unsupported_model'}:
        return 'GPT-Liveのモデルを利用できません。OPENAI_LIVE_MODELと利用権限を確認してください。'
    if status == 429 or code in {'insufficient_quota', 'rate_limit_exceeded'}:
        return 'OpenAI APIの残高または利用上限を確認してください。時間を置いて会話を再開できます。'
    if status and status >= 500:
        return 'OpenAIの音声サーバーが応答できません。時間を置いて会話を再開してください。'
    return '音声APIとの通信に失敗しました。接続とGPT-Liveの設定を確認してください。'


class LiveConversation:
    def __init__(self, messages, microphone=None, speaker=None, config=None):
        self.config = dict(config) if config is not None else settings()
        self.messages = list(messages)
        self.audio = Audio(microphone, speaker)
        self.events = queue.Queue()
        self.stop_event = threading.Event()
        self.thread = None
        self.run_id = str(uuid.uuid4())

    @property
    def running(self):
        return bool(self.thread and self.thread.is_alive())

    def start(self):
        if self.running:
            raise ValueError('すでに会話中です。')
        if not self.config.get('OPENAI_API_KEY'):
            raise ValueError('OpenAIのAPIキーがありません。.envのOPENAI_API_KEYを設定してください。Atlasのキーとは別です。')
        try:
            import websockets.sync.client
            self.audio.check()
        except ImportError:
            raise ValueError('音声ライブラリがありません。pragueの依存ライブラリを更新してください。') from None
        except Exception:
            raise ValueError('使用できるマイク・スピーカーがありません。Windowsの音声設定を確認してください。') from None
        self.stop_event.clear()
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_event.set()

    def run(self):
        from websockets.sync.client import connect
        ready = False
        finalized = False
        closing = None
        try:
            with connect(URL, additional_headers={'Authorization': 'Bearer ' + self.config['OPENAI_API_KEY']},
                         open_timeout=20, close_timeout=2, max_size=2 * 1024 * 1024) as socket:
                if self.stop_event.is_set():
                    return
                socket.send(json.dumps({'type': 'session.start', 'session': session_config(self.config, self.messages)}))
                startup = time.monotonic() + 30
                while True:
                    if self.stop_event.is_set() and closing is None:
                        self.audio.close()
                        socket.send(json.dumps({'type': 'session.close'}))
                        closing = time.monotonic() + 15
                    if closing is not None and time.monotonic() >= closing:
                        raise ValueError('音声接続を終了しましたが、最後の応答を受け取れませんでした。表示された会話を確認してください。')
                    if not ready and closing is None and time.monotonic() > startup:
                        raise ValueError('音声APIの接続開始が時間切れになりました。会話を再開してください。')
                    if ready and closing is None:
                        for _ in range(5):
                            chunk = self.audio.read()
                            if chunk is None:
                                break
                            socket.send(json.dumps({'type': 'session.input_audio.append',
                                'audio': base64.b64encode(chunk).decode('ascii')}))
                    try:
                        event = json.loads(socket.recv(timeout=.02))
                    except TimeoutError:
                        continue
                    kind = event.get('type')
                    if kind == 'session.started' and not ready:
                        ready = True
                        if closing is None:
                            self.audio.start()
                            self.events.put({'type': 'ready'})
                    elif kind == 'session.output_audio.delta' and closing is None:
                        self.audio.play(base64.b64decode(event['delta'], validate=True))
                    elif kind in {'session.input_transcript.delta', 'session.output_transcript.delta'}:
                        self.events.put({'type': 'transcript', 'role': 'user' if kind == 'session.input_transcript.delta' else 'assistant',
                            **{key: event[key] for key in ('event_id', 'delta', 'start_ms', 'end_ms')}})
                    elif kind == 'session.delegation.created' and closing is None:
                        socket.send(json.dumps({'type': 'session.instructions.append',
                            'delegation_id': event['delegation']['id'],
                            'content': 'このアプリでは希望する世界・季節・時間帯を聞く会話だけを行います。生成や条件抽出は利用者がボタンで開始します。'}))
                    elif kind == 'error':
                        raise ValueError(error_message(event.get('error', {}).get('code')))
                    elif kind == 'session.closed':
                        finalized = True
                        break
        except Exception as exc:
            # Never surface arbitrary SDK/server messages, bodies, headers or API keys.
            if isinstance(exc, ValueError) and str(exc).startswith(('音声接続を終了', '音声APIの接続開始', 'マイク・スピーカーを開けません',
                    '音声の再生が追いつきません', '音声の入出力が途切れました', 'OpenAI', 'GPT-Live', '音声APIとの通信')):
                message = str(exc)
            else:
                message = error_message(status=getattr(getattr(exc, 'response', None), 'status_code', None))
            self.events.put({'type': 'error', 'message': message})
        finally:
            self.audio.close()
            self.events.put({'type': 'closed', 'finalized': finalized})
