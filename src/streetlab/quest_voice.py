"""Explicit-start Windows microphone capture, local Japanese ASR, no audio uploads."""
import ctypes as ct
from ctypes import wintypes
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

from streetlab.paths import ROOT

MODEL_DIR = ROOT / 'outputs/studio/voice-model'
SAMPLE_RATE = 16000


class WaveCaps(ct.Structure):
    _fields_ = [('mid', wintypes.WORD), ('pid', wintypes.WORD), ('version', wintypes.DWORD),
                ('name', wintypes.WCHAR * 32), ('formats', wintypes.DWORD),
                ('channels', wintypes.WORD), ('reserved', wintypes.WORD)]


class WaveFormat(ct.Structure):
    _fields_ = [('tag', wintypes.WORD), ('channels', wintypes.WORD), ('rate', wintypes.DWORD),
                ('bytes_per_second', wintypes.DWORD), ('block', wintypes.WORD),
                ('bits', wintypes.WORD), ('extra', wintypes.WORD)]


class WaveHeader(ct.Structure):
    _fields_ = [('data', ct.c_void_p), ('length', wintypes.DWORD), ('recorded', wintypes.DWORD),
                ('user', ct.c_size_t), ('flags', wintypes.DWORD), ('loops', wintypes.DWORD),
                ('next', ct.c_void_p), ('reserved', ct.c_size_t)]


def winmm():
    if os.name != 'nt':
        raise ValueError('音声入力にはWindowsが必要です。')
    library = ct.WinDLL('winmm')
    library.waveInOpen.argtypes = [ct.POINTER(ct.c_void_p), ct.c_uint, ct.POINTER(WaveFormat), ct.c_size_t, ct.c_size_t, ct.c_uint]
    for name in ('waveInPrepareHeader', 'waveInAddBuffer', 'waveInUnprepareHeader'):
        getattr(library, name).argtypes = [ct.c_void_p, ct.POINTER(WaveHeader), ct.c_uint]
    for name in ('waveInStart', 'waveInStop', 'waveInReset', 'waveInClose'):
        getattr(library, name).argtypes = [ct.c_void_p]
    return library


def devices():
    library = winmm()
    rows = []
    for index in range(library.waveInGetNumDevs()):
        caps = WaveCaps()
        if library.waveInGetDevCapsW(index, ct.byref(caps), ct.sizeof(caps)) == 0:
            rows.append({'id': index, 'name': caps.name})
    return rows


def preferred_device(rows):
    return next((row['id'] for row in rows if any(word in row['name'].lower() for word in ('oculus', 'quest', 'meta'))),
                rows[0]['id'] if rows else None)


def ready():
    return bool(importlib.util.find_spec('faster_whisper') and
                all((MODEL_DIR / name).is_file() for name in ('model.bin', 'config.json', 'tokenizer.json')))


def install():
    """Called only by the user's explicit VR 'prepare voice' button."""
    environment = os.environ.copy()
    environment.pop('ATLAS_API_KEY', None)
    result = subprocess.run([sys.executable, '-m', 'pip', 'install', '--disable-pip-version-check',
                             '--index-url', 'https://pypi.org/simple', 'faster-whisper>=1.1,<2'],
                            env=environment, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
    if result.returncode:
        raise ValueError('音声認識の導入に失敗しました。ネットワーク接続を確認してください。')
    from faster_whisper.utils import download_model
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    download_model('base', output_dir=str(MODEL_DIR))
    if not ready():
        raise ValueError('音声認識モデルを準備できませんでした。')


class Voice:
    def __init__(self):
        self.handle = None
        self.headers = []
        self.buffers = []
        self.chunks = []
        self.stop_event = threading.Event()
        self.thread = None
        self.model = None
        self.started = 0
        self.next_index = 0

    @property
    def recording(self):
        return self.handle is not None

    def start(self, device):
        if self.recording:
            raise ValueError('すでに録音中です。')
        if not ready():
            raise ValueError('先に「音声を準備」を選んでください。')
        if device not in {row['id'] for row in devices()}:
            raise ValueError('マイクを選び直してください。Quest Linkの接続も確認してください。')
        self.api = winmm()
        handle = ct.c_void_p()
        format = WaveFormat(1, 1, SAMPLE_RATE, SAMPLE_RATE * 2, 2, 16, 0)
        if self.api.waveInOpen(ct.byref(handle), device, ct.byref(format), 0, 0, 0):
            raise ValueError('マイクを開けません。接続・Windowsのマイク許可を確認してください。')
        self.handle = handle
        self.chunks, self.headers, self.buffers = [], [], []
        self.stop_event.clear()
        self.next_index = 0
        try:
            for _ in range(8):
                buffer = ct.create_string_buffer(SAMPLE_RATE // 2)
                header = WaveHeader(ct.addressof(buffer), len(buffer), 0, 0, 0, 0, None, 0)
                if self.api.waveInPrepareHeader(handle, ct.byref(header), ct.sizeof(header)):
                    raise ValueError('マイクの録音準備に失敗しました。')
                self.buffers.append(buffer)
                self.headers.append(header)
                if self.api.waveInAddBuffer(handle, ct.byref(header), ct.sizeof(header)):
                    raise ValueError('録音バッファを準備できませんでした。')
            if self.api.waveInStart(handle):
                raise ValueError('録音を開始できませんでした。')
            self.started = time.monotonic()
            self.thread = threading.Thread(target=self.collect, daemon=True)
            self.thread.start()
        except Exception:
            self.close_device()
            raise

    def collect(self):
        while not self.stop_event.is_set():
            header = self.headers[self.next_index]
            if header.flags & 1:
                self.chunks.append(ct.string_at(header.data, header.recorded))
                header.recorded = 0
                self.api.waveInAddBuffer(self.handle, ct.byref(header), ct.sizeof(header))
                self.next_index = (self.next_index + 1) % len(self.headers)
            else:
                self.stop_event.wait(.01)

    def close_device(self):
        if self.handle is None:
            return
        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout=3)
            if self.thread.is_alive():
                raise ValueError('録音の終了を待っています。')
        self.api.waveInStop(self.handle)
        self.api.waveInReset(self.handle)
        for step in range(len(self.headers)):
            header = self.headers[(self.next_index + step) % len(self.headers)]
            if header.recorded:
                self.chunks.append(ct.string_at(header.data, header.recorded))
        for header in self.headers:
            self.api.waveInUnprepareHeader(self.handle, ct.byref(header), ct.sizeof(header))
        self.api.waveInClose(self.handle)
        self.handle = None
        self.headers, self.buffers = [], []
        self.thread = None

    def stop(self):
        if not self.recording:
            raise ValueError('録音中ではありません。')
        self.close_device()
        data = b''.join(self.chunks)
        self.chunks.clear()
        if len(data) < SAMPLE_RATE // 2:
            raise ValueError('音声が短すぎます。もう一度話してください。')
        import numpy as np
        if self.model is None:
            from faster_whisper import WhisperModel
            self.model = WhisperModel(str(MODEL_DIR), device='cpu', compute_type='int8', local_files_only=True)
        samples = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768
        segments, _info = self.model.transcribe(samples, language='ja', beam_size=3, vad_filter=False,
                                                condition_on_previous_text=False)
        text = ''.join(segment.text for segment in segments).strip()
        if not text:
            raise ValueError('音声を認識できませんでした。もう一度話してください。')
        return text
