"""Launch configuration and startup state, independent of Blender and devices."""
import json
from pathlib import Path
import re

BUILD = '2026-11-24-integrated-ab-records'
ERROR_CODE = re.compile(r'OpenXR error value:\s*(-?\d+)', re.IGNORECASE)
PHASES = {'launching', 'configuring', 'connecting', 'ready', 'failed'}
DETAIL_FIELDS = {'blender_version', 'blender_executable', 'gpu_backend', 'vr_addon_enabled',
                 'camera_configured', 'viewport_configured', 'tracking_configured', 'error', 'stage'}


def blender_command(executable, script):
    # Select the backend for this process, without altering user preferences.
    return [str(executable), '--factory-startup', '--disable-autoexec',
            '--gpu-backend', 'opengl', '--python-exit-code', '1', '--python', str(script)]


def blender_environment(source):
    environment = {key: value for key, value in source.items()
                   if not any(part in key.upper() for part in ('KEY', 'TOKEN', 'SECRET', 'PASSWORD'))
                   and not key.startswith(('WORLD_LABS_', 'LLM_', 'LIGHTING_', 'OPENAI_'))}
    environment.update(PYTHONUTF8='1', PYTHONIOENCODING='utf-8')
    return environment


class Startup:
    def __init__(self, executable):
        self.phase = 'launching'
        self.code = None
        self.details = {'blender_executable': str(executable)}

    @property
    def ready(self):
        return self.phase == 'ready'

    def observe_log(self, line):
        match = ERROR_CODE.search(line)
        if match:
            self.code = int(match.group(1))

    def update(self, message):
        phase = message.get('phase')
        if phase not in PHASES or self.phase == 'failed':
            return
        # A menu packet, or a ready message without starting XR, is insufficient.
        if phase == 'ready' and self.phase != 'connecting':
            return
        self.phase = phase
        self.details.update({key: message[key] for key in DETAIL_FIELDS if key in message})

    def fail(self, error, stage=None):
        self.phase = 'failed'
        self.details['error'] = error
        if stage:
            self.details['stage'] = stage

    def report(self):
        return {'build': BUILD, 'phase': self.phase, 'openxr_error_code': self.code,
                **self.details}

    def save(self, path):
        path = Path(path)
        temporary = path.with_suffix('.tmp')
        temporary.write_text(json.dumps(self.report(), ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        temporary.replace(path)

    def explanation(self):
        if self.code == -51:
            reason = ('OpenXRの接続開始に失敗しました（-51）。\n'
                      'Blender側の設定だけで解消するとは限りません。\n'
                      'Horizon Linkで「ヘッドセット未接続」と表示される場合は、'
                      'Quest内からQuest Linkを開始してください。')
        elif self.details.get('stage') == 'configure':
            reason = 'BlenderのVR設定を完了できませんでした。VR Scene Inspectionの読み込みとカメラ設定を確認してください。'
        else:
            reason = ('VR接続の開始を確認できませんでした。\n'
                      'Horizon LinkとQuest内のQuest Linkの接続状態を確認してください。')
        return (reason + '\n\nBlender: ' + self.details['blender_executable'] +
                '\n\n接続できたら「再試行」を押してください。\n'
                '詳しい結果: outputs\\studio\\quest-startup.json')
