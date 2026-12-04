"""Switch anonymous A/B scenes in one Blender/OpenXR session, without saving."""
import argparse
import json
from pathlib import Path
import sys
import time

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from streetlab.production_studio import read, save
from streetlab.blender_vr_quality import configure
from streetlab.blender_presentation import configure_lighting_delivery
from streetlab.studio_viewer_blender import view_context, configure_xr_view


def load_world(path, name, label):
    """Load only the selected scene; release the previous scene and unused textures."""
    previous = list(bpy.data.scenes)
    with bpy.data.libraries.load(str(path), link=False) as (source, target):
        if name not in source.scenes:
            raise ValueError('Evaluation scene missing')
        target.scenes = [name]
    scene = target.scenes[0]
    if not scene or not scene.camera:
        raise ValueError('Evaluation viewpoint missing')
    for window in bpy.context.window_manager.windows:
        window.scene = scene
    # This also works in a background self-check with no XR instance.
    bpy.context.window.scene = scene
    for old in previous:
        bpy.data.scenes.remove(old)
    bpy.data.orphans_purge(do_local_ids=True, do_linked_ids=False, do_recursive=True)
    scene.name = label
    configure(scene)
    configure_lighting_delivery(scene)
    return scene


class Session:
    def __init__(self, directory, mode):
        self.directory, self.mode = Path(directory), mode
        self.current = None
        self.phase = 'idle'
        self.deadline = None
        self.xr_started = False

    def status(self, phase, message):
        self.phase = phase
        request = self.current or {}
        quality = json.loads(bpy.context.scene.get('prague_vr_quality', '{}'))
        save(self.directory / 'display-status.json', {'id': request.get('id'), 'label': request.get('label'),
            'status': phase, 'message': message, 'display_settings': quality})

    def load(self, request):
        self.current = request
        self.status('loading', request['label'] + 'を読み込んでいます…')
        scene = load_world(Path(request['world']), request['scene'], request['label'])
        if self.mode == 'vr':
            import addon_utils
            if not bpy.app.build_options.xr_openxr:
                raise RuntimeError('OpenXR unavailable')
            addon_utils.enable('viewport_vr_preview', default_set=False, persistent=False)
            if not addon_utils.check('viewport_vr_preview')[1]:
                raise RuntimeError('VR Scene Inspection unavailable')
            configure_xr_view()
            context = view_context()
            with bpy.context.temp_override(**context):
                if bpy.types.XrSessionState.is_running(bpy.context):
                    result = bpy.ops.wm.xr_navigation_reset()
                    if 'CANCELLED' in result:
                        raise RuntimeError('XR navigation reset failed')
                else:
                    result = bpy.ops.wm.xr_session_toggle()
                    if 'CANCELLED' in result:
                        raise RuntimeError('XR session failed')
            self.deadline = time.monotonic() + 30
            self.status('connecting', request['label'] + 'のVR表示を準備しています…')
        else:
            self.status('warming', request['label'] + 'の表示を準備しています…')
        # Let at least two redraws happen before recording an exposure.
        self.redraws = 0
        self.not_before = time.monotonic() + 1.0
        for screen in bpy.data.screens:
            for area in screen.areas:
                area.tag_redraw()
        return scene

    def poll(self):
        try:
            request = read(self.directory / 'display-command.json')
            if request.get('action') == 'close':
                bpy.ops.wm.quit_blender()
                return None
            if not self.current or request['id'] != self.current['id']:
                self.load(request)
                return .25
            if self.phase in {'warming', 'connecting'}:
                self.redraws += 1
                live = self.mode == 'desktop' or bpy.types.XrSessionState.is_running(bpy.context)
                if live and self.redraws >= 2 and time.monotonic() >= self.not_before:
                    self.xr_started = self.mode == 'vr'
                    self.status('running', self.current['label'] + 'を表示中')
                elif self.mode == 'vr' and time.monotonic() > self.deadline:
                    self.status('error', 'VRを開始できませんでした。Steam Link・SteamVRとOpenXRの接続を確認してください。')
            elif self.phase == 'running' and self.xr_started and not bpy.types.XrSessionState.is_running(bpy.context):
                self.status('error', 'VR接続が終了しました。表示を閉じ、接続後にもう一度A・Bを選んでください。')
        except Exception as error:
            print('Evaluation display failed:', type(error).__name__, flush=True)
            self.status('error', '世界を表示できませんでした（' + type(error).__name__ + '）。表示を閉じ、評価フォルダとVR接続を確認してください。')
        return .25


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--trial', type=Path, required=True)
    parser.add_argument('--mode', choices=('desktop', 'vr'), required=True)
    args = parser.parse_args(sys.argv[sys.argv.index('--') + 1:])
    if bpy.app.background:
        raise RuntimeError('Evaluation display needs a Blender window')
    session = Session(args.trial, args.mode)
    bpy.app.timers.register(session.poll, first_interval=1)
