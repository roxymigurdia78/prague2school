"""In-headset prague UI and world viewer. Run by quest_host, not as an add-on."""
import argparse
import json
import math
from pathlib import Path
import queue
import sys
import threading
import time

import bpy
from mathutils import Quaternion, Vector

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from streetlab.quest_protocol import encode, decode, panel_hit
from streetlab.blender_presentation import configure_lighting_delivery
from streetlab import quest_xr_blender

for stream in (sys.stdin, sys.stdout):
    if hasattr(stream, 'reconfigure'):
        stream.reconfigure(encoding='utf-8', errors='replace')

PROFILE = '/interaction_profiles/oculus/touch_controller'
HANDS = ['/user/hand/left', '/user/hand/right']
UI = None


class PRAGUE_OT_input(bpy.types.Operator):
    bl_idname = 'wm.prague_input'
    bl_label = 'prague controller input'

    def execute(self, context):
        return {'FINISHED'}


def action_configuration(context):
    """Own action set; no Blender editor actions are assigned to menu clicks."""
    state = bpy.context.window_manager.xr_session_state
    if not state:
        return
    actionmap = state.actionmaps.new(state, 'prague', True)
    for name, grip in [('grip_pose', True), ('aim_pose', False)]:
        item = actionmap.actionmap_items.new(name, True)
        item.type = 'POSE'
        item.pose_is_controller_grip = grip
        item.pose_is_controller_aim = not grip
        for hand in HANDS:
            item.user_paths.new(hand)
        binding = item.bindings.new('oculus', True)
        binding.profile = PROFILE
        for _hand in HANDS:
            binding.component_paths.new('/input/grip/pose' if grip else '/input/aim/pose')
    for name, kind, hands, components in [
        ('select', 'FLOAT', HANDS, ['/input/trigger/value'] * 2),
        ('back', 'FLOAT', [HANDS[0]], ['/input/x/click']),
        ('move', 'VECTOR2D', [HANDS[0]], ['/input/thumbstick']),
        ('turn', 'VECTOR2D', [HANDS[1]], ['/input/thumbstick']),
    ]:
        item = actionmap.actionmap_items.new(name, True)
        item.type = kind
        item.op = 'wm.prague_input'
        item.op_mode = 'PRESS'
        for hand in hands:
            item.user_paths.new(hand)
        binding = item.bindings.new('oculus', True)
        binding.profile = PROFILE
        binding.threshold = .5
        for component in components:
            binding.component_paths.new(component)
    if not state.action_set_create(bpy.context, actionmap):
        raise RuntimeError('XR action set creation failed')
    for item in actionmap.actionmap_items:
        if not state.action_create(bpy.context, actionmap, item):
            raise RuntimeError('XR action creation failed: ' + item.name)
        for binding in item.bindings:
            if not state.action_binding_create(bpy.context, actionmap, item, binding):
                raise RuntimeError('XR controller binding failed: ' + item.name)
    state.controller_pose_actions_set(bpy.context, 'prague', 'grip_pose', 'aim_pose')
    state.active_action_set_set(bpy.context, 'prague')


def seconds_text(value):
    return '見積り更新中' if value is None else f'約 {max(1, math.ceil(value / 60))} 分'


def wrap(text, width=42, lines=6):
    result = []
    for paragraph in str(text).splitlines():
        while len(paragraph) > width:
            result.append(paragraph[:width])
            paragraph = paragraph[width:]
        result.append(paragraph)
    if len(result) > lines:
        return '\n'.join(result[-lines:])
    return '\n'.join(result)


class QuestUI:
    def __init__(self, self_test=False):
        self.self_test = self_test
        self.incoming = queue.Queue()
        self.state = {'worlds': [], 'models': [], 'microphones': [], 'voice_ready': False, 'recording': False}
        self.session = None
        self.page = 'start'
        self.form = {'world_name': '', 'minutes': 30, 'api_key': '', 'lighting_model': 'a_all_1000', 'input_method': 'voice'}
        self.draft = ''
        self.edit_field = None
        self.device = None
        self.device_chosen = False
        self.live_device = None
        self.speaker = None
        self.live_device_chosen = self.speaker_chosen = False
        self.log_offset = 0
        self.stop_live_when_idle = False
        self.shift = False
        self.list_offset = 0
        self.message = ''
        self.pending = {}
        self.sequence = 0
        self.objects = {}
        self.materials = {}
        self.rectangles = []
        self.last_pressed = [False, False]
        self.last_back = False
        self.last_turn = 0
        self.last_tick = time.monotonic()
        self.opened_scene = None
        self.hub = self.make_hub()
        self.font = None
        # Use Blender's bundled CJK font so Japanese also works on another PC.
        fonts = [Path(bpy.utils.system_resource('DATAFILES', path='fonts')) / 'Noto Sans CJK Regular.woff2',
                 Path('C:/Windows/Fonts/meiryo.ttc')]
        for font in fonts:
            if font.is_file():
                try:
                    self.font = bpy.data.fonts.load(str(font))
                    self.font.use_fake_user = True
                    break
                except RuntimeError:
                    continue
        self.draw()

    def material(self, name, color):
        if name in self.materials:
            return self.materials[name]
        mat = bpy.data.materials.new('prague_' + name)
        mat.use_fake_user = True
        mat.use_nodes = True
        nodes = mat.node_tree.nodes
        nodes.clear()
        out = nodes.new('ShaderNodeOutputMaterial')
        emit = nodes.new('ShaderNodeEmission')
        emit.inputs['Color'].default_value = (*color, 1)
        emit.inputs['Strength'].default_value = 1
        mat.node_tree.links.new(emit.outputs[0], out.inputs['Surface'])
        self.materials[name] = mat
        return mat

    def make_hub(self):
        scene = bpy.data.scenes.new('prague_hub')
        # Prefer Eevee for the menu. A loaded research scene retains its own engine.
        for engine in ('BLENDER_EEVEE', 'BLENDER_EEVEE_NEXT', 'CYCLES'):
            try:
                scene.render.engine = engine
                break
            except TypeError:
                continue
        scene.world = bpy.data.worlds.new('prague_black')
        scene.world.use_nodes = True
        scene.world.node_tree.nodes['Background'].inputs['Color'].default_value = (0, 0, 0, 1)
        scene.world.node_tree.nodes['Background'].inputs['Strength'].default_value = 0
        scene.view_settings.view_transform = 'Standard'
        camera = bpy.data.objects.new('prague_camera', bpy.data.cameras.new('prague_camera'))
        camera.location = (0, 0, 1.6)
        camera.rotation_euler = (math.pi / 2, 0, 0)
        scene.collection.objects.link(camera)
        scene.camera = camera
        if bpy.context.window:
            bpy.context.window.scene = scene
        return scene

    def label(self, text, x=-1.55, z=2.8, size=.065, color='white'):
        key = 'text_' + str(self.counter)
        self.counter += 1
        self.used.add(key)
        obj = self.objects.get(key)
        if obj is None:
            curve = bpy.data.curves.new(key, 'FONT')
            obj = bpy.data.objects.new(key, curve)
            self.hub.collection.objects.link(obj)
            self.objects[key] = obj
            if self.font:
                curve.font = self.font
        obj.data.body = str(text)
        obj.data.size = size
        obj.data.align_x = 'LEFT'
        obj.data.space_line = 1.25
        obj.rotation_euler = (math.pi / 2, 0, 0)
        obj.location = (x, 2.385, z)
        palette = {'white': (.8, .8, .8), 'muted': (.35, .35, .35), 'error': (.9, .4, .25)}
        mat = self.material(color, palette[color])
        if not obj.data.materials:
            obj.data.materials.append(mat)
        else:
            obj.data.materials[0] = mat
        return obj

    def button(self, action, text, x=0, z=1.6, width=1, height=.22, enabled=True, size=.065):
        key = 'button_' + str(self.counter)
        self.counter += 1
        self.used.add(key)
        obj = self.objects.get(key)
        if obj is None:
            mesh = bpy.data.meshes.new(key)
            mesh.from_pydata([(-.5, 0, -.5), (.5, 0, -.5), (.5, 0, .5), (-.5, 0, .5)], [], [(0, 1, 2, 3)])
            obj = bpy.data.objects.new(key, mesh)
            self.hub.collection.objects.link(obj)
            self.objects[key] = obj
            mesh.materials.append(self.material('button', (.055, .055, .055)))
        obj.location = (x, 2.4, z)
        obj.scale = (width, 1, height)
        self.label(text, x - width / 2 + .055, z + .018, size, 'white' if enabled else 'muted')
        if enabled:
            self.rectangles.append((action, x, z, width, height))

    def send(self, action, payload=None):
        if self.pending or self.state.get('busy'):
            self.message = '処理中です。'
            self.draw()
            return
        self.sequence += 1
        identifier = str(self.sequence)
        self.pending[identifier] = action
        if not self.self_test:
            sys.stdout.write(encode({'id': identifier, 'action': action, 'payload': payload or {}}))
            sys.stdout.flush()
        self.message = '準備中…' if action == 'voice_prepare' else '処理中…'
        self.draw()

    def read_host(self):
        for line in sys.stdin:
            try:
                data = decode(line)
                if data:
                    self.incoming.put(data)
            except ValueError:
                continue
        self.incoming.put({'type': 'disconnected'})

    def accept(self, packet):
        if packet['type'] == 'state':
            self.state = packet
            self.session = packet.get('session')
            if not self.live_device_chosen:
                self.live_device = packet.get('live_default_microphone')
            if not self.speaker_chosen:
                self.speaker = packet.get('default_speaker')
            if packet.get('demo') and self.form['input_method'] == 'voice':
                self.form['input_method'] = 'conversation'
            if not self.device_chosen:
                self.device = packet.get('default_microphone')
            if self.page == 'setup' and not self.form.get('lighting_model'):
                self.form['lighting_model'] = packet.get('default_model', 'a_all_1000')
            if self.page in {'conversation', 'progress', 'review'} and self.session:
                self.show_session()
        elif packet['type'] == 'reply':
            action = self.pending.pop(str(packet.get('id')), None)
            if packet.get('id') == 'auto-stop':
                action = 'record_stop'
            self.message = packet.get('error', '')
            if not packet.get('error'):
                result = packet.get('result', {})
                if result.get('session'):
                    self.session = result['session']
                    if action == 'chat':
                        self.draft = ''
                    if action == 'create':
                        self.form['api_key'] = ''
                        self.draft = ''
                    self.show_session()
                if 'draft' in result:
                    if self.page == 'keyboard' and self.edit_field == 'world_name':
                        self.form['world_name'] = result['draft'][:100]
                    else:
                        self.draft = result['draft']
                if result.get('enter_world'):
                    self.enter_world(result['enter_world'])
        elif packet['type'] == 'disconnected':
            self.message = 'PC側の処理が終了しました。アプリを開き直してください。'
        if self.stop_live_when_idle and not self.pending and not self.state.get('busy'):
            self.stop_live_when_idle = False
            self.send('live_stop')
        self.draw()

    def show_session(self):
        status = self.session['status']
        if status == 'prepared':
            self.page = 'review'
        elif status in {'queued', 'preparing', 'generating'}:
            self.page = 'progress'
        elif status == 'ready':
            self.page = 'ready'
        else:
            self.page = 'conversation'
        if self.session.get('error'):
            self.message = self.session['error']

    def draw(self):
        self.counter, self.used, self.rectangles = 0, set(), []
        page = self.page
        if page == 'start':
            self.button('start', 'スタート', width=.85)
        elif page == 'menu':
            self.button('create_page', 'つくる', z=1.9, width=.85)
            self.button('list', '入る', z=1.4, width=.85)
        elif page == 'setup':
            self.label('つくる', z=2.95, size=.11)
            self.button('edit:world_name', '世界の名前：' + self.form['world_name'][:23], z=2.56, width=3.1)
            self.button('less', '−', x=-1.22, z=2.23, width=.4)
            self.label(f"ループ：{self.form['minutes']} 分", -.78, 2.25)
            self.button('more', '＋', x=1.22, z=2.23, width=.4)
            self.button('model', '評価モデル：' + self.form['lighting_model'], z=1.9, width=3.1)
            self.button('edit:api_key', 'APIキー：' + ('●' * min(len(self.form['api_key']), 24) if self.form['api_key'] else '既存設定を使う'), z=1.57, width=3.1)
            self.button('method:voice', ('✓ ' if self.form['input_method'] == 'voice' else '') + '会話', x=-.8, z=1.24, width=1.5, enabled=not self.state.get('demo'))
            self.button('method:conversation', ('✓ ' if self.form['input_method'] != 'voice' else '') + '入力', x=.8, z=1.24, width=1.5)
            live = self.form['input_method'] == 'voice'
            rows = self.state.get('live_microphones' if live else 'microphones', [])
            selected = self.live_device if live else self.device
            mic = next((row['name'] for row in rows if row['id'] == selected), 'Windowsの既定' if live else 'マイクなし')
            self.button('microphone', 'マイク：' + mic[:30], z=.91, width=3.1, size=.055)
            if live:
                speaker = next((row['name'] for row in self.state.get('speakers', []) if row['id'] == self.speaker), 'Windowsの既定')
                self.button('speaker', '出力：' + speaker[:30], z=.58, width=3.1, size=.055)
            elif not self.state.get('voice_ready'):
                self.button('voice_prepare', '文字起こしを準備（初回）', z=.58, width=2.5, size=.055)
            self.button('menu', '戻る', x=-.85, z=.15)
            self.button('create', '次へ', x=.85, z=.15)
        elif page == 'keyboard':
            value = self.draft if self.edit_field == 'draft' else self.form[self.edit_field]
            self.label('入力', z=2.98, size=.1)
            self.label(wrap('●' * len(value) if self.edit_field in {'api_key', 'retry_key'} else value, 40, 2), z=2.65, size=.065)
            for row, chars in enumerate(['1234567890-_', 'qwertyuiop[]', 'asdfghjkl;:@', 'zxcvbnm,./+=']):
                for col, char in enumerate(chars):
                    self.button('char:' + (char.upper() if self.shift else char), char.upper() if self.shift else char,
                                x=-1.35 + col * .245, z=2.05 - row * .245, width=.215, height=.195, size=.06)
            self.button('shift', 'ABC / abc', x=-1.05, z=.98, width=.85, size=.05)
            self.button('space', '空白', x=0, z=.98, width=.85)
            self.button('delete', '一文字消す', x=1.05, z=.98, width=.85, size=.05)
            self.button('keyboard_done', '決定', x=.8, z=.58)
            self.button('keyboard_done', '戻る', x=-.8, z=.58)
            if self.edit_field == 'world_name':
                self.voice_button(.2)
        elif page == 'conversation':
            live = self.session and self.session['settings'].get('input_method') == 'voice'
            self.label('会話' if live else '入力', z=3, size=.11)
            if self.session:
                messages = self.session['messages'][-2:]
                self.label(wrap('\n'.join(('あなた：' if m['role'] == 'user' else 'AI：') + m['content'] for m in messages), 42, 6), z=2.65, size=.065)
            if live:
                active = self.state.get('live_active', False)
                self.button('live_start', '会話を開始', x=-.8, z=1.35, enabled=not active)
                self.button('live_stop', '会話を停止', x=.8, z=1.35, enabled=active)
                self.label(wrap(self.state.get('live_error') or self.state.get('live_message', '開始するとマイクが有効になります。'), 46, 2), z=1.02, size=.052)
                self.button('prepare', '内容を確認', z=.65)
                self.label('音声はOpenAIへ送信し、文字で記録します。', z=.32, size=.045, color='muted')
                self.button('list', '一覧へ', z=.05)
            else:
                self.button('edit:draft', (self.draft[:37] if self.draft else '文章を入力する'), z=1.4, width=3.1)
                self.voice_button(1.04)
                self.button('chat', '送る', x=-.8, z=.68, enabled=bool(self.draft))
                self.button('prepare', '内容を確認', x=.8, z=.68)
                self.button('list', '一覧へ', z=.31)
        elif page == 'review':
            self.label('内容の確認', z=2.95, size=.1)
            conditions = self.session.get('conditions', {})
            self.label(wrap(conditions.get('world_description', ''), 42, 6), z=2.6)
            place = ('照明の基準地点：' if conditions.get('location_usage') == 'lighting_reference' else '') + conditions.get('location', '')
            self.label(' / '.join(str(value) for value in (place, conditions.get('season', ''), conditions.get('time_of_day', ''))), z=1.8, size=.06)
            self.label('評価モデル：' + self.session['settings'].get('lighting_model', '既存設定'), z=1.48)
            if self.state.get('demo'):
                self.label('固定の動作確認用の街です。', z=1.13, color='muted')
            else:
                self.label('生成にはAtlasのクレジットを使用します。', z=1.1, size=.055)
                self.button('edit:retry_key', 'APIキーを再入力（必要な場合）', z=.78, width=2.8, size=.055)
            self.button('conversation', '変更', x=-.8, z=.4)
            self.button('generate', 'つくる', x=.8, z=.4)
        elif page == 'progress':
            status = self.session['status']
            self.label('待機中' if status == 'queued' else '内容を確認中' if status == 'preparing' else '生成中', z=2.95, size=.11)
            if status == 'queued':
                self.label(f"順番：{self.session.get('queue_position') or '—'} 番目", z=2.56, size=.08)
            else:
                self.label(wrap(self.session.get('phase_label', '準備中'), 44, 1), z=2.56, size=.065)
            self.label('処理ログ', z=2.25, size=.06)
            records = self.session.get('progress_log', [])
            if not records:
                records = [row['message'] for row in self.session.get('activity', []) if row.get('message')]
            self.log_offset = max(0, min(self.log_offset, max(0,len(records)-1)))
            end = len(records)-self.log_offset
            lines = records[max(0,end-8):end]
            self.label(wrap('\n'.join(lines) or '処理の記録を待っています。', 48, 9), z=2.03, size=.053)
            summary = self.session.get('progress_summary')
            if summary:
                self.label(wrap(summary, 48, 1), z=.94, size=.045, color='muted')
            self.button('log_older', '前のログ', x=-.8, z=.65, enabled=end>8)
            self.button('log_newer', '最新のログ', x=.8, z=.65, enabled=self.log_offset>0)
            self.button('list', '一覧へ', x=-.8, z=.22)
            self.button('cancel', '取り消す', x=.8, z=.22)
        elif page == 'ready':
            self.label('完成', z=2.7, size=.13)
            self.button('enter', '入る', z=1.8)
            self.button('list', '一覧へ', z=1.35)
            self.label('左スティック：移動　右スティック：方向転換\n左コントローラーのX：一覧へ戻る', z=.85, size=.055, color='muted')
        elif page == 'list':
            self.label('世界の一覧', z=2.95, size=.11)
            rows = self.state.get('worlds', [])
            self.list_offset = max(0, min(self.list_offset, max(0, len(rows) - 1)))
            labels = {'ready': '完成', 'generating': '生成中', 'preparing': '内容確認中', 'prepared': '内容確認待ち',
                      'chat': '入力中', 'needs_review': '追加の入力が必要', 'interrupted': '中断', 'cancelled': '停止', 'error': 'エラー'}
            for index, row in enumerate(rows[self.list_offset:self.list_offset + 5]):
                name = row['settings'].get('world_name', row['settings'].get('name', '名称未設定'))
                status = f"待機中・{row.get('queue_position') or '—'}番目" if row['status'] == 'queued' else labels.get(row['status'], row['status'])
                detail = row['settings'].get('lighting_model', '既存設定')
                if row['status'] in {'generating', 'preparing'}:
                    detail += '　処理中'
                self.button('select:' + row['id'], name[:25] + '　' + status + '\n' + detail,
                            z=2.52 - index * .34, width=3.25, height=.29, size=.048)
            if not rows:
                self.label('まだ世界がありません。', z=2.3, color='muted')
            self.button('previous', '前へ', x=-1.1, z=.65, width=.8)
            self.button('next', '次へ', x=1.1, z=.65, width=.8)
            self.button('menu', '戻る', z=.25)
        if self.message and page != 'start':
            self.label(wrap(self.message, 48, 2), z=-.12, size=.048, color='error')
        for key in list(self.objects):
            if key not in self.used:
                obj = self.objects.pop(key)
                data = obj.data
                bpy.data.objects.remove(obj, do_unlink=True)
                if isinstance(data, bpy.types.Mesh):
                    bpy.data.meshes.remove(data)
                else:
                    bpy.data.curves.remove(data)

    def voice_button(self, z):
        recording = self.state.get('recording')
        self.button('record_stop' if recording else 'record_start', '録音終了・文字を確認' if recording else '話す',
                    z=z, width=2.2, enabled=self.state.get('voice_ready', False), size=.06)
        if not self.state.get('voice_ready'):
            self.label('設定画面の「音声を準備」を実行してください。', -1.35, z - .22, .05, 'muted')

    def activate(self, action):
        self.message = ''
        voice_session = self.session and self.session['settings'].get('input_method') == 'voice'
        if (self.state.get('live_active') or voice_session) and action in {'menu', 'list', 'create_page'}:
            if self.pending or self.state.get('busy'):
                self.stop_live_when_idle = True
            else:
                self.send('live_stop')
        if self.state.get('recording') and action in {'menu', 'list', 'keyboard_done'}:
            self.send('record_cancel')
        if action in {'start', 'menu'}:
            self.page = 'menu'
        elif action == 'create_page':
            self.form['lighting_model'] = self.state.get('default_model', 'a_all_1000')
            self.page = 'setup'
        elif action == 'list':
            self.page = 'list'
        elif action in {'previous', 'next'}:
            self.list_offset = max(0, self.list_offset + (-5 if action == 'previous' else 5))
        elif action in {'less', 'more'}:
            self.form['minutes'] = max(1, min(1440, self.form['minutes'] + (-5 if action == 'less' else 5)))
        elif action == 'model':
            models = [row['id'] for row in self.state.get('models', [])]
            if models:
                index = models.index(self.form['lighting_model']) if self.form['lighting_model'] in models else -1
                self.form['lighting_model'] = models[(index + 1) % len(models)]
        elif action == 'microphone':
            live = self.form['input_method'] == 'voice'
            ids = ([None] if live else []) + [row['id'] for row in self.state.get('live_microphones' if live else 'microphones', [])]
            if ids:
                value = self.live_device if live else self.device
                index = ids.index(value) if value in ids else -1
                if live:
                    self.live_device, self.live_device_chosen = ids[(index+1)%len(ids)], True
                else:
                    self.device, self.device_chosen = ids[(index+1)%len(ids)], True
        elif action == 'speaker':
            ids = [None] + [row['id'] for row in self.state.get('speakers', [])]
            index = ids.index(self.speaker) if self.speaker in ids else -1
            self.speaker, self.speaker_chosen = ids[(index+1)%len(ids)], True
        elif action in {'log_older','log_newer'}:
            self.log_offset = self.log_offset+6 if action=='log_older' else 0
        elif action.startswith('method:'):
            self.form['input_method'] = action.split(':', 1)[1]
        elif action.startswith('edit:'):
            self.edit_field = action.split(':', 1)[1]
            self.form.setdefault(self.edit_field, '')
            self.keyboard_return = self.page
            self.page = 'keyboard'
        elif action == 'keyboard_done':
            if self.edit_field == 'retry_key' and self.form.get('retry_key'):
                self.send('key', {'key': self.form.pop('retry_key')})
            self.page = self.keyboard_return
        elif action in {'shift', 'space', 'delete'} or action.startswith('char:'):
            if action == 'shift':
                self.shift = not self.shift
            else:
                value = self.draft if self.edit_field == 'draft' else self.form[self.edit_field]
                value = value[:-1] if action == 'delete' else value + (' ' if action == 'space' else action.split(':', 1)[1])
                limit = 12000 if self.edit_field == 'draft' else 100 if self.edit_field == 'world_name' else 1000
                if self.edit_field == 'draft':
                    self.draft = value[:limit]
                else:
                    self.form[self.edit_field] = value[:limit]
        elif action == 'create':
            self.send('create', dict(self.form))
        elif action.startswith('select:'):
            self.send('select', {'id': action.split(':', 1)[1]})
        elif action == 'conversation':
            self.page = 'conversation'
        elif action == 'chat':
            self.send('chat', {'text': self.draft})
        elif action == 'generate':
            self.send('generate', {'confirm_paid': True})
        elif action == 'live_start':
            self.send('live_start', {'microphone': self.live_device, 'speaker': self.speaker})
        elif action == 'live_stop':
            self.send('live_stop')
        elif action == 'record_start':
            self.send('record_start', {'device': self.device})
        elif action in {'record_stop', 'voice_prepare', 'prepare', 'cancel', 'enter'}:
            self.send(action)
        self.draw()

    def enter_world(self, path):
        try:
            with bpy.data.libraries.load(path, link=False) as (source, target):
                target.scenes = source.scenes[:1]
            scene = target.scenes[0]
            if not scene or not scene.camera:
                raise ValueError('開始位置のカメラがありません。')
            self.opened_scene = scene
            bpy.context.window.scene = scene
            from streetlab.blender_vr_quality import configure
            configure(scene)
            configure_lighting_delivery(scene)
            self.reset_pose()
            self.page = 'world'
        except Exception as error:
            if bpy.context.window:
                bpy.context.window.scene = self.hub
            self.page = 'ready'
            self.message = '世界を開けませんでした（' + type(error).__name__ + '）。保存データを確認してください。'

    def reset_pose(self):
        state = bpy.context.window_manager.xr_session_state
        if state:
            state.navigation_location = (0, 0, 0)
            state.navigation_rotation = (1, 0, 0, 0)
            state.navigation_scale = 1
            if state.is_running(bpy.context):
                state.reset_to_base_pose(bpy.context)

    def return_to_hub(self):
        if bpy.context.window:
            bpy.context.window.scene = self.hub
        self.reset_pose()
        self.page = 'list'
        self.last_pressed = [True, True]
        if self.opened_scene:
            bpy.data.scenes.remove(self.opened_scene)
            self.opened_scene = None
            # Keep only unused local data; never purge a linked external library.
            bpy.data.orphans_purge(do_local_ids=True, do_linked_ids=False, do_recursive=True)
        self.draw()

    def pointer(self, index, origin, end):
        name = 'prague_pointer_' + str(index)
        obj = bpy.data.objects.get(name)
        if obj is None:
            curve = bpy.data.curves.new(name, 'CURVE')
            curve.dimensions = '3D'
            curve.bevel_depth = .0015
            line = curve.splines.new('POLY')
            line.points.add(1)
            obj = bpy.data.objects.new(name, curve)
            self.hub.collection.objects.link(obj)
            curve.materials.append(self.material('pointer', (.75, .75, .75)))
        for point, position in zip(obj.data.splines[0].points, (origin, end)):
            point.co = (*position, 1)

    def controllers(self, delta):
        state = bpy.context.window_manager.xr_session_state
        if not state or not state.is_running(bpy.context):
            return
        back = state.action_state_get(bpy.context, 'prague', 'back', HANDS[0])[0] > .5
        if back and not self.last_back:
            if self.page == 'world':
                self.return_to_hub()
            elif self.page not in {'start', 'menu'}:
                self.activate('menu')
        self.last_back = back
        if self.page == 'world':
            x, y = state.action_state_get(bpy.context, 'prague', 'move', HANDS[0])
            if abs(x) > .2 or abs(y) > .2:
                forward = state.viewer_pose_rotation @ Vector((0, 0, -1))
                forward.z = 0
                if forward.length > .01:
                    forward.normalize()
                    right = forward.cross(Vector((0, 0, 1)))
                    state.navigation_location += (forward * y + right * x) * min(delta, .05) * 1.2
            turn = state.action_state_get(bpy.context, 'prague', 'turn', HANDS[1])[0]
            if abs(turn) > .7 and time.monotonic() - self.last_turn > .4:
                rotation = Quaternion((0, 0, 1), -.523599 if turn > 0 else .523599)
                state.navigation_rotation = rotation @ state.navigation_rotation
                self.last_turn = time.monotonic()
            return
        for index, hand in enumerate(HANDS):
            origin = state.controller_aim_location_get(bpy.context, index)
            direction = state.controller_aim_rotation_get(bpy.context, index) @ Vector((0, 0, -1))
            action, point = panel_hit(origin, direction, self.rectangles)
            self.pointer(index, origin, point or (origin + direction * 3))
            pressed = state.action_state_get(bpy.context, 'prague', 'select', hand)[0] > .5
            if pressed and not self.last_pressed[index] and action:
                self.activate(action)
            self.last_pressed[index] = pressed

    def tick(self):
        try:
            while True:
                self.accept(self.incoming.get_nowait())
        except queue.Empty:
            pass
        now = time.monotonic()
        try:
            self.controllers(now - self.last_tick)
        except Exception as error:
            self.message = 'コントローラーを確認してください（' + type(error).__name__ + '）。'
        self.last_tick = now
        return 1 / 30


def initialize():
    global UI
    def notify(status):
        sys.stdout.write(encode({'type': 'xr_status', **status}))
        sys.stdout.flush()
        if status['phase'] == 'failed' and UI:
            UI.message = 'VR接続を開始できませんでした。PCの案内を確認してください。'
            UI.draw()
    try:
        UI = QuestUI()
        threading.Thread(target=UI.read_host, daemon=True).start()
        bpy.app.timers.register(UI.tick, first_interval=.1)
        quest_xr_blender.start(UI.hub, PRAGUE_OT_input, action_configuration, notify)
    except Exception as error:
        notify({'phase': 'failed', 'stage': 'configure', 'error': str(error)})
    return None


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--self-test', type=Path)
    parser.add_argument('--bridge-test', action='store_true')
    args = parser.parse_args(sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else [])
    if args.bridge_test:
        UI = QuestUI(self_test=True)
        UI.read_host()
        while not UI.incoming.empty():
            UI.accept(UI.incoming.get_nowait())
        sys.stdout.write(encode({'type': 'bridge-ok', 'text': UI.state.get('test_text')}))
        sys.stdout.flush()
    elif args.self_test:
        args.self_test = args.self_test.resolve()
        UI = QuestUI(self_test=True)
        UI.state.update(models=[{'id': 'a_all_1000', 'label': 'A1000'}], demo=True)
        for page in ('start', 'menu', 'setup', 'keyboard', 'conversation', 'review', 'progress', 'ready', 'list'):
            UI.session = {'id': 'test', 'status': 'queued', 'settings': {'world_name': '検証', 'input_method': 'conversation', 'lighting_model': 'a_all_1000'},
                          'messages': [{'role': 'user', 'content': 'プラハの冬の夜'}],
                          'conditions': {'world_description': '街'}, 'queue_position': 1}
            UI.edit_field = 'world_name'
            UI.page = page
            UI.draw()
            assert len(UI.objects) < 150
        UI.state.update(live_active=False, live_message='会話を開始するとマイクが有効になります。')
        UI.session['settings']['input_method'] = 'voice'
        UI.page = 'conversation'
        UI.draw()
        assert any(row[0]=='live_start' for row in UI.rectangles)
        UI.session.update(status='generating',phase_label='空を整える',progress_log=['清掃確認 3/6','HPCで画像を確認'])
        UI.page = 'progress'
        UI.draw()
        assert any('清掃確認' in obj.data.body for obj in UI.objects.values() if obj.type=='FONT')
        UI.page = 'conversation'
        UI.pending = {'voice-start-test':'live_start'}
        UI.state['busy'] = True
        UI.activate('menu')
        assert UI.stop_live_when_idle and UI.page=='menu'
        UI.state['busy'] = False
        UI.accept({'type':'reply','id':'voice-start-test','result':{}})
        assert not UI.stop_live_when_idle and 'live_stop' in UI.pending.values()
        UI.pending.clear()
        # Test loading a saved scene and returning without restarting Blender/XR.
        fixture = bpy.data.scenes.new('prague_fixture')
        camera = bpy.data.objects.new('fixture_camera', bpy.data.cameras.new('fixture_camera'))
        fixture.collection.objects.link(camera)
        fixture.camera = camera
        fixture_file = args.self_test.parent / 'quest-fixture.blend'
        args.self_test.parent.mkdir(parents=True, exist_ok=True)
        bpy.data.libraries.write(str(fixture_file), {fixture})
        UI.enter_world(str(fixture_file))
        assert UI.page == 'world', UI.message
        UI.return_to_hub()
        assert UI.page == 'list'
        UI.form['api_key'] = 'not-a-real-secret'
        UI.page, UI.edit_field = 'keyboard', 'api_key'
        UI.draw()
        assert all('not-a-real-secret' not in obj.data.body for obj in UI.objects.values() if obj.type == 'FONT')
        configuration = quest_xr_blender.prepare(UI.hub, PRAGUE_OT_input)
        # Configuration must also be safe to repeat without duplicate registration.
        assert quest_xr_blender.prepare(UI.hub, PRAGUE_OT_input) == configuration
        args.self_test.write_text(json.dumps({'pages': 9, 'openxr': bpy.app.build_options.xr_openxr,
                                              'xr_configuration': configuration,
                                              'controller_profile': PROFILE, 'font': bool(UI.font),
                                              'font_name': Path(UI.font.filepath).name if UI.font else None,
                                              'scene_roundtrip': True, 'api_key_masked': True,
                                              'engine': UI.hub.render.engine,
                                              'op_modes': [e.identifier for e in bpy.types.XrActionMapItem.bl_rna.properties['op_mode'].enum_items]}), encoding='utf-8')
        print('PRAGUE_QUEST_SELF_TEST_OK', flush=True)
    elif bpy.app.background:
        raise RuntimeError('Quest表示にはBlenderのウィンドウが必要です。')
    else:
        bpy.app.timers.register(initialize, first_interval=1)
