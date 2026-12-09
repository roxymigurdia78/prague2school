"""Open a saved scene with Meta Quest Link / OpenXR, without modifying the file."""
import argparse
import json
from pathlib import Path
import sys
import time

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from streetlab.blender_presentation import configure_lighting_delivery


def write_status(status, **extra):
    temporary = args.status.with_suffix('.tmp')
    quality = json.loads(bpy.context.scene.get('prague_vr_quality', '{}'))
    if quality.get('engine') in {'BLENDER_EEVEE','BLENDER_EEVEE_NEXT'} and extra.get('message'):
        extra['message'] += '\n表示設定：Eevee / ' + str(quality['viewport_samples']) + 'サンプル / テクスチャ' + str(quality.get('maximum_texture_edge', 4096)//1024) + 'K'
        actual=quality.get('actual_texture_max_edge')
        if actual:
            extra['message'] += '（実データ '+str(actual)+' px）'
        if quality.get('lower_resolution_source'):
            extra['message'] += '\n元の画像が小さいため、表示上限を上げても細部は復元しません。'
    temporary.write_text(json.dumps({'status': status, 'vr': args.mode == 'vr', 'display_settings': quality, **extra}, ensure_ascii=False), encoding='utf-8')
    temporary.replace(args.status)


def view_context():
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == 'VIEW_3D':
                region = next((r for r in area.regions if r.type == 'WINDOW'), None)
                if region:
                    return {'window': window, 'area': area, 'region': region}
    raise RuntimeError('3D view not available')


def monitor():
    if bpy.types.XrSessionState.is_running(bpy.context):
        write_status('running', message='QuestへのVRセッションを開始しました。')
        bpy.app.timers.register(monitor_running, first_interval=1)
        return None
    if time.monotonic() - started > 30:
        write_status('error', message='VRを開始できませんでした。Steam LinkまたはQuest Linkの接続と、選んだOpenXRランタイムの設定を確認して、Blenderを閉じてから再試行してください。')
        return None
    return .5


def monitor_running():
    # Once live, monitor actual runtime state rather than treating launch as success.
    if not bpy.types.XrSessionState.is_running(bpy.context):
        write_status('closed', message='VRセッションを終了しました。')
        return None
    return 1


def light_shading(shading):
    shading.type = 'SOLID'
    shading.color_type = 'TEXTURE'
    shading.light = 'STUDIO'
    shading.show_shadows = False
    shading.show_cavity = False
    shading.show_specular_highlight = False


def prepare_view(light=False, eevee=False):
    scene = bpy.context.scene
    if eevee and not light:
        from streetlab.blender_vr_quality import configure
        configure(scene)
        if scene.render.engine not in {'BLENDER_EEVEE','BLENDER_EEVEE_NEXT'}:
            raise RuntimeError('Eeveeの更新ファイルが混在しています。更新プログラムでこのビューアーを更新してください。')
    configure_lighting_delivery(scene)
    if light:
        scene.render.engine = 'BLENDER_WORKBENCH'
        for image in bpy.data.images:
            width, height = image.size
            if max(width, height) > 2048 and image.source == 'FILE':
                scale = 2048 / max(width, height)
                image.scale(max(1,round(width*scale)),max(1,round(height*scale)))
        for screen in bpy.data.screens:
            for area in screen.areas:
                for space in area.spaces:
                    if space.type == 'VIEW_3D':
                        light_shading(space.shading)


def prepare_desktop(light=False, eevee=False):
    """Prepare an ordinary Blender viewport without loading any VR add-on."""
    prepare_view(light, eevee)
    context = view_context()
    space = context['area'].spaces.active
    return {'mode': 'desktop', 'render_engine': bpy.context.scene.render.engine,
            'camera_available': bpy.context.scene.camera is not None,
            'rendered_shading': space.shading.type == 'RENDERED',
            'scene_world': space.shading.use_scene_world_render,
            'scene_lights': space.shading.use_scene_lights_render,
            'light': light, 'texture_shading': space.shading.color_type == 'TEXTURE',
            'display_settings': json.loads(bpy.context.scene.get('prague_vr_quality', '{}')),
            'vr_addon_enabled': 'viewport_vr_preview' in bpy.context.preferences.addons,
            'openxr_requested': False}


QUEST_TOUCH = '/interaction_profiles/oculus/touch_controller'
LEFT_HAND = '/user/hand/left'
LEFT_QUEST_ACTIONS = (
    ('turn_left', '/input/thumbstick/x', 'NEGATIVE', 'TURNLEFT'),
    ('turn_right', '/input/thumbstick/x', 'POSITIVE', 'TURNRIGHT'),
    ('raise_view', '/input/y/click', 'ANY', 'UP'),
    ('lower_view', '/input/x/click', 'ANY', 'DOWN'),
)


def left_quest_actionmaps(actionmaps):
    """Adapt Blender's Touch controls while retaining its other XR profiles."""
    configs = dict(actionmaps)
    default = configs['blender_default']
    reserved = {component for _, component, _, _ in LEFT_QUEST_ACTIONS}
    items = []
    for name, action, properties, content in default['items']:
        paths = action['user_paths']
        bindings = []
        for binding_name, binding in content['bindings']:
            components = binding['component_paths']
            if (binding['profile'] == QUEST_TOUCH and LEFT_HAND in paths
                    and components[paths.index(LEFT_HAND)] in reserved):
                # Keep the right-hand half of a shared binding, such as A for reset.
                remaining = [(path, component) for path, component in zip(paths, components)
                             if path != LEFT_HAND]
                if remaining:
                    other_paths, other_components = map(list, zip(*remaining))
                    items.append(('prague_right_' + name, {**action, 'user_paths': other_paths},
                                  properties, {'bindings': [(binding_name,
                                      {**binding, 'component_paths': other_components})]}))
            else:
                bindings.append((binding_name, binding))
        if bindings:
            items.append((name, action, properties, {**content, 'bindings': bindings}))

    # Reuse the native modal flight operator so pressing a button or moving the
    # stick starts motion and releasing it stops motion without a Python timer.
    flight = next(action for name, action, _, _ in items if name == 'fly_forward')
    for name, component, axis, mode in LEFT_QUEST_ACTIONS:
        props = [('mode', mode), ('alt_mode', mode)]
        if axis != 'ANY':
            props.append(('snap_turn_threshold', .7))
        binding = {'profile': QUEST_TOUCH, 'component_paths': [component],
                   'threshold': '.5', 'axis_region': axis}
        items.append(('prague_left_' + name, flight, {'op_properties': props},
                      {'bindings': [('oculus', binding)]}))
    configs['blender_default'] = {**default, 'items': items}
    return list(configs.items())


def load_left_quest_actionmaps(_context):
    from viewport_vr_preview import action_map_io
    from viewport_vr_preview.configs import default

    state = bpy.context.window_manager.xr_session_state
    action_map_io.actionconfig_init_from_data(
        state, left_quest_actionmaps(default.actionconfig_data), default.actionconfig_version)
    print('prague VR controls: left stick move and turn, Y up, X down', flush=True)


def configure_xr_view(light=False):
    """Use the same presentation and navigation for production and blinded trials."""
    settings = bpy.context.window_manager.xr_session_settings
    settings.base_pose_type = 'SCENE_CAMERA'
    settings.use_positional_tracking = True
    settings.use_absolute_tracking = False
    settings.shading.type = 'RENDERED'
    settings.shading.use_scene_world_render = True
    settings.shading.use_scene_lights_render = True
    if light:
        light_shading(settings.shading)
    settings.show_floor = False
    settings.show_annotation = False
    settings.show_selection = False
    settings.show_object_extras = False
    settings.show_controllers = True
    settings.show_custom_overlays = True
    settings.clip_start = .05
    settings.clip_end = 1000
    settings.fly_speed = 1.2
    bpy.context.scene.vr_actions_enable = True
    bpy.context.scene.vr_actions_use_gamepad = False
    from viewport_vr_preview.action_map import vr_create_actions

    # The add-on registers the runtime actions from these maps at session start.
    handlers = bpy.app.handlers.xr_session_start_pre
    if load_left_quest_actionmaps not in handlers:
        handlers.insert(handlers.index(vr_create_actions), load_left_quest_actionmaps)


def initialize():
    global started
    try:
        if args.mode == 'desktop':
            prepare_desktop(args.light, args.eevee)
            write_status('running', message='PCの下見画面を開きました。マウスを3D画面に置き、Shift+`で歩行モードに入れます。')
            return None
        prepare_view(args.light, True)
        context = view_context()
        if not bpy.app.build_options.xr_openxr:
            raise RuntimeError('OpenXR support unavailable')
        import addon_utils
        addon_utils.enable('viewport_vr_preview', default_set=False, persistent=False)
        if not addon_utils.check('viewport_vr_preview')[1]:
            raise RuntimeError('VR Scene Inspection unavailable')
        scene = bpy.context.scene
        if not scene.camera:
            raise RuntimeError('Starting camera unavailable')
        # Recenter the initial headset pose onto the stored camera landmark.
        configure_xr_view(args.light)
        with bpy.context.temp_override(**context):
            bpy.ops.wm.xr_session_toggle()
        started = time.monotonic()
        bpy.app.timers.register(monitor, first_interval=.5)
    except Exception as exc:
        if args.mode == 'desktop':
            write_status('error', message='PCで世界を表示できませんでした（' + type(exc).__name__ + '）。制作記録のviewer.logを確認してください。')
        else:
            write_status('error', message='VRを開始できませんでした（' + type(exc).__name__ + '）。SteamVRまたはMetaの接続とOpenXR設定を確認してください。BlenderのVRタブからも再試行できます。')
    return None


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--status', type=Path, required=True)
    parser.add_argument('--mode', choices=('vr', 'desktop'), default='vr')
    parser.add_argument('--self-test-desktop', type=Path)
    parser.add_argument('--light', action='store_true', help='接続確認用の軽量テクスチャ表示。保存済み照明とは見え方が異なります')
    parser.add_argument('--preview-eevee',dest='eevee', action='store_true', help='Quest 2向けのサンプル数を抑えたEevee表示')
    args = parser.parse_args(sys.argv[sys.argv.index('--') + 1:])
    started = 0
    if args.self_test_desktop:
        if not bpy.app.background:
            raise RuntimeError('Desktop self-check must run in background mode')
        configuration = prepare_desktop()
        assert not configuration['vr_addon_enabled']
        assert configuration['rendered_shading'] and configuration['scene_world'] and configuration['scene_lights']
        args.self_test_desktop.parent.mkdir(parents=True, exist_ok=True)
        args.self_test_desktop.write_text(json.dumps(configuration, ensure_ascii=False, indent=2), encoding='utf-8')
        print('PRAGUE_DESKTOP_VIEWER_CHECK_OK', flush=True)
    elif bpy.app.background:
        write_status('error', message='世界の表示にはBlenderのウィンドウが必要です。')
    else:
        bpy.app.timers.register(initialize, first_interval=1)
