"""Configure and verify Blender VR explicitly. Never saves user preferences."""
import time

import addon_utils
import bpy
import gpu


def view_context():
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == 'VIEW_3D':
                region = next((r for r in area.regions if r.type == 'WINDOW'), None)
                if region:
                    return {'window': window, 'area': area, 'region': region}
    raise ValueError('VRを開始する3Dビューポートがありません。')


def prepare(scene, operator_type):
    from streetlab.blender_vr_quality import configure
    configure(scene)
    if not bpy.app.build_options.xr_openxr:
        raise ValueError('このBlenderはOpenXRに対応していません。')
    if not scene.camera:
        raise ValueError('VRの開始位置に使うカメラがありません。')
    addon_utils.enable('viewport_vr_preview', default_set=False, persistent=False)
    if not addon_utils.check('viewport_vr_preview')[1]:
        raise ValueError('VR Scene Inspectionを有効にできませんでした。')
    if not operator_type.is_registered:
        bpy.utils.register_class(operator_type)
    # prague supplies its own controller actions instead of editor shortcuts.
    scene.vr_actions_enable = False
    settings = bpy.context.window_manager.xr_session_settings
    settings.base_pose_type = 'SCENE_CAMERA'
    settings.use_positional_tracking = True
    settings.use_absolute_tracking = False
    settings.shading.type = 'RENDERED'
    settings.shading.use_scene_world_render = True
    settings.shading.use_scene_lights_render = True
    settings.show_controllers = True
    settings.show_object_extras = False
    settings.show_floor = False
    settings.clip_start = .05
    settings.clip_end = 1000
    view_context()
    return {'blender_version': bpy.app.version_string,
            'blender_executable': bpy.app.binary_path,
            'gpu_backend': 'BACKGROUND' if bpy.app.background else gpu.platform.backend_type_get(),
            'vr_addon_enabled': True, 'camera_configured': True,
            'viewport_configured': True, 'tracking_configured': True}


def start(scene, operator_type, configure_actions, notify):
    failed = False

    def fail(error, stage):
        nonlocal failed
        if not failed:
            failed = True
            notify({'phase': 'failed', 'stage': stage, 'error': str(error)})

    notify({'phase': 'configuring'})
    try:
        configuration = prepare(scene, operator_type)
    except Exception as error:
        fail(error, 'configure')
        return
    notify({'phase': 'connecting', **configuration})

    def actions(context):
        try:
            configure_actions(context)
        except Exception as error:
            fail(error, 'controllers')
    bpy.app.handlers.xr_session_start_pre.append(actions)
    try:
        with bpy.context.temp_override(**view_context()):
            result = bpy.ops.wm.xr_session_toggle()
        if 'CANCELLED' in result:
            raise RuntimeError('BlenderのVR開始処理がキャンセルされました。')
    except Exception as error:
        fail(error, 'connect')
        return
    deadline = time.monotonic() + 20

    def poll():
        if failed:
            return None
        if bpy.types.XrSessionState.is_running(bpy.context):
            notify({'phase': 'ready', **configuration})
            return None
        if time.monotonic() >= deadline:
            fail('20秒以内にVRセッションの開始を確認できませんでした。', 'connect')
            return None
        return .25
    bpy.app.timers.register(poll, first_interval=.25)
