"""Run inside Blender: test the factory scene's standard VR Preview only."""
import argparse
import json
from pathlib import Path
import sys
import time

import bpy
import gpu


def context_view():
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == 'VIEW_3D':
                for region in area.regions:
                    if region.type == 'WINDOW':
                        return {'window': window, 'area': area, 'region': region}
    raise RuntimeError('No VIEW_3D context')


def run(output):
    report = {'blender_version': bpy.app.version_string,
              'blender_executable': bpy.app.binary_path,
              'openxr_supported': bpy.app.build_options.xr_openxr,
              'gpu_backend': gpu.platform.backend_type_get(),
              'gpu_vendor': gpu.platform.vendor_get(),
              'gpu_renderer': gpu.platform.renderer_get(),
              'xr_started': False, 'prague_app_loaded': False}
    finished = False

    def finish(error=None):
        nonlocal finished
        if finished:
            return None
        finished = True
        if error:
            report['error'] = str(error)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        print('PRAGUE_STOCK_XR_PROBE ' + json.dumps(report, ensure_ascii=False), flush=True)
        bpy.ops.wm.quit_blender()
        return None

    def start():
        try:
            if not report['openxr_supported']:
                return finish('This Blender was built without OpenXR')
            import addon_utils
            addon_utils.enable('viewport_vr_preview', default_set=False, persistent=False)
            bpy.context.window_manager.xr_session_settings.base_pose_type = 'SCENE_CAMERA'
            with bpy.context.temp_override(**context_view()):
                bpy.ops.wm.xr_session_toggle()
            deadline = time.monotonic() + 12

            def poll():
                if bpy.types.XrSessionState.is_running(bpy.context):
                    report['xr_started'] = True
                    return finish()
                if time.monotonic() >= deadline:
                    return finish('XR session did not start within 12 seconds; see loader log')
                return .25
            bpy.app.timers.register(poll, first_interval=.5)
        except Exception as error:
            return finish(error)
        return None

    bpy.app.timers.register(start, first_interval=1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else [])
    if bpy.app.background:
        # Verify script imports/CLI without opening VR or accessing a headset.
        print('STOCK_XR_PROBE_SCRIPT_OK', flush=True)
        return
    run(args.output)


if __name__ == '__main__':
    main()
