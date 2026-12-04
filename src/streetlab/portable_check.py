"""Offline installation check. Never prints API values or calls remote services."""
import importlib
import json
from pathlib import Path
import platform
import sys

from streetlab.paths import ROOT


def check():
    modules = {}
    for name in ('numpy', 'PIL', 'scipy', 'openai', 'cv2', 'cdsapi', 'netCDF4', 'tkinter', 'tzdata', 'websockets', 'sounddevice'):
        try:
            importlib.import_module(name)
            modules[name] = True
        except Exception as error:
            modules[name] = type(error).__name__
    from streetlab.sky_cleanup import find_blender, hpc_settings
    try:
        blender = find_blender()
        bundled = blender.resolve().is_relative_to(ROOT.resolve())
    except ValueError:
        blender, bundled = None, False
    try:
        key, _base, _model = hpc_settings()
        hpc = bool(key)
    except ValueError:
        hpc = False
    from streetlab.lighting_api_client import settings
    lighting = settings(ROOT / '.env')
    from streetlab.world_api import load_api_key
    # Check Tcl initialization without opening a window or accessing devices.
    try:
        import tkinter
        tcl = tkinter.Tcl()
        tcl.eval('info patchlevel')
        tcl_ok = True
    except Exception:
        tcl_ok = False
    return {'modules': modules, 'tcl': tcl_ok, 'python_version': platform.python_version(),
            'python_bundled': Path(sys.prefix).resolve().is_relative_to(ROOT.resolve()),
            'blender_found': bool(blender), 'blender_bundled': bundled,
            'blender_executable': str(blender) if blender else None,
            'hpc_configured': hpc, 'lighting_configured': bool(lighting.get('LIGHTING_API_URL') and lighting.get('LIGHTING_API_TOKEN')),
            'atlas_key_present': bool(load_api_key()),
            'ok': all(value is True for value in modules.values()) and tcl_ok and bool(blender)}


def main():
    report = check()
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report['ok'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
