"""Read-only OpenXR diagnostic for the receiving PC. Does not read .env."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import platform
import struct
import subprocess
import sys


def inspect_manifest(filename, load=False):
    path = Path(filename)
    report = {'manifest': str(path), 'manifest_exists': path.is_file()}
    if not path.is_file():
        return report
    try:
        manifest = json.loads(path.read_text(encoding='utf-8-sig'))
        library = manifest['runtime']['library_path']
        library_path = Path(library)
        if not library_path.is_absolute() and ('/' in library or '\\' in library):
            library_path = path.parent / library_path
        elif not library_path.is_absolute() and (path.parent / library_path).is_file():
            library_path = path.parent / library_path
        report.update(runtime_name=manifest['runtime'].get('name', ''),
                      library=str(library_path), library_exists=library_path.is_file())
        if library_path.is_file():
            with library_path.open('rb') as file:
                file.seek(0x3c)
                offset = struct.unpack('<I', file.read(4))[0]
                file.seek(offset)
                signature, machine = struct.unpack('<4sH', file.read(6))
            report['library_architecture'] = {0x8664: 'x64', 0x14c: 'x86', 0xaa64: 'ARM64'}.get(machine, hex(machine)) if signature == b'PE\x00\x00' else 'not-PE'
        if load:
            try:
                # Load only the already registered runtime, like the application does.
                # No xrCreateSession, headset rendering, capture, or persistent changes.
                ctypes.WinDLL(str(library_path))
                report['dll_load'] = 'OK'
            except OSError as error:
                report['dll_load'] = 'FAILED'
                report['windows_error'] = error.winerror
                report['windows_message'] = str(error)
    except (OSError, ValueError, KeyError, struct.error) as error:
        report['manifest_error'] = type(error).__name__
    return report


def registered_runtime(bits):
    import winreg
    view = winreg.KEY_WOW64_64KEY if bits == 64 else winreg.KEY_WOW64_32KEY
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r'SOFTWARE\Khronos\OpenXR\1', 0, winreg.KEY_READ | view) as key:
            return winreg.QueryValueEx(key, 'ActiveRuntime')[0]
    except FileNotFoundError:
        return None
    except OSError as error:
        return {'read_error': type(error).__name__}


def service_status():
    result = subprocess.run(['sc.exe', 'query', 'OVRService'], capture_output=True, timeout=10)
    # Command output contains service state only, not account/API configuration.
    import locale
    return {'exit_code': result.returncode,
            'state': result.stdout.decode(locale.getencoding(), errors='replace').strip()}


def collect(root, load=True):
    environment = {name: os.environ[name] for name in ('XR_RUNTIME_JSON', 'XR_ENABLE_API_LAYERS', 'XR_API_LAYER_PATH', 'XR_LOADER_DEBUG') if name in os.environ}
    runtime64, runtime32 = registered_runtime(64), registered_runtime(32)
    effective = environment.get('XR_RUNTIME_JSON') or (runtime64 if isinstance(runtime64, str) else None)
    report = {'windows': platform.platform(), 'process_bits': ctypes.sizeof(ctypes.c_void_p) * 8,
              'active_runtime_64': runtime64, 'active_runtime_32': runtime32,
              'openxr_environment': environment,
              'effective_runtime': inspect_manifest(effective, load=load) if effective else {'manifest_exists': False},
              'meta_service': service_status(), 'api_keys_read': False, 'settings_changed': False}
    if isinstance(runtime64, str) and effective != runtime64:
        report['registered_runtime_64_details'] = inspect_manifest(runtime64)
    logs = sorted((root / 'outputs/studio').glob('quest-*.log'), key=lambda p: p.stat().st_mtime, reverse=True)
    if logs:
        lines = logs[0].read_text(encoding='utf-8-sig', errors='replace').splitlines()
        report['recent_xr_log'] = [line for line in lines if any(term in line.lower() for term in ('openxr', 'xrcreate', 'ghost.xr'))][-40:]
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--no-load', action='store_true')
    args = parser.parse_args()
    if os.name != 'nt':
        print('Windows only.')
        return 1
    root = args.root.resolve()
    report = collect(root, load=not args.no_load)
    text = json.dumps(report, ensure_ascii=False, indent=2)
    (root / 'openxr-result.txt').write_text(text + '\n', encoding='utf-8')
    print(text)
    print('\nSaved: openxr-result.txt')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
