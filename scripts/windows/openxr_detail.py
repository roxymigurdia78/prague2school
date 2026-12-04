"""Collect a stock-Blender XR test; no app, generation, mic or screenshots."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

# The portable interpreter uses ._pth isolation and omits the script directory.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from openxr_check import collect


def layer_registry():
    import winreg
    rows = []
    for scope, hive in (('machine', winreg.HKEY_LOCAL_MACHINE), ('user', winreg.HKEY_CURRENT_USER)):
        for category in ('Implicit', 'Explicit'):
            try:
                with winreg.OpenKey(hive, 'SOFTWARE\\Khronos\\OpenXR\\1\\ApiLayers\\' + category,
                                    0, winreg.KEY_READ | winreg.KEY_WOW64_64KEY) as key:
                    index = 0
                    while True:
                        try:
                            manifest, value, _type = winreg.EnumValue(key, index)
                        except OSError:
                            break
                        rows.append({'scope': scope, 'kind': category, 'manifest': manifest,
                                     'enabled': value == 0})
                        index += 1
            except FileNotFoundError:
                pass
            except OSError as error:
                rows.append({'scope': scope, 'kind': category, 'error': type(error).__name__})
    return rows


def meta_processes():
    result = subprocess.run(['tasklist.exe', '/FO', 'CSV', '/NH'], capture_output=True, timeout=10)
    text = result.stdout.decode(errors='replace').lower()
    return {name: ('"' + name.lower() + '"') in text
            for name in ('OVRServer_x64.exe', 'OVRServiceLauncher.exe', 'OculusClient.exe')}


def child_environment(source):
    # Preserve normal loader/layer behavior, but don't pass API credentials.
    environment = {key: value for key, value in source.items()
                   if not any(part in key.upper() for part in ('KEY', 'TOKEN', 'SECRET', 'PASSWORD'))}
    environment['XR_LOADER_DEBUG'] = 'all'
    return environment


def probe(blender, folder, backend=None):
    label = backend or 'default'
    output = folder / (label + '.json')
    log_path = folder / (label + '.log')
    command = [str(blender), '--factory-startup', '--disable-autoexec', '--debug-xr']
    if backend:
        command += ['--gpu-backend', backend]
    command += ['--python', str(Path(__file__).with_name('openxr_blender_probe.py')),
                '--', '--output', str(output)]
    with log_path.open('w', encoding='utf-8') as log:
        process = subprocess.Popen(command, cwd=folder, env=child_environment(os.environ),
                                   stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        try:
            exit_code = process.wait(timeout=40)
        except subprocess.TimeoutExpired:
            # Stop only the temporary process created by this diagnostic.
            process.kill()
            process.wait(timeout=10)
            exit_code = 'timeout'
    report = {'requested_gpu_backend': label, 'exit_code': exit_code}
    if output.is_file():
        try:
            report.update(json.loads(output.read_text(encoding='utf-8')))
        except ValueError:
            report['probe_result_error'] = 'invalid JSON'
    report['blender_log'] = log_path.read_text(encoding='utf-8', errors='replace')
    return report


def should_try_opengl(report):
    return not report.get('xr_started') and report.get('gpu_backend', '').upper() != 'OPENGL'


def diagnosis(probes):
    if any(report.get('xr_started') for report in probes):
        return 'Stock Blender VR started. Investigate differences in the prague launch/session configuration.'
    return 'Stock Blender VR also failed. Investigate the Blender/Meta/driver/layer connection; this does not identify a specific faulty component.'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    root = args.root.resolve()
    sys.path.insert(0, str(root / 'src'))
    from streetlab.sky_cleanup import find_blender
    target = root / 'openxr-detail.txt'
    report = {'api_configuration_read': False, 'settings_changed': False,
              'microphone_used': False, 'screen_captured': False}
    try:
        from datetime import datetime
        folder = root / 'outputs/studio' / ('xr-detail-' + datetime.now().strftime('%Y%m%d-%H%M%S-%f'))
        folder.mkdir(parents=True)
        report.update(installation=collect(root), api_layers=layer_registry(), meta_processes=meta_processes())
        blender = find_blender()
        report['blender_executable'] = str(blender)
        print('Testing standard Blender VR Preview. A temporary Blender window will open and close.', flush=True)
        report['probes'] = [probe(blender, folder)]
        if should_try_opengl(report['probes'][0]):
            print('Retrying standard VR Preview with OpenGL.', flush=True)
            report['probes'].append(probe(blender, folder, 'opengl'))
        report['diagnosis'] = diagnosis(report['probes'])
        print(report['diagnosis'], flush=True)
    except Exception as error:
        report['diagnostic_error'] = type(error).__name__ + ': ' + str(error)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('Saved: ' + str(target), flush=True)
    return 0 if 'diagnostic_error' not in report else 1


if __name__ == '__main__':
    raise SystemExit(main())
