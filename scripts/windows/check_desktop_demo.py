"""Run the real offline demo through the queue and PC-viewer setup, without UI."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from streetlab.studio_queue import WorldQueue
from streetlab.sky_cleanup import find_blender
from streetlab import production_studio as backend


def wait_for(studio, identifier, expected, seconds):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        studio.dispatch()
        state = studio.state(identifier)
        if state['status'] == expected:
            return state
        if state['status'] in {'error', 'interrupted', 'cancelled', 'needs_review'}:
            raise RuntimeError('Demo stopped: ' + state['status'])
        time.sleep(.2)
    raise RuntimeError('Demo timed out waiting for ' + expected)


def main():
    output = ROOT / 'scratch/desktop-demo-check.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    folder = ROOT / 'outputs/studio'
    folder.mkdir(parents=True, exist_ok=True)
    # Each worker and file below belongs to this fresh diagnostic directory.
    with tempfile.TemporaryDirectory(prefix='desktop-check-', dir=folder) as temporary:
        studio = WorldQueue(Path(temporary))
        try:
            state = studio.create({'world_name': 'PC動作確認', 'minutes': 10, 'mode': 'demo',
                                   'chat_mode': 'guided', 'input_method': 'direct',
                                   'lighting_model': 'a_all_1000', 'api_key': ''})
            identifier = state['id']
            studio.input(identifier, 'チェコのプラハの細い石畳の道。冬の夕方。')
            studio.enqueue(identifier, 'prepare')
            wait_for(studio, identifier, 'prepared', 40)
            print('Demo input and conditions: OK', flush=True)
            studio.enqueue(identifier, 'generate')
            state = wait_for(studio, identifier, 'ready', 120)
            blend = Path(state['blend'])
            digest = hashlib.sha256(blend.read_bytes()).hexdigest()
            result = subprocess.run([str(find_blender()), '--background', '--factory-startup',
                                     '--disable-autoexec', str(blend), '--python-exit-code', '1',
                                     '--python', str(ROOT/'src/streetlab/studio_viewer_blender.py'),
                                     '--', '--status', str(Path(temporary)/'viewer.json'), '--mode', 'desktop',
                                     '--self-test-desktop', str(output)],
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=60)
            if result.returncode:
                raise RuntimeError('Demo PC viewer setup failed')
            report = json.loads(output.read_text(encoding='utf-8'))
            assert report['camera_available'] and report['rendered_shading']
            assert not report['vr_addon_enabled'] and not report['openxr_requested']
            assert hashlib.sha256(blend.read_bytes()).hexdigest() == digest
            report.update(demo_queue_roundtrip=True, prepared=True, generated=True,
                          original_world_unchanged=True, external_generation_requested=False,
                          headset_required=False)
            output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
            print(json.dumps(report, ensure_ascii=False), flush=True)
        finally:
            for process in studio.processes.values():
                if process.poll() is None:
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        backend.stop_process(process)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
