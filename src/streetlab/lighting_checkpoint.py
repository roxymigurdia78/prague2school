"""Keep a lighting loop's original scene and baseline photos through preparation retries."""
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory

from streetlab.lighting_status import read
from streetlab.atomic_json import save_json


def world_digest(build):
    from streetlab.sky_checkpoint import source_hash

    world = Path(read(build / 'build.json')['config']['world_dir']) / 'street_textured.glb'
    return source_hash(world)


def captures(build, placement):
    """Read live and legacy archived inputs, retaining their original comparison signatures."""
    from streetlab.lighting_search import capture_context

    candidates = [None, *sorted((build / 'sky_revisions').glob('before-audit-*'), reverse=True)]
    for archive in candidates:
        location = archive or build
        try:
            context = (capture_context(build, placement=placement, archive=archive) if archive
                       else capture_context(build, placement=placement))
            result = read(location / 'result.json')
            if archive:
                result['initial_blend'] = context[0]['blend']
                if (archive / 'camera.json').is_file():
                    result['camera_plan_file'] = str(archive / 'camera.json')
            yield context, result
        except (OSError, ValueError, KeyError, TypeError):
            continue


def checkpoint_path(build, signature):
    if not isinstance(signature, str) or not re.fullmatch(r'[0-9a-f]{64}', signature):
        return None
    return build / 'lighting_inputs' / signature


def load_checkpoint(build, signature, placement, digest=None):
    checkpoint = checkpoint_path(build, signature)
    if checkpoint is None:
        return None
    data = read(checkpoint / 'capture.json')
    if data.get('signature') != signature or data.get('placement') != placement:
        return None
    try:
        if data['world_sha256'] != (digest or world_digest(build)):
            return None
        for name, stamp in data['files'].items():
            asset = (checkpoint / name).resolve()
            if not asset.is_relative_to(checkpoint.resolve()):
                return None
            stat = asset.stat()
            if [stat.st_size, stat.st_mtime_ns] != stamp:
                return None
        scene = checkpoint / 'street_initial.blend'
        photo_dir = checkpoint / 'renders'
        spec = {**data['spec'], 'blend': str(scene)}
        result = {**data['result'], 'initial_blend': str(scene)}
        if (checkpoint / 'camera.json').is_file():
            result['camera_plan_file'] = str(checkpoint / 'camera.json')
        return (spec, photo_dir, data['groups'], data['heldout'], data['condition'], signature), result
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def preserve_capture(build, context, result, placement):
    """Copy inputs before a worker can score candidates against a mutable build."""
    spec, baseline, groups, heldout, condition, signature = context
    target = checkpoint_path(build, signature)
    if target is None:  # An in-memory context has no on-disk assets to retain.
        return
    digest = world_digest(build)
    if load_checkpoint(build, signature, placement, digest):
        return
    if target.exists():
        raise ValueError('保存済みの照明撮影データを確認できません。照明の履歴を確認してください。')
    target.parent.mkdir(parents=True, exist_ok=True)
    files = {'street_initial.blend': Path(spec['blend'])}
    for view in spec['views']:
        name = view['image']
        files['renders/' + name] = baseline / name
    camera = Path(result.get('camera_plan_file') or build / 'camera.json')
    if camera.is_file():
        files['camera.json'] = camera
    with TemporaryDirectory(prefix='.capture-', dir=target.parent) as staging:
        snapshot = Path(staging) / 'snapshot'
        stamps = {}
        for name, source in files.items():
            destination = snapshot / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
            info = destination.stat()
            stamps[name] = [info.st_size, info.st_mtime_ns]
        save_json(snapshot / 'capture.json', {'signature': signature, 'placement': placement, 'world_sha256': digest,
                  'files': stamps, 'spec': spec, 'groups': groups, 'heldout': heldout, 'condition': condition,
                  'result': result})
        snapshot.rename(target)
