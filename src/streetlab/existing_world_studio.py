"""Start after world generation: local GLB -> existing cleanup and lighting loop."""
from pathlib import Path
import hashlib
import shutil
from tkinter import messagebox

from streetlab import production_studio as backend, build_world
from streetlab.pipeline_errors import PipelineError
from streetlab.studio_desktop import Desktop
from streetlab.studio_queue import WorldQueue


def validate_source(value):
    source = Path(value).expanduser()
    if source.suffix.lower() != '.glb' or not source.is_file() or not build_world.valid_local_glb(source):
        raise ValueError('テクスチャ付きのGLBファイルを選んでください。')
    return source.resolve()


def create_existing(queue, source, minutes, model, sky_minutes=20):
    source = validate_source(source)
    state = queue.create(dict(world_name=source.stem[:100], minutes=minutes, sky_minutes=sky_minutes, lighting_model=model,
                              mode='live', chat_mode='guided', input_method='direct'))
    identifier = state['id']
    session = queue.session(identifier)
    session['settings']['existing_source'] = str(source)
    session['messages'] = []
    backend.save(queue.directory(identifier) / 'session.json', session)
    backend.save(queue.directory(identifier) / 'worker.json', {
        'status': 'prepared', 'mode': 'live', 'request': {'kind': 'existing_local_world'}})
    queue.keys.pop(identifier, None)
    return queue.state(identifier)


def source_metadata(source, _seen=()):
    """Only reuse metadata that explicitly belongs to the selected world folder."""
    source=Path(source).resolve()
    if source in _seen or len(_seen) >= 8:
        raise PipelineError('existing_world_metadata_cycle', 'local', 'メッシュの生成元の記録が循環しています。元の世界の記録を確認してください。')
    # A remeshed GLB lives outside the normal conversation/world directory.
    # Follow its explicit provenance only after verifying BOTH GLB hashes.
    mesh_plan = source.parent / 'test_plan.json'
    mesh_result = source.parent / 'result.json'
    if mesh_plan.is_file() and mesh_result.is_file():
        plan, result = backend.read(mesh_plan), backend.read(mesh_result)
        if (all(key in plan for key in ('source_world', 'source_glb', 'source_glb_sha256', 'output'))
                and all(key in result for key in ('glb', 'glb_sha256'))):
            from streetlab.sky_checkpoint import source_hash
            original = Path(plan['source_glb']).resolve()
            if (result.get('status') != 'complete' or Path(result['glb']).resolve() != source
                    or Path(plan['output']).resolve() != source.parent
                    or Path(plan['source_world']).resolve() != original.parent
                    or not original.is_file() or source_hash(source) != result['glb_sha256']
                    or source_hash(original) != plan['source_glb_sha256']):
                raise PipelineError('existing_world_metadata_mismatch', 'local',
                    '新しいメッシュと生成元の記録が一致しません。test_plan.json・result.jsonと元のGLBを確認してください。')
            return source_metadata(original, _seen=(*_seen, source))
    folder = source.parent.parent
    provenance=source.parent/'atlas_provenance.json'
    if provenance.is_file():
        expected=backend.read(provenance).get('glb_sha256')
        if expected:
            from streetlab.sky_checkpoint import source_hash
            if source_hash(source)!=expected:return None,{}
    path = folder / 'build.json'
    if path.is_file():
        config = backend.read(path).get('config', {})
        if Path(config.get('world_dir', '')).resolve() == source.parent:
            return folder, config
    handoff_file=folder/'build_handoff.json'
    if handoff_file.is_file():
        handoff=backend.read(handoff_file)
        linked=Path(handoff.get('build_dir',''))
        if (Path(handoff.get('world_dir','')).resolve()==source.parent
                and (linked/'build.json').is_file()):
            config=backend.read(linked/'build.json').get('config',{})
            if Path(config.get('world_dir','')).resolve()==source.parent:
                return linked,config
        # Handoff paths are absolute on the originating PC. Portable Atlas
        # copies retain the scene id and the original GLB hash instead.
        conditions_file=folder/'scene_conditions.json'
        if conditions_file.is_file() and provenance.is_file():
            conditions=backend.read(conditions_file)
            if (conditions.get('id')==handoff.get('conversation_hash')
                    and backend.read(provenance).get('glb_sha256')):
                from datetime import datetime
                local=datetime.fromisoformat(conditions['local_datetime'])
                return folder,{'date':local.date().isoformat(),
                    'time':local.time().isoformat(),'fold':conditions.get('fold',0)}
    return None, {}


def prepare_existing(directory, source, progress):
    folder = directory / 'build'
    job_file = folder / 'build.json'
    if job_file.is_file():
        config = backend.read(job_file)['config']
        if not config.get('existing_world_only') or config.get('existing_source') != str(source):
            raise PipelineError('existing_world_mismatch', 'local', '保存済みの処理と選択した世界が一致しません。')
        target = Path(config['world_dir']) / 'street_textured.glb'
        if not build_world.valid_local_glb(target):
            raise PipelineError('existing_world_invalid', 'local', '処理用GLBが不完全です。世界を選び直してください。')
        if config.get('existing_source_sha256') and not (target.parent/'atlas_capture_source.json').is_file():
            from streetlab.atlas_sky_geometry import stage_atlas_capture
            stage_atlas_capture(source, target, config['existing_source_sha256'])
        progress.note('この世界の保存済み処理から再開します。')
        return folder
    source = validate_source(source)
    progress.phase('mesh')
    progress.note('選んだ世界のコピーを準備しています。元のGLBは変更しません。')
    world_dir = folder / 'world'
    world_dir.mkdir(parents=True, exist_ok=True)
    target = world_dir / 'street_textured.glb'
    shutil.copy2(source, target)
    if not build_world.valid_local_glb(target):
        raise PipelineError('existing_world_invalid', 'local', 'GLBをコピーできませんでした。世界を選び直してください。')
    with target.open('rb') as handle:
        digest = hashlib.file_digest(handle, 'sha256').hexdigest()
    from streetlab.atlas_sky_geometry import stage_atlas_capture
    stage_atlas_capture(source, target, digest)
    config = backend.read(backend.ROOT / 'config/build_world.json')
    metadata, previous = source_metadata(source)
    for name in ('date', 'time', 'fold', 'reference_year', 'exposure', 'view_transform'):
        if name in previous:
            config[name] = previous[name]
    config.update(world_dir=str(world_dir), existing_world_only=True, existing_source=str(source),
                  existing_source_sha256=digest, datetime_from_prompt=False, datetime_override=True)
    build_world.capture_mode(config, True)
    config.setdefault('inventory', {})['enabled'] = False
    copied = []
    if metadata:
        for name in ('location.json', 'date_selection.json', 'time_selection.json', 'weather.json', 'atmosphere.json'):
            if (metadata / name).is_file():
                shutil.copy2(metadata / name, folder / name)
                copied.append(name)
    if not (folder / 'location.json').is_file():
        location = backend.read(backend.ROOT / 'config/time_selection.json')['default_location']
        backend.save(folder / 'location.json', {'source': 'config_default', 'location': location})
    # Location is seeded above: no conversation extraction or world creation is needed.
    (folder / 'world_prompt.txt').write_text('Existing locally selected world.\n', encoding='utf-8')
    backend.save(folder / 'input.json', {'source': str(source), 'sha256': digest,
                 'metadata_source': str(metadata) if metadata else None, 'reused_files': copied,
                 'world_generation_requested': False})
    backend.save(job_file, {'schema': 'streetlab/world-build/v1', 'status': 'created', 'config': config})
    progress.note('保存済みの照明条件を引き継ぎました。' if metadata else
                  '照明の基準に既定のプラハと設定日時を使います。')
    progress.note('世界生成を省略し、既存の清掃・消灯・撮影・照明ループへ進みます。')
    return folder


def generate_existing(directory, session, progress):
    model = session['settings']['lighting_model']
    progress.phase('lighting_check')
    backend.check_lighting_model(model)
    source = Path(session['settings']['existing_source'])
    folder = prepare_existing(directory, source, progress)
    progress.update(build_dir=str(folder))
    return backend.run_studio_build(folder, session, progress)


class ExistingDesktop(Desktop):
    def __init__(self, window):
        folder = backend.SESSIONS / 'existing-world'
        super().__init__(window, session_folder=folder, studio=WorldQueue(folder))
        window.title('prague — 生成済み世界のテスト')

    def welcome(self):
        self.setup()

    def menu(self):
        self.setup()

    def setup(self):
        self.existing_setup()

    def close(self):
        active = self.pending or self.studio.waiting or any(p.poll() is None for p in self.studio.processes.values())
        if active and not messagebox.askokcancel('テストを終了', '実行中のPC側の処理を停止して終了しますか？', parent=self.window):
            return
        for process in self.studio.processes.values():
            if process.poll() is None:
                backend.stop_process(process)
        for identifier, _action, _data in list(self.studio.waiting):
            self.studio.cancel(identifier)
        self.window.destroy()
