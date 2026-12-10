"""Run the existing world, cleanup, location, atmosphere and preview tools together."""
import argparse
import hashlib
from contextlib import contextmanager
from datetime import date, datetime
import json
import math
import os
from pathlib import Path
import re
import shutil
import sqlite3
import struct
import subprocess
import time
import traceback
from urllib.error import HTTPError, URLError

from streetlab.paths import ROOT, CODE_DIR
from streetlab import world, conversation, prepare_world, atmosphere_reference, weather_reference
from streetlab.sky_cleanup import find_blender
from streetlab.solar_math import get_zone
from streetlab.time_selection import _local_time
from streetlab.world_api import load_api_key
from streetlab.pipeline_errors import PipelineError, error_details
from streetlab import sky_budget
from streetlab.sky_completion import sky_verified, result_needs_sky_audit


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def save(path, data):
    from streetlab.atomic_json import save_json
    save_json(path,data)


def relight_inputs(folder, source):
    from streetlab.atlas_relight import saved_cloud_cover
    from streetlab.atlas_sky_geometry import atlas_street_evidence

    weather = folder / 'weather.json'
    return {'cloud_cover': saved_cloud_cover(read(weather)) if weather.is_file() else None,
            'preserve_atlas_texture': atlas_street_evidence(source) is not None}


@contextmanager
def run_lock(folder):
    connection = sqlite3.connect(folder / 'run_lock.sqlite3', timeout=0)
    try:
        connection.execute('BEGIN EXCLUSIVE')
        yield
    finally:
        connection.rollback()
        connection.close()


def select_run(resume=False, run_dir=None, prompt_text=None):
    if run_dir:
        folder = Path(run_dir).resolve()
        if resume and not (folder / 'build.json').is_file():
            raise ValueError('再開できるbuild.jsonがありません。')
        folder.mkdir(parents=True, exist_ok=True)
        return folder
    parent = ROOT / 'outputs' / 'builds'
    jobs = sorted(parent.glob('*/build.json'))
    if jobs and (resume or read(jobs[-1]).get('status') != 'complete'):
        previous_prompt=jobs[-1].parent/'world_prompt.txt'
        changed=(not resume and prompt_text is not None and previous_prompt.is_file()
            and previous_prompt.read_text(encoding='utf-8-sig').strip()!=prompt_text.strip())
        if not changed:
            return jobs[-1].parent
        print('プロンプトが変わったため、前の世界を残して新しい保存先を作ります。',flush=True)
    if resume:
        raise ValueError('再開できる一括実行の記録がありません。')
    parent.mkdir(parents=True, exist_ok=True)
    folder = parent / datetime.now(world.JST).strftime('%Y%m%d_%H%M%S_%f')
    folder.mkdir()
    return folder



def valid_local_glb(path):
    try:
        with path.open('rb') as file:
            magic,version,length=struct.unpack('<4sII',file.read(12))
        return magic==b'glTF' and version==2 and length==path.stat().st_size
    except (OSError,struct.error):
        return False


def cleanup_state(source):
    matches = []
    for job in (ROOT / 'outputs' / 'sky_cleanup').glob('*/job.json'):
        if Path(read(job)['source']).resolve() == source.resolve():
            matches.append(job.parent)
    if not matches:
        return None, None
    checkpoint = max(matches, key=lambda p: p.name)
    state = checkpoint / 'preparation.json'
    polished = Path(read(state)['polished']) if state.is_file() else None
    return checkpoint, polished


def base_cleanup_complete(checkpoint, polished):
    if checkpoint is None or polished is None:
        return False
    state=checkpoint/'preparation.json'
    record=read(state) if state.is_file() else {}
    return (record.get('status')=='complete' and record.get('termination_reason')!='time_limit'
        and all((polished/name).is_file() for name in (
            'street_relight.blend','street_relight.glb','relight_report.json','views.json')))


def cleanup_complete(checkpoint, polished):
    return (base_cleanup_complete(checkpoint, polished)
            and sky_verified(read(checkpoint/'preparation.json')))


def archive_unverified_initialization(folder):
    retained=folder/'sky_revisions'/('before-audit-'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    retained.mkdir(parents=True)
    for name in ('street_initial.blend','result.json','initialize_request.json','camera.json','time_selection.json'):
        if (folder/name).is_file():shutil.copy2(folder/name,retained/name)
    if (folder/'renders').is_dir():
        shutil.copytree(folder/'renders', retained/'renders')
    result = read(retained/'result.json') if (retained/'result.json').is_file() else {}
    plan = result.get('capture_plan')
    if plan and Path(plan).is_file():
        shutil.copy2(plan, retained/'capture_plan.json')
    print('空の残骸確認が未完了のため、保存済みGLBから再開します。以前の初期シーンの控え: '+str(retained),flush=True)


def result_exists(folder):
    result_file = folder / 'result.json'
    if not result_file.is_file():
        return False
    result = read(result_file)
    summary=result.get('preparation_summary') or {}
    if summary.get('sky_baseline_only') and summary.get('manual_preparation_skip') is not True:
        # Uncleaned raw geometry is invalid; a bounded review is separate metadata.
        return False
    if not all(result.get(key) and Path(result[key]).is_file() for key in ('dark_blend', 'dark_glb', 'initial_blend')):
        return False
    captured=result.get('capture_enabled',True)
    job_file=folder/'build.json'
    if job_file.is_file():
        config=read(job_file)['config']
        if config.get('preserve_interior',False)!=summary.get('preserve_interior',False):
            return False
        if captured!=config.get('capture_enabled',True):
            return False
        bounded=result.get('preparation_summary') or {}
        if captured and config.get('roads', {}).get('enabled') and not bounded.get('fallback_capture') and (
                not result.get('capture_plan') or not Path(result['capture_plan']).is_file()):
            return False
        if config.get('inventory',{}).get('enabled') and not bounded.get('inventory_missing') and (
                not result.get('inventory_file') or not Path(result['inventory_file']).is_file()
                or not result.get('inventory_blend') or not Path(result['inventory_blend']).is_file()):
            return False
    if not captured:
        return (result.get('render_settings') is None and not result.get('views')
            and Path(result.get('camera_plan_file',folder/'camera.json')).is_file())
    if not result.get('render_settings') or not Path(result['render_settings']).is_file():
        return False
    manifest = Path(result['render_settings'])
    views = read(manifest).get('views', [])
    return bool(views) and all((manifest.parent / view['image']).is_file() for view in views)


def recover_saved_initialization(folder,job):
    """Resume a saved initial scene after the former review-flag false failure.

    This accepts bounded preparation without declaring its sky review complete.
    It neither edits the scene nor repeats preparation, capture or API requests.
    """
    if (job.get('failed_stage') or job.get('status')) != 'initializing_and_rendering':
        return False
    request_file=folder/'initialize_request.json'
    if not request_file.is_file() or not result_exists(folder):
        return False
    result=read(folder/'result.json')
    if result_needs_sky_audit(result):
        return False
    if not result.get('initial_scene_verified_after_reload'):
        return False
    request=read(request_file)
    if not request.get('prepared_dir') or not request.get('output'):
        return False
    prepared=Path(request['prepared_dir'])
    if (Path(request['output']).resolve()!=folder.resolve()
            or Path(result['initial_blend']).resolve()!=(folder/'street_initial.blend').resolve()
            or Path(result['dark_blend']).resolve() not in {
                (prepared/'street_relight.blend').resolve(),(folder/'street_dark.blend').resolve()}
            or Path(result['dark_glb']).resolve()!=(prepared/'street_relight.glb').resolve()
            or result.get('preparation_summary')!=request.get('preparation_summary')
            or result.get('capture_enabled',True)!=request.get('capture_enabled',True)):
        return False
    if any(Path(path).stat().st_mtime_ns<request_file.stat().st_mtime_ns
           for path in (result['initial_blend'],result.get('render_settings') or folder/'result.json',folder/'result.json')):
        return False
    if request.get('capture_plan')!=result.get('capture_plan'):
        return False
    config=job['config']
    for key,default in (('samples',None),('exposure',-2.0),('view_transform','AgX'),('capture_enabled',True)):
        if request.get(key,default)!=config.get(key,default):
            return False
    local=request.get('local_datetime','')
    if config.get('date') and not local.startswith(str(config['date'])+'T'):
        return False
    if config.get('time') and local[11:16]!=str(config['time'])[:5]:
        return False
    source=Path(config['world_dir'])/'street_textured.glb'
    expected=config.get('existing_source_sha256')
    if expected and hashlib.sha256(source.read_bytes()).hexdigest()!=expected:
        return False
    checkpoint,_=(None,None) if config.get('preserve_interior') else cleanup_state(source)
    if checkpoint and (checkpoint/'preparation.json').is_file():
        record=read(checkpoint/'preparation.json')
        result['cleanup_summary']={key:record.get(key) for key in (
            'termination_reason','reviews_completed','output_mode','policy','final_review_skipped')}
        residual=record.get('residual_cleanup') or {}
        result['cleanup_summary'].update(residual_termination_reason=residual.get('termination_reason'),
                                        sky_verified=sky_verified(record))
    result['initialization_recovered']=True
    save(folder/'result.json',result)
    job.pop('error_type',None)
    job.pop('failed_stage',None)
    job.update(status='complete',result=result)
    save(folder/'build.json',job)
    print('保存済みの初期シーンと撮影画像を確認しました。準備を繰り返さず照明ループへ進みます。',flush=True)
    print('complete',flush=True)
    return True


def capture_mode(config,enabled):
    config['capture_enabled']=enabled
    config.setdefault('roads',{})['enabled']=enabled


@contextmanager
def pinned_world_key():
    # Pin the launch credential in this process only. Editing .env for the next
    # city must not change the key between this world's generation and export.
    key=load_api_key()
    previous=os.environ.get('ATLAS_API_KEY')
    if key:
        os.environ['ATLAS_API_KEY']=key
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop('ATLAS_API_KEY',None)
        else:
            os.environ['ATLAS_API_KEY']=previous


def run_inventory(folder,prepared,config):
    from streetlab import scene_inventory
    options=config.get('inventory',{})
    if not options.get('enabled'):
        return None
    with (prepared/'street_clean.blend').open('rb') as file:
        source_digest=hashlib.file_digest(file,'sha256').hexdigest()
    identity={'source_sha256':source_digest,'rounds':options.get('rounds',2),
        'views_per_position':options.get('views_per_position',8),'model':options.get('model',scene_inventory.DEFAULT_MODEL)}
    digest=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:16]
    destination=folder/'inventory'/digest
    destination.mkdir(parents=True,exist_ok=True)
    # Initialization adds per-world metadata to the dark .blend. Keep this
    # inspection copy immutable so resuming does not invalidate the detections.
    source=destination/'source.blend'
    if not source.exists():
        shutil.copy2(prepared/'street_relight.blend',source)
        shutil.copy2(prepared/'views.json',destination/'views.json')
    complete=(destination/'result.json').is_file() and (destination/'inventory.json').is_file() and (destination/'street_mapped.blend').is_file()
    if not complete:
        args=[str(source),'--continue-dir' if (destination/'job.json').is_file() else '--output',str(destination),
            '--rounds',str(identity['rounds']),'--views-per-position',str(identity['views_per_position']),
            '--model',identity['model']]
        if config.get('preparation_snapshot_root'):
            args+=['--snapshot-root',config['preparation_snapshot_root']]
        scene_inventory.main(args)
    result=read(destination/'result.json')
    inventory=read(destination/'inventory.json')
    if result.get('lights_added')!=0 or result.get('materials_changed') is not False or inventory.get('lighting_assigned') is not False:
        raise ValueError('検出結果が位置記録のみになっていません。照明・材質は初期状態で変更できません。')
    return {**result,'inventory':str(destination/'inventory.json'),'blend':str(destination/'street_mapped.blend')}


def show_result(result):
    residual=result.get('sky_residual_cleanup')
    if residual:
        from streetlab.sky_residual_loop import REASONS as residual_reasons
        print('空の線・面:',residual_reasons.get(residual['termination_reason'],residual['termination_reason']),
              '（残骸の確認が必要）' if residual.get('needs_review') else '',flush=True)
    summary=result.get('cleanup_summary')
    if summary:
        from streetlab.cleanup_convergence import REASONS
        print('清掃の終了理由:',REASONS.get(summary.get('termination_reason'),summary.get('termination_reason')),
            '確認'+str(summary.get('reviews_completed'))+'回',flush=True)
    print('照明ゼロ:',result['dark_blend'],flush=True)
    print('大気を反映した初期状態:',result.get('preferred_initial_blend',result['initial_blend']),flush=True)
    if result.get('inventory_file'):
        print('窓・街灯・ランタンの検出結果:',result['inventory_file'],flush=True)
    if result.get('render_settings'):
        print('画像と設定:',result['render_settings'],flush=True)
    else:
        print('撮影は省略しました。カメラ位置の土台はcamera.jsonに保存しています。',flush=True)


def build_environment(folder, config):
    from streetlab.atlas_inputs import remove_layout
    from streetlab.world_reference import scene_environment

    if config.get('preserve_interior'):
        return 'underwater' if config.get('sky_environment')=='underwater' else 'indoor'
    existing_source=config.get('existing_source')
    if existing_source:
        directory=Path(existing_source).parent
        for record_path in (directory/'atlas_provenance.json',directory/'world.json'):
            if not record_path.is_file():
                continue
            try:
                record=read(record_path)
            except (OSError,ValueError):
                continue
            if not isinstance(record,dict):
                continue
            prompt=record.get('research_prompt')
            if record.get('provider')=='atlas' and isinstance(prompt,str) and prompt.strip():
                return scene_environment(remove_layout(prompt))
        if directory.name=='world':
            original=directory.parent/'world_prompt.txt'
            if original.is_file():
                return scene_environment(remove_layout(original.read_text(encoding='utf-8-sig')))
    prompt_file=folder/'world_prompt.txt'
    if prompt_file.is_file():
        return scene_environment(remove_layout(prompt_file.read_text(encoding='utf-8-sig')))
    return 'unspecified'


def refine_existing_build(folder):
    """Repair the saved world's sky and publish a new initial file, preserving originals."""
    from streetlab import sky_residual_loop
    job=read(folder/'build.json')
    environment=build_environment(folder, job['config'])
    if environment in {'indoor','underwater'}:
        structure='水面を保持' if environment=='underwater' else '天井を保持'
        raise ValueError(f'準備時に{structure}する世界のため、空の再清掃は対象外です。')
    source=Path(job['config']['world_dir'])/'street_textured.glb'
    if not valid_local_glb(source) or not (folder/'initialize_request.json').exists():
        raise ValueError('既存のGLB・初期設定が必要です。先に通常のbuild --resumeを実行してください。')
    checkpoint,prepared=cleanup_state(source)
    if prepared is None:raise ValueError('保存済みの清掃結果が見つかりません。')
    print('保存済みWorldの空を再清掃します。World APIは呼びません。',flush=True)
    from streetlab.cleanup_cache import refresh_atlas_checkpoint
    from streetlab.sky_cleanup import DEFAULT_MODEL
    refreshed=refresh_atlas_checkpoint(source,checkpoint,DEFAULT_MODEL)
    if refreshed!=checkpoint:
        options=[str(source)]
        if refreshed:options+=['--continue-dir',str(refreshed)]
        prepared=prepare_world.main(options)
        checkpoint,_=cleanup_state(source)
    else:
        prepared=sky_residual_loop.run(prepared,recheck=True)
    revision=folder/'sky_revisions'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    revision.mkdir(parents=True)
    request=read(folder/'initialize_request.json')
    request.update(output=str(revision),prepared_dir=str(prepared),capture_enabled=False)
    request.update(relight_inputs(folder, source))
    request.pop('capture_plan',None);request.pop('capture_source',None)
    save(revision/'initialize_request.json',request)
    with (revision/'initialize.log').open('w',encoding='utf-8') as log:
        completed=subprocess.run([str(find_blender()),'--background','--disable-autoexec','--factory-startup',
            '--python-exit-code','1','--python',str(CODE_DIR/'build_world_blender.py'),'--',
            str(revision/'initialize_request.json')],stdin=subprocess.DEVNULL,stdout=log,
            stderr=subprocess.STDOUT,timeout=300)
    if completed.returncode:raise RuntimeError('空の修正版の初期化で停止しました: '+str(revision/'initialize.log'))
    result=read(revision/'result.json')
    previous=read(folder/'result.json') if (folder/'result.json').exists() else None
    if previous:save(revision/'previous_result.json',previous)
    # Geometry coordinates/floor did not move. Preserve the previously verified
    # road camera pose instead of replacing it with a generic inspection pose.
    if (folder/'camera.json').exists():
        camera=read(folder/'camera.json')
        camera.update(source_blend=result['initial_blend'],
            compatible_blends=[result['initial_blend'],result['dark_blend']])
        save(revision/'camera.json',camera)
        if previous:result['camera_plan_views']=previous.get('camera_plan_views',result['camera_plan_views'])
    result.update(sky_revision=str(revision),previous_result=str(revision/'previous_result.json') if previous else None)
    save(revision/'result.json',result)
    save(folder/'result.json',result)
    if checkpoint and (checkpoint/'preparation.json').exists():
        state=read(checkpoint/'preparation.json')
        state.update(polished=str(prepared),residual_cleanup=sky_residual_loop.summary(prepared))
        save(checkpoint/'preparation.json',state)
    job.update(status='complete',result=result,prepared_dir=str(prepared),sky_revision=str(revision))
    capture_mode(job['config'],False)
    save(folder/'build.json',job)
    print('以前のBlenderと写真は保持し、空の修正版を別ファイルで保存しました。',flush=True)
    show_result(result)
    return folder


def resolve_scene_time(config, location, folder):
    target=folder/'time_selection.json'
    if target.exists():
        return datetime.fromisoformat(read(target)['local_datetime'])
    extracted=read(folder/'extraction.json') if (folder/'extraction.json').exists() else {}
    date_input=extracted.get('date_constraints',{})
    time_input=extracted.get('time_constraints',{})
    use_prompt=(config.get('datetime_from_prompt',False) and not config.get('datetime_override',False)
        and (extracted.get('season') or date_input) and (extracted.get('time_of_day') or time_input))
    if use_prompt:
        date_input={**date_input,'season':extracted.get('season'),
                    'hemisphere':'north' if location['latitude']>=0 else 'south'}
        time_input={**time_input,'period':extracted.get('time_of_day')}
    else:
        date_input={'date':config['date']}
        time_input={'time':config['time']}
        if config.get('fold') is not None:time_input['fold']=config['fold']
    date_input={k:v for k,v in date_input.items() if v is not None}
    time_input={k:v for k,v in time_input.items() if v is not None}
    chosen_date=conversation.resolve_date(date_input,seed=42)
    chosen_time=conversation.resolve_time(location,chosen_date,time_input,seed=42,
                                         prefer_explicit_clock=True)
    save(folder/'date_selection.json',chosen_date)
    save(target,chosen_time)
    return datetime.fromisoformat(chosen_time['local_datetime'])


def execute(folder, *, stopped_at=None, preparation_limit=None):
    job_file = folder / 'build.json'
    job = read(job_file)
    config = job['config']
    resume_stage=job.get('failed_stage') or job.get('status')
    previous_update=job_file.stat().st_mtime
    preparation_started=time.monotonic()
    preparation_wall=time.time()
    world_dir = Path(config['world_dir'])
    environment=build_environment(folder, config)
    preserve_overhead=environment in {'indoor','underwater'}
    config['sky_environment']=environment
    if preserve_overhead:
        config['preserve_interior']=True
        config.setdefault('roads',{})['enabled']=False
        config.setdefault('inventory',{})['enabled']=False
        config['preparation_minutes']=config.get('preparation_minutes') or config.get('sky_minutes') or 20
        if job.get('status') in {'complete','interrupted'}:
            save(job_file,job)
    elif environment=='mixed':
        print('屋内外・水面をまたぐ場面: 撮影画像で開いた空を確認し、天井や水面を保護します。',flush=True)
    if config.get('existing_world_only') and not valid_local_glb(world_dir / 'street_textured.glb'):
        raise PipelineError('existing_world_invalid', 'local',
                            '選択したGLBが見つからないか、不完全です。元の世界を選び直してください。')
    if recover_saved_initialization(folder,job):
        return folder
    saved_result=read(folder/'result.json') if (folder/'result.json').is_file() else {}
    missing_sky_audit=result_needs_sky_audit(saved_result)
    if job.get('status') == 'complete' and result_exists(folder) and not missing_sky_audit:
        print('保存済みの一括実行は完了しています。', flush=True)
        show_result(job['result'])
        return folder
    if missing_sky_audit:
        archive_unverified_initialization(folder)

    def stage(name, **changes):
        if name!='interrupted':
            job.pop('error_type',None)
            job.pop('failed_stage',None)
        job.update(status=name, **changes)
        save(job_file, job)
        print(name, flush=True)

    try:
        stage('location')
        location_file = folder / 'location.json'
        if not location_file.exists():
            if config.get('place'):
                extraction = {'place_name': config['place'], 'place_query': config['place'],
                    'place_country': config.get('country'), 'place_relation': 'inspired_by',
                    'evidence': {'place_name': config['place']}}
            else:
                extraction_file = folder / 'extraction.json'
                if not extraction_file.exists():
                    extraction, backend = conversation.extract([{'role': 'user', 'content':
                        (folder / 'world_prompt.txt').read_text(encoding='utf-8')}],require_marble_scene=False)
                    save(extraction_file, extraction)
                    save(folder / 'backend.json', backend)
                extraction = read(extraction_file)
            location, record = conversation.resolve_location(extraction, None, folder)
            if location.get('elevation') is None:
                raise ValueError('地点の標高が取得できません。別の地名を--placeで指定してください。')
            save(location_file, {'schema': 'streetlab/conversation-location/v1', **record})
        location = read(location_file)['location']
        when = resolve_scene_time(config,location,folder)
        if config.get('weather_enabled') and not (folder/'weather.json').exists():
            stage('weather')
            save(folder/'weather.json',weather_reference.fetch_weather(location,when,
                reference_year=config['reference_year']))
        # Validate atmosphere coverage and licensing/dependencies before paid world generation.
        atmosphere_reference.plan_atmosphere(location, when, reference_year=config['reference_year'])
        atmosphere_file = folder / 'atmosphere.json'
        if not atmosphere_file.exists():
            stage('atmosphere')
            reference = atmosphere_reference.fetch_atmosphere(location, when,
                reference_year=config['reference_year'])
            save(atmosphere_file, reference)
        source = world_dir / 'street_textured.glb'
        if valid_local_glb(source):
            print('保存済みGLBを再利用します。World APIへの再照会・再生成は行いません。',flush=True)
        else:
            if config.get('existing_world_only'):
                raise PipelineError('existing_world_invalid', 'local', '処理用GLBが不完全です。元の世界を選び直してください。')
            stage('world')
            key = load_api_key()
            if not key:
                raise ValueError('ATLAS_API_KEYがありません。')
            # Atlas has no Marble credits endpoint or compatible flat GLB price.
            previous = world.OUT
            atlas_started = time.monotonic()
            try:
                world.main(['generate', '--run-dir', str(world_dir), '--prompt-file', str(folder / 'world_prompt.txt'),
                            '--model', config['model']])
                stage('mesh')
                world.main(['mesh', '--run-dir', str(world_dir)])
            finally:
                world.OUT = previous
                # Remote multi-task generation can take longer than local cleanup.
                # Keep the preparation allowance for atmosphere/cleanup/inventory/roads.
                atlas_seconds = time.monotonic() - atlas_started
                preparation_started += atlas_seconds
                preparation_wall += atlas_seconds
                print('Atlasの生成・GLB取得時間は、ローカル準備の時間上限に含めません。', flush=True)
            if not valid_local_glb(source):
                raise ValueError('テクスチャ付きGLBがないか、不完全です。mesh_export.jsonを確認してください。')
        preparation_summary=None
        road_config=config.get('roads',{})
        if config.get('preparation_minutes') is not None:
            from streetlab.preparation import run as prepare_bounded
            checkpoint,polished,inventory,road_plan,preparation_summary=prepare_bounded(
                folder,source,config,stage,started_at=preparation_wall,
                prior_seconds=time.monotonic()-preparation_started,resume_from=resume_stage,
                stopped_at=stopped_at or previous_update, live_limit=preparation_limit)
            initialization_started=time.monotonic()
        else:
            stage('cleanup')
            with sky_budget.limit(config.get('sky_minutes'), folder/'sky_budget.json'):
                checkpoint, polished = cleanup_state(source)
                from streetlab.cleanup_cache import refresh_atlas_checkpoint
                from streetlab.sky_cleanup import DEFAULT_MODEL
                refreshed = refresh_atlas_checkpoint(source, checkpoint, DEFAULT_MODEL)
                if refreshed != checkpoint:
                    checkpoint, polished = refreshed, None
                if not base_cleanup_complete(checkpoint,polished):
                    options = [str(source)]
                    if checkpoint:
                        options += ['--continue-dir', str(checkpoint)]
                    polished = prepare_world.main(options)
                # Cap removal and residual inspection share the same time budget.
                from streetlab import sky_residual_loop
                stage('sky_line_detection_and_cleanup')
                polished=sky_residual_loop.run(polished)
                if checkpoint and (checkpoint/'preparation.json').exists():
                    prepared_state=read(checkpoint/'preparation.json')
                    prepared_state.update(polished=str(polished),residual_cleanup=sky_residual_loop.summary(polished))
                    save(checkpoint/'preparation.json',prepared_state)
            inventory=None
            if config.get('inventory',{}).get('enabled'):
                stage('detecting_windows_and_fixtures',prepared_dir=str(polished))
                inventory=run_inventory(folder,polished,config)
            road_plan=None
            if config.get('capture_enabled',True) and road_config.get('enabled'):
                from streetlab.roads.explore_world import main as explore_roads
                import hashlib
                road_source=polished/'street_clean.blend'
                road_digest=hashlib.sha256(road_source.read_bytes()).hexdigest()
                road_folder=folder/'roads'/road_digest[:16]
                road_plan=road_folder/'panoramas/capture_plan.json'
                complete_roads=False
                if road_plan.is_file() and (road_folder/'world_map.json').is_file():
                    plan=read(road_plan)
                    complete_roads=(bool(plan.get('views'))
                        and all((road_plan.parent/v['image']).is_file() for v in plan['views'])
                        and (road_plan.parent/'review/findings.json').is_file())
                if not complete_roads:
                    stage('road_recognition_and_camera_planning',prepared_dir=str(polished),road_run_dir=str(road_folder))
                    options=[str(road_source),'--resume' if (road_folder/'run.json').exists() else '--output',str(road_folder)]
                    for key in ('eye','step','spacing','rounds','stations','panoramas'):
                        options+=['--'+key,str(road_config[key])]
                    explore_roads(options)
                stage('roads_complete',road_plan=str(road_plan),road_map=str(road_folder/'world_map.json'))
        stage('initializing_and_rendering' if config.get('capture_enabled',True) else 'initializing', prepared_dir=str(polished))
        request = {'prepared_dir': str(polished), 'location': location,
            'local_datetime': when.isoformat(), 'atmosphere_file': str(atmosphere_file),
            'output': str(folder), 'width': config['width'], 'height': config['height'],
            'samples': config['samples'],'exposure':config.get('exposure',-2.0),
            'view_transform':config.get('view_transform','AgX'),
            'capture_enabled':config.get('capture_enabled',True),
            'preparation_summary':preparation_summary}
        request.update(relight_inputs(folder, source))
        if inventory:
            request.update(inventory_file=inventory['inventory'],inventory_blend=inventory['blend'])
        if road_plan:
            request.update(capture_plan=str(road_plan),capture_source=str(polished/'street_clean.blend'),
                width=road_config.get('width',config['width']),height=road_config.get('height',config['height']))
        previous_request=read(folder/'initialize_request.json') if (folder/'initialize_request.json').is_file() else None
        existing_result_valid=result_exists(folder)
        save(folder / 'initialize_request.json', request)
        if missing_sky_audit or previous_request!=request or not existing_result_valid:
            diagnostic=folder/'initialization_error.json'
            if diagnostic.exists():
                diagnostic.rename(folder/('initialization_error.'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.json'))
            with (folder / 'initialize.log').open('w', encoding='utf-8') as log:
                completed = subprocess.run([str(find_blender()), '--background', '--disable-autoexec',
                    '--factory-startup', '--python-exit-code', '1', '--python',
                    str(CODE_DIR / 'build_world_blender.py'), '--', str(folder / 'initialize_request.json')],
                    stdout=log, stderr=subprocess.STDOUT)
            if completed.returncode:
                details=read(diagnostic) if diagnostic.is_file() else {}
                if details.get('code')=='indoor_floor_unrecognized':
                    raise PipelineError('indoor_floor_unrecognized','local',
                        '屋内GLBに撮影に使える平らな床を確認できません。保存済みGLBと今回のinitialize.logを確認してください。')
                if details.get('code') in {'capture_floor_invalid','capture_plan_invalid'}:
                    raise PipelineError(details['code'],'local',
                        '撮影カメラと道路の床位置が一致しません。保存済みの撮影計画を確認してください。準備全体のやり直しや世界の再生成は不要です。今回のbuild/initialization_error.jsonとinitialize.logを確認してください。')
                raise PipelineError('initialization_blender_failed','local',
                    f'光と空の初期設定でBlenderが停止しました（終了コード {completed.returncode}）。今回のbuild/initialize.logを確認してください。')
        if not result_exists(folder):
            raise PipelineError('initialization_outputs_incomplete','local',
                '初期シーンまたは撮影画像・設定がそろっていません。今回のbuild/initialize.logを確認してください。')
        result = read(folder / 'result.json')
        if preparation_summary is not None:
            preparation_elapsed = preparation_summary.get('elapsed_seconds', initialization_started-preparation_started)
            preparation_summary['total_elapsed_seconds']=preparation_elapsed+time.monotonic()-initialization_started
            preparation_summary['completed_at']=time.time()
            result['preparation_summary']=preparation_summary
            save(folder/'preparation_summary.json',preparation_summary)
            budget=read(folder/'preparation_budget.json')
            budget.update(total_elapsed_seconds=preparation_summary['total_elapsed_seconds'],
                          completed_at=preparation_summary['completed_at'])
            save(folder/'preparation_budget.json',budget)
            save(folder/'result.json',result)
        reused_preparation = (preparation_summary or {}).get('reused_from_build')
        if reused_preparation:
            if preparation_summary.get('reused_initialized_geometry'):
                previous_cleanup = read(Path(reused_preparation) / 'result.json').get('cleanup_summary')
                if previous_cleanup:
                    result['cleanup_summary'] = previous_cleanup
                    save(folder/'result.json', result)
        elif checkpoint is None and not preserve_overhead and not (preparation_summary or {}).get('manual_preparation_skip'):
            checkpoint,_=cleanup_state(source)
        if checkpoint and (checkpoint/'preparation.json').is_file():
            cleanup_record=read(checkpoint/'preparation.json')
            result['cleanup_summary']={key:cleanup_record.get(key) for key in (
                'termination_reason','reviews_completed','output_mode','policy','final_review_skipped')}
            residual = cleanup_record.get('residual_cleanup') or {}
            result['cleanup_summary'].update(residual_termination_reason=residual.get('termination_reason'),
                                            sky_verified=sky_verified(cleanup_record))
            save(folder/'result.json',result)
        stage('complete', result=result)
        show_result(result)
        return folder
    except Exception as exc:
        # Do not log provider exception bodies, which can contain credentials.
        failed_stage = job.get('status')
        stage('interrupted', error_type=type(exc).__name__, failed_stage=failed_stage)
        if failed_stage in {'initializing','initializing_and_rendering'}:
            frames=[{'file':Path(frame.filename).name,'line':frame.lineno,'function':frame.name}
                    for frame in traceback.extract_tb(exc.__traceback__)[-6:]]
            save(folder/'initialization_error.json',{'error_type':type(exc).__name__,'stage':failed_stage,
                'initialize_log_exists':(folder/'initialize.log').is_file(),'frames':frames})
            if not isinstance(exc,PipelineError):
                raise PipelineError('initialization_setup_failed','local',
                    '光と空の初期設定へ渡す準備で停止しました。今回のbuild/initialization_error.jsonを確認してください。'
                    f'（{type(exc).__name__}）') from None
        if isinstance(exc, PipelineError):
            raise
        if isinstance(exc, (HTTPError, URLError, TimeoutError)) or isinstance(getattr(exc, 'status_code', None), int):
            details = error_details(exc, failed_stage)
            raise PipelineError(details['error_code'], details['error_service'],
                                details['error'], details['error_http_status']) from None
        if isinstance(exc, (ValueError, RuntimeError, atmosphere_reference.AtmosphereError)):
            message = re.sub(r'https?://\S+', '[URL]', str(exc))
            secret = load_api_key()
            if secret:
                message = message.replace(secret, '[API KEY]')
            raise RuntimeError(message) from None
        raise RuntimeError(f'{type(exc).__name__}で停止しました。同じコマンドまたは--resumeで再開できます。') from None


def main(argv=None):
    parser = argparse.ArgumentParser(description='プロンプト→世界→GLB→清掃・消灯→地名・大気→窓/街灯の検出→初期Blenderまで一括実行')
    parser.add_argument('--prompt-file', type=Path)
    parser.add_argument('--place', help='地名を明示。省略時は既存HPC抽出でプロンプトから取得')
    parser.add_argument('--country', help='地名を明示するときの国コード（CZ等）')
    parser.add_argument('--date', help='描画日。省略時はconfig/build_world.json')
    parser.add_argument('--time', help='地点の現地時刻。省略時はconfig/build_world.json')
    parser.add_argument('--fold', type=int, choices=(0, 1))
    parser.add_argument('--model', choices=world.GENERATION_CREDITS)
    parser.add_argument('--world-dir', type=Path, help='既存世界を使う。新規の世界生成を行わない')
    parser.add_argument('--run-dir', type=Path, help='一括実行の保存先を指定')
    parser.add_argument('--resume', action='store_true', help='最新の一括実行を再開。新規生成しない')
    parser.add_argument('--dry-run', action='store_true', help='設定表示のみ。APIも保存も行わない')
    parser.add_argument('--lighting-minutes',type=float,help='--with-lighting-search の探索時間。省略時30分')
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--initialize-only',action='store_true',help='道路探索・本撮影を省き、初期Blenderとカメラ位置の土台まで保存')
    mode.add_argument('--with-capture',action='store_true',help='道路探索と本撮影も実行。初期状態だけの既存世界にも追加できる')
    mode.add_argument('--with-lighting-capture',action='store_true',
                      help='初期Blenderから昼光比較を撮影。--resume時は撮影だけ実行')
    mode.add_argument('--with-lighting-search', action='store_true',
                      help='道路の本撮影後に照明設定の反復探索を実行')
    mode.add_argument('--refine-sky',action='store_true',help='既存世界の空を再清掃し、元を残して初期Blenderの修正版を作成')
    args = parser.parse_args(argv)
    if args.lighting_minutes is not None and (not args.with_lighting_search or not math.isfinite(args.lighting_minutes) or args.lighting_minutes<=0):
        parser.error('--lighting-minutes は --with-lighting-search と一緒に、0より大きい分数を指定してください。')
    if args.refine_sky and not args.resume:parser.error('--refine-skyには--resumeを指定してください。')
    config = read(ROOT / 'config/build_world.json')
    config.setdefault('inventory', {})['enabled'] = False
    requested_capture=False if args.initialize_only else True if args.with_capture or args.with_lighting_search else None
    if requested_capture is not None:
        capture_mode(config,requested_capture)
    for key in ('place', 'country', 'date', 'time', 'fold', 'model'):
        if getattr(args, key) is not None:
            config[key] = getattr(args, key)
    if args.date is not None or args.time is not None:
        config['datetime_override']=True
    prompt_file = (args.prompt_file or ROOT / config.pop('prompt_file')).resolve()
    if args.resume and any(getattr(args, key) is not None for key in (
            'prompt_file', 'place', 'country', 'date', 'time', 'fold', 'model', 'world_dir')):
        parser.error('--resumeでは保存済み条件を使います。条件の変更はできません。')
    if args.country and not args.place:
        parser.error('--countryは--placeと一緒に指定してください。')
    if args.world_dir:
        world_dir = args.world_dir.resolve()
        if not (world_dir / 'generate_request.json').is_file() or not any((world_dir / name).is_file()
                for name in ('world.json', 'generate_operation.json', 'generate_submission_pending.json')):
            parser.error('--world-dirには既存の生成記録が必要です。')
        original = read(world_dir / 'generate_request.json')
        config['model'] = original['model']
        text = original['world_prompt']['text_prompt']
    else:
        world_dir = None
        text = None
    if args.dry_run:
        if text is None and not args.resume:
            text = prompt_file.read_text(encoding='utf-8-sig').strip()
        date.fromisoformat(config['date'])
        print(json.dumps({'config': config, 'prompt_file': str(prompt_file),
            'reuse_world_dir': str(world_dir) if world_dir else None,
            'text_prompt': text, 'api_called': False, 'lighting_search': args.with_lighting_search},
            ensure_ascii=False, indent=2))
        return
    if not args.resume and text is None:
        text=prompt_file.read_text(encoding='utf-8-sig').strip()
    folder = select_run(args.resume, args.run_dir,prompt_text=text)
    if args.resume and args.with_lighting_capture:
        from streetlab.lighting_capture import capture
        capture([folder])
        return folder
    with run_lock(folder):
        if not (folder / 'build.json').exists():
            if text is None:
                text = prompt_file.read_text(encoding='utf-8-sig').strip()
            if not text:
                raise ValueError('プロンプトが空です。')
            date.fromisoformat(config['date'])
            config['world_dir'] = str(world_dir or folder / 'world')
            config['prompt_source'] = str(prompt_file)
            (folder / 'world_prompt.txt').write_text(text, encoding='utf-8')
            save(folder / 'build.json', {'schema': 'streetlab/world-build/v1', 'status': 'created', 'config': config})
        else:
            saved_job=read(folder/'build.json')
            saved = saved_job['config']
            if world_dir is not None and Path(saved['world_dir']).resolve() != world_dir:
                raise ValueError('別の世界の一括処理が途中です。--run-dirで別の新しい保存先を指定してください。')
            if requested_capture is not None:
                capture_mode(saved,requested_capture)
                if args.with_lighting_search:
                    saved.setdefault('inventory', {})['enabled'] = False
                save(folder/'build.json',saved_job)
            print('保存済みのプロンプト・地点・日時で再開します。', flush=True)
        print('一括実行の保存先:', folder, flush=True)
        with pinned_world_key():
            if args.refine_sky:return refine_existing_build(folder)
            completed = execute(folder)
        if args.with_lighting_capture:
            from streetlab.lighting_capture import capture
            capture([folder])
        if args.with_lighting_search:
            from streetlab.lighting_search import run_search
            run_search(completed,minutes=args.lighting_minutes,placement='off')
        return completed


if __name__ == '__main__':
    try:
        main()
    except (RuntimeError, ValueError, OSError, sqlite3.Error, subprocess.CalledProcessError) as exc:
        print('停止:', str(exc), flush=True)
        raise SystemExit(1) from None
        raise SystemExit(1)
