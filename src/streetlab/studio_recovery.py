"""Explicit recovery of saved worlds, without entering world generation."""
import json
from pathlib import Path
import re
import shutil
import uuid
from datetime import datetime

from streetlab.atlas_client import read,save,valid_glb
from streetlab.paths import ROOT


def build_directory(directory,state):
    candidates=[]
    if state.get('build_dir'):candidates.append(Path(state['build_dir']))
    if state.get('conversation_dir'):
        handoff=Path(state['conversation_dir'])/'build_handoff.json'
        if handoff.is_file():candidates.append(Path(read(handoff)['build_dir']))
    if not candidates and state.get('status') == 'cancelled':
        candidates.extend(path.parent for path in sorted((directory / 'restarts').glob('*/build.json'), reverse=True))
    candidates.append(Path(directory)/'build')
    for path in candidates:
        if (path / 'build.json').is_file():
            return path.resolve()

    # Older cancellation replaced the worker record. Recover only a build that
    # explicitly references this session's own conversation file.
    original = directory / 'conversation.json'
    if state.get('status') == 'cancelled' and original.is_file():
        for job in sorted((ROOT / 'outputs/builds').glob('*/build.json'), reverse=True):
            try:
                source = read(job)['config'].get('conversation_source')
                if source and Path(source).resolve() == original.resolve():
                    return job.parent.resolve()
            except (OSError, ValueError, KeyError, TypeError):
                continue
    return None


def prior_attempt(directory, state):
    """Keep previous timestamps before the queue replaces the worker record."""
    if state.get('queued_action') and 'resume_timing' in state:
        return state['resume_timing']
    from streetlab.work_clock import seconds

    stopped = seconds(state.get('stopped_at'))
    if not stopped and state.get('status') == 'error':
        stopped = seconds(state.get('updated_at'))
    worker = directory / 'worker.json'
    if not stopped and state.get('status') == 'cancelled' and worker.is_file():
        stopped = worker.stat().st_mtime
    log = directory / 'pipeline.log'
    if not stopped and log.is_file():
        stopped = log.stat().st_mtime
    return {**{key: state[key] for key in ('phase', 'phase_started_at', 'search_dir') if key in state},
            'stopped_at': stopped}


def lighting_ancestors(build):
    """Follow restarts only while the original world and time settings match."""
    from streetlab.lighting_status import read as read_lighting
    from streetlab.sky_checkpoint import source_hash

    candidate = Path(build).resolve()
    seen = set()
    while candidate not in seen:
        seen.add(candidate)
        yield candidate
        job = read_lighting(candidate / 'build.json')
        restart = read_lighting(candidate / 'restart.json')
        try:
            previous = Path(restart['source_build']).resolve()
            if previous in seen:
                break
            prior_config = read_lighting(previous / 'build.json')['config']
            config = job['config']
            old_world = (Path(prior_config['world_dir']) / 'street_textured.glb').resolve()
            current_world = (Path(config['world_dir']) / 'street_textured.glb').resolve()
            if (old_world != Path(restart['source_world']).resolve()
                    or any(config.get(key) != prior_config.get(key) for key in ('date', 'time', 'fold'))
                    or not valid_glb(old_world) or not valid_glb(current_world)
                    or source_hash(old_world) != source_hash(current_world)):
                break
        except (OSError, ValueError, TypeError, KeyError):
            break
        candidate = previous


def lighting_builds(build, directory):
    known = set(lighting_ancestors(build))
    for record in Path(directory).glob('restarts/*/restart.json'):
        related = set(lighting_ancestors(record.parent))
        if known.intersection(related):
            known.update(related)
    return sorted(known)


def lighting_history(build, directory, settings, state):
    from streetlab.lighting_status import compatible_captures, counts, lighting_time, owned_runs, read as read_lighting
    from streetlab.work_clock import seconds

    rows = []
    model = settings.get('lighting_model')
    timing = {**state, 'stopped_at': state.get('stopped_at') or state.get('updated_at')}
    for candidate in lighting_builds(build, directory):
        compatible = compatible_captures(candidate, model, placement='off')
        runs = owned_runs(candidate)
        job = read_lighting(candidate / 'build.json')
        if not runs and job.get('failed_stage'):
            rows.append({'build_dir': str(candidate), 'run': str(candidate),
                         'started_at': (candidate / 'build.json').stat().st_mtime,
                         'status': '照明前に停止', 'resumable': False, 'before_lighting': True,
                         'completed_rounds': 0, 'image_judgments': 0,
                         'elapsed_seconds': None, 'remaining_seconds': None})
        for folder, metadata, stamp in runs:
            progress = counts(folder)
            elapsed, finished = lighting_time(folder, timing)
            status = '探索終了' if finished else '中断・未完了'
            failure = read_lighting(folder / 'studio_error.json')
            if failure or (state.get('status') == 'error' and state.get('search_dir') == str(folder)):
                status = 'エラーで停止'
                failure = failure or state
            if state.get('status') == 'generating' and state.get('search_dir') == str(folder):
                status = '実行中'
            limit = seconds(settings.get('minutes')) or seconds(metadata.get('minutes'))
            try:
                stamp = datetime.fromisoformat(metadata['created_at']).timestamp()
            except (KeyError, ValueError, TypeError):
                pass
            rows.append({'build_dir': str(candidate), 'run': str(folder), 'started_at': stamp,
                         'status': status, 'model': metadata.get('model'), 'error': failure.get('error_code'),
                         'elapsed_seconds': elapsed, 'remaining_seconds': max(0, limit*60-elapsed),
                         'finished': finished, 'resumable': folder in compatible, **progress})
    return sorted(rows, key=lambda row: row['started_at'], reverse=True)


def furthest_lighting_run(build, directory, model, timing):
    from streetlab.lighting_status import owned_runs, resume_priority

    choices = [(resume_priority(folder, timing), modified, candidate, folder)
               for candidate in lighting_builds(build, directory)
               for folder, metadata, modified in owned_runs(candidate)
               if model is None or metadata.get('model') == model]
    if choices:
        priority, _, candidate, folder = max(choices)
        if any(priority):
            return candidate, folder
    return Path(build).resolve(), None


def describe(directory,state):
    if state['settings'].get('mode')!='live':return None
    try:
        build=build_directory(directory,state)
        if build is None:return None
        job=read(build/'build.json');source=Path(job['config']['world_dir'])/'street_textured.glb'
        if not valid_glb(source):return None
        phase=state.get('error_stage') or job.get('failed_stage') or state.get('phase') or job.get('status')
        if job.get('status')=='complete':
            from streetlab.build_world import result_exists
            if result_exists(build):phase='lighting_prepare'
        if state.get('sky_audit_missing'):
            stage='空の未完了の確認';reuse='保存済みの世界と清掃済み形状'
        elif phase in {'roads','road_recognition_and_camera_planning'}:
            stage='道の準備';reuse='清掃済みの形状と、保存済みの道路情報'
        elif phase in {'initializing','initializing_and_rendering','initialization'}:
            stage='光と空の初期設定';reuse='空の清掃と道路の準備結果'
        elif phase in {'lighting','lighting_prepare','finalizing','evaluation_export','complete'}:
            stage='照明ループ・結果の保存';reuse='準備済みの世界と、同じ条件で保存された照明ループの記録'
        else:
            stage='保存済みの工程';reuse='完了している処理と画像'
        return {'build_dir':str(build),'source':str(source.resolve()),'resume_stage':stage,
                'resume_text':stage+'から再開します。'+reuse+'のうち、有効な保存結果を再利用します。',
                'restart_text':'生成済みの世界から、空の処理・道の検出・照明ループを最初から実行します。前の結果も残します。',
                'world_generation_requested':False}
    except (OSError,ValueError,KeyError,TypeError):return None


def restart_build(directory,previous):
    """New preparation identity and cleanup source path; retain every old result."""
    previous=Path(previous).resolve();job=read(previous/'build.json')
    source=Path(job['config']['world_dir'])/'street_textured.glb'
    if not valid_glb(source):raise ValueError('保存済みの世界が見つかりません。再生成はせず停止しました。')
    destination=Path(directory)/'restarts'/(datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_'+uuid.uuid4().hex[:8])
    world=destination/'world';world.mkdir(parents=True)
    shutil.copy2(source,world/'street_textured.glb')
    if not valid_glb(world/'street_textured.glb'):raise ValueError('生成済み世界のコピーを保存できませんでした。')
    for name in ('street_textured.view.json','capture_frames.json','roofs_cameras.json','world.json'):
        if (source.parent/name).is_file():shutil.copy2(source.parent/name,world/name)
    for name in ('location.json','date_selection.json','time_selection.json','weather.json','atmosphere.json',
                 'world_prompt.txt','extraction.json','backend.json','conversation.json'):
        if (previous/name).is_file():shutil.copy2(previous/name,destination/name)
    config={**job['config'],'world_dir':str(world.resolve()),'existing_world_only':True,
            'fresh_preparation':True}
    save(destination/'build.json',{'schema':'streetlab/world-build/v1','status':'created','config':config})
    save(destination/'restart.json',{'source_build':str(previous),'source_world':str(source),
        'world_generation_requested':False,'prior_results_preserved':True})
    return destination


def retime_build(destination, previous, clock):
    """Start a new lighting result from the same saved world and reference date."""
    from streetlab.build_world import resolve_scene_time

    clock = clock.strip() if isinstance(clock, str) else ''
    if re.fullmatch(r'(?:[01][0-9]|2[0-3]):[0-5][0-9]', clock) is None:
        raise ValueError('現地時刻を 12:00 のように入力してください。')
    previous = Path(previous).resolve()
    config = read(previous / 'build.json')['config'].copy()
    source = Path(config['world_dir']).resolve() / 'street_textured.glb'
    if not valid_glb(source):
        raise ValueError('保存済みの世界が見つかりません。')
    location_file = previous / 'location.json'
    prompt_file = previous / 'world_prompt.txt'
    if not location_file.is_file() or not prompt_file.is_file():
        raise ValueError('元の世界の地点またはプロンプトの記録が見つかりません。')
    location = read(location_file)['location']
    saved_time = previous / 'time_selection.json'
    if saved_time.is_file():
        config['date'] = datetime.fromisoformat(read(saved_time)['local_datetime']).date().isoformat()
    config.update(world_dir=str(source.parent), existing_world_only=True, datetime_override=True,
                  time=clock, fold=None)

    # Resolve the date and solar time locally. Weather and atmosphere are obtained
    # for the new time by the normal build, so no old measurements are copied.
    resolve_scene_time(config, location, destination)
    shutil.copy2(location_file, destination / location_file.name)
    shutil.copy2(prompt_file, destination / prompt_file.name)
    time_record = read(destination / 'time_selection.json')
    save(destination / 'build.json', {'schema': 'streetlab/world-build/v1', 'status': 'created', 'config': config})
    save(destination / 'relight.json', {'source_build': str(previous), 'local_datetime': time_record['local_datetime']})
    return time_record


def run(directory,session,progress):
    from streetlab import production_studio as backend
    mode=progress.value['recovery_mode']
    if mode not in {'resume','restart'}:raise ValueError('再開方法が不正です。')
    build=Path(progress.value['recovery_build_dir'])
    requested = progress.value.get('lighting_resume_run')
    if mode=='restart':
        build=restart_build(directory,build)
        progress.note('保存済みの世界をコピーし、準備と照明ループを最初から実行します。前の結果は残しています。')
    elif requested or not (build / 'preparation' / 'skip_requested.json').is_file():
        model = session['settings']['lighting_model']
        timing = progress.value.get('resume_timing') or {}
        if requested:
            from streetlab.lighting_status import owned_runs

            target = Path(requested).resolve()
            more_advanced = next((candidate for candidate in lighting_builds(build, directory)
                                  if any(folder == target for folder, _, _ in owned_runs(candidate))), None)
            if more_advanced is None:
                raise ValueError('選んだ照明ループは、この世界の保存履歴にありません。')
        else:
            more_advanced, target = furthest_lighting_run(build, directory, model, timing)
        if target is not None:
            from streetlab.lighting_status import resume_source

            resume_source(more_advanced, model, placement='off', timing=timing, requested=target)
        if more_advanced != build.resolve():
            build = more_advanced
            progress.note('やり直し前の照明ループから、撮影画像・判定・実行時間を引き継ぎます。')
        if target is not None:
            progress.update(lighting_resume_run=str(target))
    job=read(build/'build.json')
    if mode == 'resume':
        if job['status'] == 'created' and (build / 'relight.json').is_file():
            when = read(build / 'relight.json')['local_datetime']
            progress.note(f'生成済みの世界を使い、現地時刻 {when[11:16]} の光と空を準備します。')
        else:
            progress.note('完了済みの準備と、保存済みの照明ループから続きを実行します。')
    if not valid_glb(Path(job['config']['world_dir'])/'street_textured.glb'):
        raise ValueError('保存済みの世界を確認できません。世界の再生成は行いません。')
    job['config']['existing_world_only']=True
    save(build/'build.json',job)
    # Publish the new build before long-running work, so errors resume this branch.
    progress.update(build_dir=str(build),recovery_build_dir=str(build),recovery_mode='resume')
    progress.phase('lighting_check')
    backend.check_lighting_model(session['settings']['lighting_model'])
    return backend.run_studio_build(build,session,progress)
