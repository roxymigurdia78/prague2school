"""Explicit recovery of saved worlds, without entering world generation."""
import json
from pathlib import Path
import shutil
import uuid
from datetime import datetime

from streetlab.atlas_client import read,save,valid_glb


def build_directory(directory,state):
    candidates=[]
    if state.get('build_dir'):candidates.append(Path(state['build_dir']))
    if state.get('conversation_dir'):
        handoff=Path(state['conversation_dir'])/'build_handoff.json'
        if handoff.is_file():candidates.append(Path(read(handoff)['build_dir']))
    candidates.append(Path(directory)/'build')
    return next((p.resolve() for p in candidates if (p/'build.json').is_file()),None)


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
            stage='道の準備';reuse='清掃済みの形状と、保存済みの窓・街灯の配置情報'
        elif phase in {'initializing','initializing_and_rendering','initialization'}:
            stage='光と空の初期設定';reuse='清掃・窓や街灯の検出・道路の準備結果'
        elif phase in {'lighting','lighting_prepare','finalizing','evaluation_export','complete'}:
            stage='照明ループ・結果の保存';reuse='準備済みの世界と、同じ条件で保存された照明ループの記録'
        else:
            stage='保存済みの工程';reuse='完了している処理と画像'
        return {'build_dir':str(build),'source':str(source.resolve()),'resume_stage':stage,
                'resume_text':stage+'から再開します。'+reuse+'のうち、有効な保存結果を再利用します。',
                'restart_text':'生成済みの世界から、空の処理・窓や道の検出・照明ループを最初から実行します。前の結果も残します。',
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


def run(directory,session,progress):
    from streetlab import production_studio as backend
    mode=progress.value['recovery_mode']
    if mode not in {'resume','restart'}:raise ValueError('再開方法が不正です。')
    build=Path(progress.value['recovery_build_dir'])
    if mode=='restart':
        build=restart_build(directory,build)
        progress.note('保存済みの世界をコピーし、準備と照明ループを最初から実行します。前の結果は残しています。')
    else:progress.note('完了済みの準備と、保存済みの照明ループから続きを実行します。')
    job=read(build/'build.json')
    if not valid_glb(Path(job['config']['world_dir'])/'street_textured.glb'):
        raise ValueError('保存済みの世界を確認できません。世界の再生成は行いません。')
    job['config']['existing_world_only']=True
    save(build/'build.json',job)
    # Publish the new build before long-running work, so errors resume this branch.
    progress.update(build_dir=str(build),recovery_build_dir=str(build),recovery_mode='resume')
    progress.phase('lighting_check')
    backend.check_lighting_model(session['settings']['lighting_model'])
    return backend.run_studio_build(build,session,progress)
