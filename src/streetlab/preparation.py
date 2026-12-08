"""One shared preparation deadline, bounded children and immutable completed snapshots."""
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys
import time
import uuid

from streetlab.paths import CODE_DIR
from streetlab.cleanup_convergence import save
from streetlab.pipeline_errors import PipelineError


def read(path,default=None):
    try:return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError,ValueError):return default


REQUIRED_SKY_FILES=('street_clean.blend','street_relight.blend','street_relight.glb','relight_report.json','views.json')


def complete_sky_files(prepared):
    prepared=Path(prepared)
    return all((prepared/name).is_file() and (prepared/name).stat().st_size>0 for name in REQUIRED_SKY_FILES)


def relight_preparation(folder, source, config):
    """Reuse the geometry and cameras that were actually used for the original lighting."""
    from streetlab.capture_plan import load_views

    relight = read(folder / 'relight.json', {})
    if (not config.get('existing_world_only') or not relight.get('source_build')
            or config.get('inventory', {}).get('enabled')):
        return None
    previous = Path(relight['source_build']).resolve()
    try:
        original = read(previous / 'build.json', {})['config']
        if (Path(original['world_dir']).resolve() / source.name != source
                or original.get('sky_environment', config.get('sky_environment')) != config.get('sky_environment')):
            return None
        result = read(previous / 'result.json', {})
        previous_summary = result.get('preparation_summary') or {}
        if not result.get('initial_scene_verified_after_reload') or previous_summary.get('sky_baseline_only'):
            return None
        request = read(previous / 'initialize_request.json', {})
        prepared = Path(request['prepared_dir']).resolve()
        if (Path(request['output']).resolve() != previous or not complete_sky_files(prepared)
                or Path(result['dark_glb']).resolve() != prepared / 'street_relight.glb'):
            return None
        cleanup = read(previous / 'preparation/cleanup_response.json', {})
        expected = cleanup.get('source_sha256') or original.get('existing_source_sha256')
        if expected:
            from streetlab.sky_checkpoint import source_hash
            if source_hash(source) != expected:
                return None
        road_plan = None
        if result.get('capture_plan'):
            road_plan = Path(result['capture_plan']).resolve()
            if (road_plan != Path(request['capture_plan']).resolve()
                    or Path(request['capture_source']).resolve() != prepared / 'street_clean.blend'):
                return None
            load_views(road_plan)
        summary = dict(previous_summary,
                       reused_from_build=str(previous), fallback_capture=road_plan is None,
                       sky_geometry_checkpoint=str(prepared))
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return prepared, road_plan, summary


def snapshot(prepared,root,*,source_sha256=None,comparison_images_complete=False):
    """Atomically publish a copy so killing a later Blender cannot corrupt it."""
    prepared,root=Path(prepared),Path(root)
    if not complete_sky_files(prepared):
        raise PipelineError('sky_checkpoint_incomplete','local','清掃済みの保存ファイルが揃っていません。前の再開用保存を保持しました。')
    destination=root/('sky-'+uuid.uuid4().hex)
    destination.mkdir(parents=True)
    for name in ('street_clean.blend','street_relight.blend','street_relight.glb','relight_report.json','views.json','north.json'):
        source=prepared/name
        if source.is_file():shutil.copy2(source,destination/name)
    save(root/'cleanup_latest.json',{'prepared':str(destination),'source_sha256':source_sha256,
        'comparison_images_complete':comparison_images_complete,'semantic_review_complete':False})
    return destination


def snapshot_inventory(output,root,round_index):
    output,root=Path(output),Path(root)
    folder=root/('inventory-'+uuid.uuid4().hex);folder.mkdir(parents=True)
    inventory=read(output/'inventory.json',{})
    if inventory.get('unit') is None:
        inventory['unit']=read(output/'round_00/views.json',{}).get('unit')
    save(folder/'inventory.json',inventory)
    shutil.copy2(output/'street_mapped.blend',folder/'street_mapped.blend')
    save(root/'inventory_latest.json',{'inventory':str(folder/'inventory.json'),
        'blend':str(folder/'street_mapped.blend'),'lights_added':0,'materials_changed':False,
        'rounds_completed':round_index+1})


def calibrated_inventory(record,build):
    """Keep old snapshots usable without guessing a physical light scale."""
    path=Path(record['inventory']);data=read(path,{})
    def valid(value):
        return not isinstance(value,bool) and isinstance(value,(int,float)) and math.isfinite(value) and value>0
    if valid(data.get('unit')):return record
    units=[]
    own_scan=read(path.parent/'round_00/views.json',{})
    if valid(own_scan.get('unit')):units.append(own_scan['unit'])
    if not units and data.get('source_sha256'):
        for job_file in (Path(build)/'inventory').glob('*/job.json'):
            job=read(job_file,{})
            if job.get('sha256')!=data['source_sha256']:continue
            scan=read(job_file.parent/'round_00/views.json',{})
            if valid(scan.get('unit')):units.append(scan['unit'])
    if not units or any(abs(unit-units[0])>1e-8 for unit in units):return None
    data['unit']=units[0]
    corrected=path.with_name('inventory-scaled.json');save(corrected,data)
    return {**record,'inventory':str(corrected)}


def stop_owned(process):
    if process.poll() is not None:return
    if os.name=='nt':
        subprocess.run(['taskkill','/PID',str(process.pid),'/T','/F'],
                       stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=15,check=False)
    else:
        os.killpg(process.pid,signal.SIGTERM)
    if process.poll() is None:process.kill()
    process.wait(timeout=15)


def run_phase(root,step,seconds,**request):
    if seconds<=0:return {'status':'time_limit'}
    response=root/(step+'_response.json')
    response.unlink(missing_ok=True)
    request_file=root/(step+'_request.json')
    save(request_file,{'step':step,'seconds':seconds,'response':str(response),**request})
    options={'stdin':subprocess.DEVNULL}
    if os.name=='nt':options['creationflags']=subprocess.CREATE_NO_WINDOW
    else:options['start_new_session']=True
    process=subprocess.Popen([sys.executable,'-X','utf8',str(CODE_DIR/'preparation_worker.py'),str(request_file)],**options)
    try:
        code=process.wait(timeout=seconds)
    except subprocess.TimeoutExpired:
        stop_owned(process)
        return {'status':'time_limit'}
    except BaseException:
        stop_owned(process)
        raise
    try:
        result=json.loads(response.read_text(encoding='utf-8')) if response.is_file() else {}
        if not isinstance(result,dict):raise ValueError('Invalid child response')
    except (ValueError,OSError):
        raise PipelineError('preparation_response_invalid','local',
            '準備処理の結果ファイルを読み取れません。build/preparation内の'+step+
            '_response.jsonと処理ログを確認してください。') from None
    if code or result.get('status')!='complete':
        raise PipelineError(result.get('error_code','preparation_child_failed'),result.get('error_service','local'),
                            result.get('error','準備処理の子プロセスが停止しました。処理ログを確認してください。'),
                             result.get('error_http_status'),
                             diagnostics={'error_type':result.get('error_type'),
                                          'error_frames':result.get('error_frames',[])})
    return result


def run(folder,source,config,stage,started_at=None,prior_seconds=0,resume_from=None):
    folder,source=Path(folder).resolve(),Path(source).resolve()
    root=folder/'preparation';root.mkdir(exist_ok=True)
    minutes=float(config['preparation_minutes'])
    start=time.monotonic()-prior_seconds
    deadline=start+minutes*60
    reserve=min(180,minutes*60*.1)
    remaining=lambda:max(0,deadline-reserve-time.monotonic())
    budget={'schema':'streetlab/preparation-budget/v1','limit_minutes':minutes,
            'started_at':started_at or time.time()-prior_seconds,'deadline_at':time.time()+max(0,deadline-time.monotonic()),
            'reserved_finalize_seconds':reserve,
            'status':'active','limited_steps':[]}
    budget_file=folder/'preparation_budget.json'
    save(budget_file,budget)
    print(f'準備全体の時間上限: {minutes:g} 分',flush=True)
    saved = relight_preparation(folder, source, config)
    if saved is not None:
        prepared, road_plan, summary = saved
        print('時刻変更: 元の清掃済み形状と撮影条件を再利用します。', flush=True)
        elapsed = time.monotonic() - start
        summary.update(limit_minutes=minutes, elapsed_seconds=elapsed, bounded=True)
        save(folder / 'preparation_summary.json', summary)
        budget.update(status='complete', elapsed_seconds=elapsed)
        save(budget_file, budget)
        return None, prepared, None, road_plan, summary
    limited=budget['limited_steps']
    def limit_step(name):
        limited.append(name)
        print('準備の追加処理を省略: '+{'cleanup':'空の細部確認','inventory':'窓・街灯の追加検出','roads':'道路の追加探索'}[name],flush=True)
        budget.update(limited_steps=limited,elapsed_seconds=time.monotonic()-start)
        save(budget_file,budget)
    base=root/'base'
    preserve=config.get('preserve_interior',False)
    environment=config.get('sky_environment','indoor' if preserve else 'unspecified')
    if preserve:
        with source.open('rb') as stream:
            digest=hashlib.file_digest(stream,'sha256').hexdigest()
        base=root/(environment+'-'+digest[:16])
        message=('水中の準備: 水面と地形を保持し、形状から撮影地点を決めます。' if environment=='underwater'
                 else '屋内の準備: GLBの天井と床を保持し、形状から撮影地点を決めます。')
        print(message,flush=True)
    required=REQUIRED_SKY_FILES if preserve else ('street_clean.blend','street_relight.blend','street_relight.glb','views.json')
    if not all((base/name).is_file() for name in required):
        from streetlab.sky_cleanup import find_blender
        request=root/'base_request.json';save(request,{'source':str(source),'output':str(base)})
        print('準備: 元の形状から照明用の世界を保存',flush=True)
        with (root/'base.log').open('w',encoding='utf-8') as log:
            result=subprocess.run([str(find_blender()),'--background','--factory-startup','--disable-autoexec',
                '--python-exit-code','1','--python',str(CODE_DIR/'preparation_base_blender.py'),'--',str(request)],
                stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        if result.returncode or not all((base/name).is_file() for name in required):
            raise PipelineError('preparation_base_failed','local','再開用の世界を保存できませんでした。build/preparation/base.log を確認してください。')
    if preserve:
        summary={'limit_minutes':minutes,'elapsed_seconds':time.monotonic()-start,'limited_steps':[],
                 'bounded':True,'preserve_interior':True,'fallback_capture':True,'inventory_missing':True,
                 'sky_environment':environment,'sky_policy':'preserve',
                 'sky_geometry_checkpoint':str(base),'sky_review_incomplete':False,'sky_baseline_only':False}
        save(folder/'preparation_summary.json',summary)
        budget.update(status='complete',elapsed_seconds=summary['elapsed_seconds'])
        save(budget_file,budget)
        return None,base,None,None,summary
    cached=read(root/'cleanup_response.json',{})
    resume_roads=False
    if resume_from in {'road_recognition_and_camera_planning','initializing_and_rendering','initializing','complete'} and cached.get('status')=='complete':
        cached_prepared=Path(cached.get('prepared',''))
        with source.open('rb') as stream:source_hash=hashlib.file_digest(stream,'sha256').hexdigest()
        resume_roads=(cached.get('source_sha256')==source_hash and complete_sky_files(cached_prepared))
    stage('cleanup')
    if resume_roads:
        print('道の準備から再開: 同じ世界の清掃済み形状と配置情報を再利用します。空の未確認状態は引き継ぎます。',flush=True)
        cleaned=cached
    else:
        available=remaining()
        inventory_enabled=config.get('inventory',{}).get('enabled')
        roads_enabled=config.get('capture_enabled',True) and config.get('roads',{}).get('enabled')
        # For short runs leave the same combined 35% for both follow-up phases.
        # For long runs reserve up to ten minutes per enabled phase, not 35%.
        followup_reserve=min(600,available*.175)*(bool(inventory_enabled)+bool(roads_enabled))
        cleanup_seconds=available-followup_reserve
        budget['reserved_followup_seconds']=followup_reserve
        budget['cleanup_worker_seconds']=cleanup_seconds
        save(budget_file,budget)
        print(f'準備の時間配分: 空の処理 {cleanup_seconds/60:.1f} 分、窓・街灯と道のために確保 {followup_reserve/60:.1f} 分',flush=True)
        cleaned=run_phase(root,'cleanup',cleanup_seconds,source=str(source),snapshot_root=str(root),
                          fresh_preparation=config.get('fresh_preparation',False))
    if cleaned['status']=='time_limit' or cleaned.get('sky_review_incomplete'):limit_step('cleanup')
    latest=read(root/'cleanup_latest.json',{})
    prepared=Path(cleaned.get('prepared') or latest.get('prepared') or base)
    if prepared==base:
        budget.update(status='cleanup_incomplete',elapsed_seconds=time.monotonic()-start)
        save(budget_file,budget)
        save(folder/'preparation_summary.json',{'bounded':True,'sky_baseline_only':True,
             'sky_cleanup_incomplete':True,'limit_minutes':minutes,'limited_steps':limited})
        raise PipelineError('sky_cleanup_incomplete','local',
            '空の清掃済み形状を保存する前に準備時間の上限に達しました。蓋の残る元の形状では照明調整へ進みません。保存済み世界の清掃から再開してください。')
    if not complete_sky_files(prepared):
        raise PipelineError('sky_checkpoint_incomplete','local','空の清掃済み保存が不完全です。清掃から再開してください。')
    with source.open('rb') as stream:source_digest=hashlib.file_digest(stream,'sha256').hexdigest()
    recorded_digest=cleaned.get('source_sha256') if cleaned.get('prepared') else latest.get('source_sha256')
    if recorded_digest!=source_digest:
        raise PipelineError('sky_checkpoint_source_mismatch','local',
            '清掃の保存結果と今回の元GLBが一致しません。別の世界の保存を使わず停止しました。清掃から再開してください。')
    inventory=None
    if config.get('inventory',{}).get('enabled'):
        stage('detecting_windows_and_fixtures',prepared_dir=str(prepared))
        local_config={**config,'preparation_snapshot_root':str(root)}
        if resume_roads:
            detected={'status':'time_limit','inventory':read(root/'inventory_latest.json')}
        else:
            inventory_seconds=remaining()*(.5 if config.get('capture_enabled',True) and config.get('roads',{}).get('enabled') else 1)
            detected=run_phase(root,'inventory',inventory_seconds,build=str(folder),prepared=str(prepared),config=local_config)
        if detected['status']=='time_limit':limit_step('inventory')
        inventory=detected.get('inventory') or read(root/'inventory_latest.json')
        if inventory:
            recorded=read(inventory.get('inventory',''),{})
            with (prepared/'street_relight.blend').open('rb') as stream:
                source_hash=hashlib.file_digest(stream,'sha256').hexdigest()
            if recorded.get('source_sha256')!=source_hash or not Path(inventory.get('blend','')).is_file():
                inventory=None
            else:
                inventory=calibrated_inventory(inventory,folder)
    road_plan=None
    unverified=[]
    road_config=config.get('roads',{})
    if config.get('capture_enabled',True) and road_config.get('enabled'):
        with (prepared/'street_clean.blend').open('rb') as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
        road_folder=folder/'roads'/digest[:16];road_folder.mkdir(parents=True,exist_ok=True)
        stage('road_recognition_and_camera_planning',prepared_dir=str(prepared),road_run_dir=str(road_folder))
        candidate=road_folder/'panoramas/capture_plan.json'
        previous_plan=read(candidate,{})
        previous_map=read(road_folder/'world_map.json',{})
        reuse_roads=(resume_roads and resume_from!='road_recognition_and_camera_planning'
            and len(previous_plan.get('views',[]))>=4 and previous_map.get('source_sha256')==digest)
        if reuse_roads:
            print('道の準備: 保存済みの撮影位置を再利用し、初期設定へ進みます。',flush=True)
            mapped={'status':'complete'}
        else:
            mapped=run_phase(root,'roads',remaining(),source=str(prepared/'street_clean.blend'),output=str(road_folder),config=road_config)
        if mapped['status']=='time_limit':limit_step('roads')
        candidate=road_folder/'panoramas/capture_plan.json'
        planned=read(candidate,{})
        if len(planned.get('views',[]))>=4:road_plan=candidate
        for status_file in sorted(road_folder.glob('round_*/observation_status.json')):
            statuses=read(status_file,{}).get('views',{})
            unverified.extend(status_file.parent.name+'/'+name for name,value in statuses.items()
                              if value.get('verified') is False)
    summary={'limit_minutes':minutes,'elapsed_seconds':time.monotonic()-start,'limited_steps':limited,
             'fallback_capture':road_plan is None,'inventory_missing':inventory is None,
             'sky_baseline_only':False,'sky_geometry_checkpoint':str(prepared),
             'sky_comparison_images_complete':latest.get('comparison_images_complete',False),
             'sky_review_incomplete':'cleanup' in limited or cleaned.get('sky_review_incomplete',False),
             'sky_environment':environment,'sky_policy':'review',
             'bounded':True,'road_vlm_unverified_views':unverified,
             'resumed_at_roads':resume_roads and resume_from=='road_recognition_and_camera_planning',
             'resumed_saved_preparation':resume_roads}
    # This marker makes degraded preparation explicit; it is never a sky-clear claim.
    save(folder/'preparation_summary.json',summary)
    budget.update(status='time_limit' if limited or remaining()==0 else 'complete',
                  elapsed_seconds=summary['elapsed_seconds'],limited_steps=limited)
    save(budget_file,budget)
    if limited:print('準備上限による追加確認を終了。完了済みの結果で保存・初期撮影へ進みます。',flush=True)
    from streetlab.build_world import cleanup_state
    checkpoint,_=cleanup_state(source)
    return checkpoint,prepared,inventory,road_plan,summary
