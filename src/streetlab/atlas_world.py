"""Text -> RGBD -> translated views -> SPZ -> textured GLB for Prague research."""
import copy
import hashlib
import json
import math
from pathlib import Path
import os
import subprocess
import time

from streetlab.atlas_client import Client, failure, read, save, valid_glb
from streetlab.atlas_cameras import plan
from streetlab.atlas_inputs import (scene_prompt, image_sources, upload_images, write_preview, remove_layout,
                                   shared_scene_prompt, is_prague_street, is_canal_walk,
                                   BRIDGE_CAPTURE_GUIDANCE, STREET_CAPTURE_GUIDANCE, SUPPLEMENTARY_DETAIL_PREFIX)
from streetlab.paths import ROOT, CODE_DIR
from streetlab.pipeline_errors import PipelineError
from streetlab.world_reference import scene_environment

PROFILES = ('atlas-refined', 'atlas-draft')
LABELS = {'text': '世界の基準画像を生成', 'pose': 'カメラと深度を推定',
          'views': '周囲の視点を生成', 'roofs':'屋根を斜め上から確認する視点を生成',
          'splats': '世界を3Dに再構成', 'mesh': 'テクスチャ付きGLBへ変換'}


def settings():
    value = read(ROOT / 'config/atlas.json')
    if value.get('capture_layout','surround') not in {'auto','street','surround'}:
        raise failure('config','capture_layout は auto / street / surround にしてください。')
    if value.get('prompt_structure','verbatim') not in {'verbatim','town-block'}:
        raise failure('config','prompt_structure は verbatim / town-block にしてください。')
    if value.get('walk_strategy','legacy') not in {'legacy','frontier-v2'}:
        raise failure('config','walk_strategy は legacy / frontier-v2 にしてください。')
    if value.get('context_strategy','legacy') not in {'legacy','depth-overlap-v1'}:
        raise failure('config','参照画像の選び方が不正です。')
    if value.get('roof_strategy','source-depth-v1') not in {'source-depth-v1','captured-route-v2'}:
        raise failure('config','上空視点の配置方式が不正です。')
    if type(value.get('roof_view_count',0)) is not int or value.get('roof_view_count',0) not in (0,4):
        raise failure('config','roof_view_count は0または4にしてください。')
    if value.get('view_count') not in range(6, 13):
        raise failure('config', 'config/atlas.json の view_count は6〜12にしてください。')
    if type(value.get('texture_size')) is not int or not 1024 <= value['texture_size'] <= 8192:
        raise failure('config', 'config/atlas.json の texture_size は1024〜8192にしてください。')
    if type(value.get('seed')) is not int or not 0 <= value['seed'] <= 2147483647:
        raise failure('config', 'config/atlas.json の seed は0〜2147483647の整数にしてください。')
    if value.get('target_faces') is not None and (type(value['target_faces']) is not int or value['target_faces'] < 1):
        raise failure('config', 'target_faces は正の整数、または null にしてください。')
    if value.get('scene_strategy','legacy') not in ('legacy','translated-walk-v1'):
        raise failure('config','Atlasの視点生成方式が不正です。')
    if value.get('scene_strategy')=='translated-walk-v1':
        if type(value.get('walk_rounds')) is not int or not 1<=value['walk_rounds']<=3:
            raise failure('config','歩行視点の追加は1〜3回にしてください。')
        fraction=value.get('walk_step_fraction')
        if type(fraction) not in (int,float) or not math.isfinite(fraction) or not .05<=fraction<=.22:
            raise failure('config','歩行視点の移動率は0.05〜0.22にしてください。')
    compact=value.get('compact_street',{})
    compact_counts={'walk_rounds':(1,2,3),'views_per_walk':(6,12),'roof_views':(4,8)}
    if (not isinstance(compact,dict) or any(
            type(compact.get(key,choices[0])) is not int or compact.get(key,choices[0]) not in choices
            for key,choices in compact_counts.items())
            or any(type(compact.get(key,False)) is not bool
                   for key in ('mask_sky_depth','skyline_views','prevent_sky_geometry'))):
        raise failure('config','狭い街路の追加視点設定が不正です。')
    if 'mesh_resolution' in value:
        resolution=value['mesh_resolution']
        if type(resolution) is not int or not 64<=resolution<=8192 or resolution&(resolution-1):
            raise failure('config','メッシュの格子解像度は64〜8192の2の累乗にしてください。')
        if value.get('mesh_depth_source') not in ('render','stereo'):
            raise failure('config','メッシュの深度推定方式が不正です。')
        if type(value.get('mesh_secondary_size')) is not int or not 64<=value['mesh_secondary_size']<=1024:
            raise failure('config','補助画像の解像度は64〜1024にしてください。')
        if value.get('mesh_anchor_strategy') not in ('auto_anchors','capture_positions','capture_cameras'):
            raise failure('config','メッシュ抽出の視点指定が不正です。')
        if type(value.get('mesh_source_detail_views',False)) is not bool:
            raise failure('config','初期位置の細部撮影の設定が不正です。')
        trim=value.get('mesh_trim_quantile',0)
        if type(trim) not in (int,float) or not math.isfinite(trim) or not 0<=trim<1:
            raise failure('config','メッシュの低密度領域の除去率は0以上1未満にしてください。')
    return value


def request(prompt, profile='atlas-refined', *, images=None):
    if not isinstance(prompt, str) or not prompt.strip():
        raise failure('prompt', '作りたい世界の説明を入力してください。')
    if profile not in PROFILES:
        raise failure('profile', 'Atlasの生成設定が不正です。atlas-refined または atlas-draft を選んでください。')
    cfg = settings()
    # The reviewed Mac prompt remains byte-identical in the manual-input flow.
    _,cfg['capture_layout'] = scene_prompt(prompt.strip(),cfg.get('capture_layout','surround'))
    scene=prompt.split('Photorealistic eye-level view, immersive, as if standing in the street.')[0]
    environment=scene_environment(remove_layout(scene))
    canal_walk = is_canal_walk(scene.partition(SUPPLEMENTARY_DETAIL_PREFIX)[0])
    bridge_walk = BRIDGE_CAPTURE_GUIDANCE in scene
    if (cfg.get('prompt_layout_revision')=='prague-passage-v5' and cfg['capture_layout']=='street'
            and is_prague_street(scene) and not images):
        cfg['capture_revision']='prague-corner-v4'
    compact_options=cfg.pop('compact_street',{})
    if (cfg.get('prompt_layout_revision')=='street-capture-v6' and cfg['capture_layout']=='street'
            and cfg.get('scene_strategy')=='translated-walk-v1'
             and (canal_walk or bridge_walk or STREET_CAPTURE_GUIDANCE in prompt) and not images):
        cfg.update(capture_revision='compact-rgbd-v1',walk_rounds=1,
                   walk_step_fraction=min(cfg.get('walk_step_fraction',.12),.12))
        if profile=='atlas-refined' and compact_options:
            cfg.update(walk_rounds=compact_options.get('walk_rounds',1),views_per_walk=compact_options.get('views_per_walk',6),
                       roof_view_count=compact_options.get('roof_views',4),mask_sky_depth=compact_options.get('mask_sky_depth',False),
                       skyline_views=compact_options.get('skyline_views',False))
        if compact_options.get('prevent_sky_geometry'):
            cfg.update(prevent_sky_geometry=True, mask_sky_depth=True)
        if canal_walk or bridge_walk:
            cfg.update(walk_rounds=1, views_per_walk=6,
                       walk_step_fraction=min(cfg['walk_step_fraction'], .08),
                       roof_view_count=min(cfg.get('roof_view_count', 0), 4), initial_span_scale=.65)
    if environment in {'indoor','underwater','mixed'}:
        # These views can contain a real surface overhead. Defer ambiguous
        # positives to the multi-view review of the complete geometry.
        cfg.update(prevent_sky_geometry=False, mask_sky_depth=False, skyline_views=False)
    if cfg['capture_layout']!='street':
        cfg['roof_view_count']=0
        if cfg.get('walk_strategy')=='frontier-v2' and cfg.get('walk_rounds',0)>1:
            cfg['requested_walk_rounds']=cfg['walk_rounds'];cfg['walk_rounds']=1
    result = {'provider': 'atlas', 'model': profile, 'seed': cfg['seed'],
            'world_prompt': {'type': 'text', 'text_prompt': prompt.strip()},
             'atlas': cfg, 'enhancePrompt': False}
    if cfg.get('prompt_layout_revision') in ('lane-v4-narrow','prague-passage-v5','street-capture-v6'):
        result['capture_prompt']=shared_scene_prompt(prompt.strip())
    if images:
        result['source_images']=image_sources(images)
    if profile=='atlas-draft' and cfg.get('scene_strategy')=='translated-walk-v1':
        maximum=(32-len(result.get('source_images',[None]))-cfg['view_count']-cfg.get('roof_view_count',0))//cfg.get('views_per_walk',6)
        if cfg['walk_rounds']>maximum:
            cfg['requested_walk_rounds']=cfg['walk_rounds']
            cfg['walk_rounds']=maximum
    from streetlab.atlas_budget import fit
    return fit(result)


def asset_ref(asset):
    if not isinstance(asset, dict):
        raise failure('asset', 'Atlasの結果に必要な素材がありません。')
    if asset.get('assetId'):
        return {'assetId': asset['assetId']}
    if asset.get('url'):
        return {'url': asset['url']}
    raise failure('asset', 'Atlasの結果に素材IDがありません。')


def frame_ref(frame):
    if not isinstance(frame, dict) or not isinstance(frame.get('camera'), dict) or not any(
            frame.get('depth', {}).get(key) for key in ('depthAsset', 'logDepthAsset')):
        raise failure('rgbd', 'Atlasからカメラ・線形深度付きの画像を取得できませんでした。')
    camera = frame['camera']
    if (camera['intrinsics']['width'], camera['intrinsics']['height']) != (1280, 720):
        raise failure('rgbd_size', 'AtlasのRGBD画像サイズが1280×720と一致しません。')
    from streetlab.atlas_walk import pose
    pose(frame)
    if any(type(camera['intrinsics'].get(k)) not in (int,float) or
           not math.isfinite(camera['intrinsics'][k]) for k in ('fx','fy','cx','cy')) or min(
               camera['intrinsics']['fx'],camera['intrinsics']['fy'])<=0:
        raise failure('camera','Atlasから返されたカメラの内部パラメーターが不正です。')
    depth = {key: asset_ref(value) for key, value in frame['depth'].items()
             if key in {'depthAsset', 'confidenceAsset', 'logDepthAsset'}}
    if 'logDepthAsset' in depth:
        limits = [frame['depth'].get(k) for k in ('zMin', 'zMax')]
        if not all(isinstance(v, (int,float)) and math.isfinite(v) for v in limits) or not 0 < limits[0] < limits[1]:
            raise failure('depth_range', 'Atlasの対数深度の範囲が不正です。')
        depth.update(zip(('zMin', 'zMax'), limits))
    return {'imageAsset': asset_ref(frame['imageAsset']), 'camera': copy.deepcopy(camera), 'depth': depth}


def archive_assets(client, response, destination):
    """Save transient outputs promptly, not just after the expensive final task."""
    def walk(value, parts):
        if isinstance(value, dict):
            if value.get('assetId') or value.get('url') and set(value) <= {'url', 'assetId'}:
                name = '_'.join(parts)
                suffix = ('.exr' if any(k in name.lower() for k in ('depthasset',)) else
                          '.spz' if any(k in name.lower() for k in ('splat',)) else
                          '.glb' if parts[-1] in ('mesh', 'colliderBoxes') else '.png')
                client.download(value, destination / (name + suffix), glb=suffix == '.glb')
            else:
                for key, item in value.items():
                    walk(item, [*parts, str(key)])
        elif isinstance(value, list):
            for index, item in enumerate(value):
                walk(item, [*parts, str(index)])
    walk(response, [])


def depth_grid(directory, response, *, stage='pose', index=0):
    from streetlab.sky_cleanup import find_blender
    from streetlab.quest_runtime import blender_environment
    cached = directory / ('depth_samples.json' if stage=='pose' and index==0 else f'{stage}_{index}_depth_samples.json')
    if cached.exists():
        return read(cached)
    assets = directory / (stage+'_assets')
    depth = assets / f'frames_{index}_depth_depthAsset.exr'
    if not depth.is_file():
        raise failure('depth_format', '視点の線形EXR深度がありません。追加生成前に停止しました。'+stage+'_operation.json を確認してください。')
    confidence = assets / f'frames_{index}_depth_confidenceAsset.png'
    args = [str(find_blender()), '--background', '--factory-startup', '--disable-autoexec',
            '--python-exit-code', '1', '--python', str(CODE_DIR / 'atlas_depth_blender.py'),
            '--', str(depth), str(cached)]
    if confidence.exists():
        args.append(str(confidence))
    with (directory / ('depth_read.log' if stage=='pose' else f'{stage}_{index}_depth_read.log')).open('w', encoding='utf-8') as log:
        result = subprocess.run(args, stdout=log, stderr=subprocess.STDOUT, timeout=120,
                                env=blender_environment(os.environ),
                                creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
    if result.returncode or not cached.exists():
        raise failure('depth_read', 'Atlasの深度をBlenderで読み取れません。生成フォルダの depth_read.log を確認してください。')
    return read(cached)


def generate(directory, payload, client, *, read_depth=depth_grid, preview_only=False):
    directory = Path(directory)
    saved = directory / 'generate_request.json'
    if saved.exists():
        previous = read(saved)
        if previous != payload:
            raise failure('request_changed', '保存済みの世界生成条件が変わりました。元の設定で再開してください。')
        payload = previous
    else:
        save(saved, payload)
    cfg, source_prompt = payload['atlas'], payload['world_prompt']['text_prompt']
    prompt=payload.get('capture_prompt',source_prompt)
    compact=cfg.get('capture_revision')=='compact-rgbd-v1'
    indoor=scene_environment(remove_layout(source_prompt))=='indoor'
    sky_guard = cfg.get('prevent_sky_geometry', False)
    if sky_guard or cfg.get('mask_sky_depth'):
        from streetlab.atlas_sky_depth import prepare as prepare_depth, gather_context_masks, without_sky_samples
    from streetlab.atlas_budget import prepare_generation
    prepare_generation(directory,payload)

    def task(stage, name, body):
        print('Atlas：' + LABELS.get(stage, '歩行する位置の視点を追加 '+stage), flush=True)
        response = client.operation(directory, stage, name, body)
        archive_assets(client, response, directory / (stage + '_assets'))
        return response

    def context_frames(response, stage):
        frames = [frame_ref(frame) for frame in response['frames']]
        if not sky_guard:
            return frames
        return prepare_depth(directory, frames, [(stage, i) for i in range(len(frames))],
                             client, context_stage=stage)

    def scene_depth(batch, stage='pose', index=0):
        observed = (read_depth(directory, batch) if stage == 'pose' and index == 0
                    else read_depth(directory, batch, stage=stage, index=index))
        return without_sky_samples(directory, observed, stage, index) if sky_guard else observed

    if payload.get('source_images'):
        inputs=upload_images(directory,payload['source_images'],client)
    else:
        text = task('text', 'atlasTextToImage', {'prompt': source_prompt, 'aspectRatio': '16:9',
                    'seed': cfg['seed'], 'numSamples': 1, 'enhancePrompt': False, 'returnDepth': False})
        if not text.get('frames'):
            raise failure('image', 'Atlasから基準画像が返りませんでした。')
        inputs=[{'imageAsset':asset_ref(text['frames'][0]['imageAsset'])}]
    pose_body={'frames':inputs,'targetResolution':[1280,720],'canonicalizeToFirstFrame':True}
    if len(inputs)>1:pose_body['refinePoses']=True
    posed=task('pose','images2PosedRGBD',pose_body)
    if not posed.get('frames'):
        raise failure('rgbd', 'Atlasから深度付き画像が返りませんでした。')
    if len(posed['frames'])!=len(inputs):
        raise failure('rgbd','入力画像とRGBDの枚数が一致しません。')
    contexts = context_frames(posed, 'pose')
    context=contexts[0]
    camera_file = directory / 'atlas_cameras.json'
    if camera_file.exists():
        cameras = read(camera_file)['cameras']
    else:
        cameras = plan(context, scene_depth(posed), cfg['view_count'],
                       distributed=cfg.get('scene_strategy')=='translated-walk-v1',
                       layout=cfg.get('capture_layout','surround'),
                       level_street=compact or cfg.get('capture_revision') in ('level-frontier-v2','corridor-overlap-v3','prague-corner-v4'),
                       corridor=cfg.get('capture_revision')=='corridor-overlap-v3',
                        prague_corner=cfg.get('capture_revision')=='prague-corner-v4',compact=compact,
                        skyline_views=cfg.get('skyline_views',False),
                        initial_span_scale=cfg.get('initial_span_scale',1.0))
        save(camera_file, {'cameras': cameras, 'method': cfg.get('scene_strategy','translated-centers-inside-observed-depth-cone'),
                           'metric_scale_verified': False, 'outside_source_view': 'generated, not observed'})
    views = task('views', 'atlasGenerate', {'contextFrames': contexts, 'targetCameras': cameras,
                 'prompt': prompt, 'enhancePrompt': False, 'returnDepth': True})
    if len(views.get('frames', [])) != len(cameras):
        raise failure('view_count', 'Atlasの追加視点数が要求と一致しません。3D再構成前に停止しました。')
    frames = [*contexts, *context_frames(views, 'views')]
    frame_sources=[('pose',i) for i in range(len(contexts))]+[('views',i) for i in range(len(cameras))]
    operation_stages=([] if payload.get('source_images') else ['text'])+['pose','views']
    accepted_indices=set(range(len(contexts)))
    if compact:
        from streetlab.atlas_view_quality import DepthView,supporting_view
        confirmed={0:DepthView(context,scene_depth(posed))}
        evidence=[]

        def check_batch(batch,stage,start):
            for offset, frame in enumerate(batch['frames']):
                index=start+offset
                depth=scene_depth(batch,stage,offset)
                candidate=DepthView(frames[index],depth)
                support=supporting_view(candidate,confirmed)
                evidence.append({'stage':stage,'index':offset,'accepted':support is not None,'support':support})
                if support is not None:
                    confirmed[index]=candidate
                    accepted_indices.add(index)
            save(directory/'rgbd_quality.json',{'method':'reprojected-depth','views':evidence})
            print(f'Atlas：奥行き照合後 {len(accepted_indices)} / {len(frames)} 視点を採用',flush=True)

        check_batch(views,'views',len(contexts))
        if len(accepted_indices)<3:
            write_preview(directory,source_prompt,operation_stages,len(accepted_indices))
            raise failure('view_overlap','奥行きが一致する視点が不足しています。views_preview.html と rgbd_quality.json を保存しました。')
    walk_limited=False
    if cfg.get('scene_strategy')=='translated-walk-v1':
        from streetlab.atlas_walk import plan_step,select_context,coverage,pose as camera_pose
        batch=views;batch_stage='views';batch_start=len(contexts)
        for round_index in range(cfg['walk_rounds']):
            stage=f'walk_{round_index+1:02d}'
            plan_file=directory/(stage+'_cameras.json')
            if plan_file.exists():
                planned=read(plan_file)
                if planned.get('input_frames')!=len(frames):
                    raise failure('request_changed','歩行視点の保存記録と元画像数が一致しません。')
            else:
                planned=None
                # Favor forward-looking frontier views over sky/floor close-ups.
                reference=rotate_forward(context)
                if cfg.get('walk_strategy')=='frontier-v2':
                    from streetlab.atlas_walk import frontier_order
                    candidates=frontier_order(batch['frames'],context)
                else:
                    candidates=sorted(range(len(batch['frames'])),key=lambda i:
                        sum(a*b for a,b in zip(rotate_forward(batch['frames'][i]),reference)),reverse=True)
                if compact:
                    candidates=[i for i in candidates if batch_start+i in accepted_indices]
                candidate_limit=12 if cfg.get('views_per_walk')==12 else (6 if cfg.get('walk_strategy')=='frontier-v2' else 3)
                for index in candidates[:candidate_limit]:
                    anchor=frames[batch_start+index]
                    observed=scene_depth(batch,batch_stage,index)
                    try:
                        options={'frontier':True} if cfg.get('walk_strategy')=='frontier-v2' else {}
                        targets,details=plan_step(anchor,observed,fraction=cfg['walk_step_fraction'],
                            visited=[camera_pose(f)[0] for f in frames],compact=compact,
                            view_count=cfg.get('views_per_walk',6),skyline_views=cfg.get('skyline_views',False),
                            **options)
                    except PipelineError as exc:
                        if exc.code!='atlas_walk_blocked':raise
                        continue
                    planned={'cameras':targets,'input_frames':len(frames),'anchor_index':batch_start+index,
                             'method':'translated-depth-bounded-stations',**details}
                    save(plan_file,planned)
                    break
                if planned is None:
                    if compact or indoor:
                        walk_limited=True
                        print('Atlas：奥行きで確認できた範囲で3D化を続けます。',flush=True)
                        break
                    save(directory/'capture_quality.json',{'status':'blocked_before_reconstruction',**coverage(frames)})
                    raise failure('walk_blocked','歩いて進む追加視点の配置を確認できません。'
                        '画像と深度を保存し、3D再構成の前で停止しました。')
            anchor=frames[planned['anchor_index']]
            context_options=({'maximum':11,'preserve_anchor':True} if cfg.get('context_strategy')=='depth-overlap-v1'
                             and cfg.get('walk_strategy')=='frontier-v2' else {})
            eligible=[f for i,f in enumerate(frames) if i in accepted_indices] if compact else frames
            generated=task(stage,'atlasGenerate',{'contextFrames':select_context(eligible,anchor,**context_options),
                'targetCameras':planned['cameras'],'prompt':prompt,'enhancePrompt':False,'returnDepth':True})
            if len(generated.get('frames',[]))!=len(planned['cameras']):
                raise failure('view_count','歩行視点の生成数が要求と一致しません。3D再構成前に停止しました。')
            start=len(frames)
            frames.extend(context_frames(generated, stage))
            frame_sources.extend((stage,i) for i in range(len(generated['frames'])))
            if compact:
                check_batch(generated,stage,start)
            if not compact or any(i>=start for i in accepted_indices):
                batch,batch_stage,batch_start=generated,stage,start
            operation_stages.append(stage)
            save(directory/'capture_quality.json',{'status':'views_prepared',**coverage(frames)})
            print(f'Atlas：歩行視点 {round_index+1}/{cfg["walk_rounds"]} 完了 / 入力画像 {len(frames)}枚',flush=True)
    if cfg.get('roof_view_count',0) and cfg.get('scene_strategy')=='translated-walk-v1':
        from streetlab.atlas_roofs import plan_roofs,roof_context
        eligible=[f for i,f in enumerate(frames) if i in accepted_indices] if compact else frames
        roof_file=directory/'roofs_cameras.json'
        if roof_file.exists():roof_plan=read(roof_file)
        else:
            targets,details=plan_roofs(context,scene_depth(posed),cfg['roof_view_count'],
                frames=eligible if cfg.get('roof_strategy')=='captured-route-v2' else None)
            roof_plan={'cameras':targets,**details};save(roof_file,roof_plan)
        roofs=task('roofs','atlasGenerate',{'contextFrames':roof_context(eligible,context,
            along_route=cfg.get('roof_strategy')=='captured-route-v2'),
            'targetCameras':roof_plan['cameras'],'prompt':prompt,'enhancePrompt':False,'returnDepth':True})
        if len(roofs.get('frames',[]))!=cfg['roof_view_count']:
            raise failure('roof_count','屋根の視点数が要求と一致しません。3D再構成前に停止しました。')
        roof_start=len(frames)
        frames.extend(context_frames(roofs, 'roofs'));operation_stages.append('roofs')
        frame_sources.extend(('roofs',i) for i in range(len(roofs['frames'])))
        if compact:check_batch(roofs,'roofs',roof_start)
    if compact:
        frames=[f for i,f in enumerate(frames) if i in accepted_indices]
        frame_sources=[f for i,f in enumerate(frame_sources) if i in accepted_indices]
    from streetlab.atlas_walk import coverage
    capture=coverage(frames)
    if walk_limited:
        capture['walk_limited_by_depth']=True
    maximum=512 if payload['model']=='atlas-refined' else 32
    if not 2<=len(frames)<=maximum or capture['distinct_centers']<2:
        raise failure('capture','再構成の入力画像数・カメラ位置が不正です。3D再構成前に停止しました。')
    capture_file=directory/'capture_frames.json'
    manifest={'frames':frames,'prompt_unchanged':prompt==source_prompt,
              'capture_prompt':prompt,'source_image_prompt':source_prompt}
    write_preview(directory,source_prompt,operation_stages,len(frames))
    if preview_only:
        if not capture_file.exists():
            save(capture_file,manifest)
        print('Atlas：視点画像を保存しました。views_preview.html を確認後、--resume で3D化を続行できます。',flush=True)
        return
    if sky_guard:
        sky_depth = gather_context_masks(directory, frames, frame_sources)
        capture['sky_depth'] = {key: sky_depth[key] for key in ('status','masked_frames','checked_frames')}
    elif cfg.get('mask_sky_depth'):
        frames=prepare_depth(directory,frames,frame_sources,client)
        sky_depth=read(directory/'sky_depth/capture.json')
        capture['sky_depth']={key:sky_depth[key] for key in ('status','masked_frames')}
    save(capture_file,{**manifest,'frames':frames})
    save(directory/'capture_quality.json',{'status':'ready_for_reconstruction',**capture,
         'scene_strategy':cfg.get('scene_strategy','legacy'),'texture_size':cfg['texture_size']})
    splats = task('splats', 'posedImages2Splats', {'posedFrames': frames, 'prompt': prompt,
                  'enhancePrompt': False, 'refine': payload['model'] == 'atlas-refined'})
    candidates = splats.get('refinedSplats') or {}
    if payload['model']=='atlas-refined' and not candidates:
        raise failure('refined_missing','Refinedの3D結果がありません。Draftへ切り替えず停止しました。splats_operation.json を確認してください。')
    if candidates:
        best = max(candidates, key=lambda k: int(k) if str(k).isdigit() else -1)
        splat = candidates[best]
    else:
        splat = splats.get('draftSplat')
    splat = asset_ref(splat)
    save(directory / 'world.json', {'provider': 'atlas', 'profile': payload['model'], 'splat': splat,
         'source_camera':context['camera'],
         'generated_at': time.time(), 'source_up': 'gltf', 'coordinates': 'Atlas Y-up; glTF importer converts to Blender Z-up',
         'metric_scale_verified': False, 'view_count': len(frames), 'config': cfg,
         'operation_ids': {s: read(directory / (s+'_operation.json'))['id'] for s in [*operation_stages,'splats']},
         'capture_quality':capture,
         'input_mode':'images' if payload.get('source_images') else 'text',
          'research_prompt': source_prompt, 'capture_prompt':prompt,'enhancePrompt': False})
    print('Atlas：3D再構成まで完了。続いてテクスチャ付きGLBを用意します。', flush=True)


def rotate_forward(frame):
    from streetlab.atlas_walk import pose
    from streetlab.atlas_cameras import rotate
    return rotate(pose(frame)[1],[0,0,-1])


def mesh_request_body(directory, source_directory, info, *, use_sky_masks):
    cfg = info['config']
    body = {'splatAsset': asset_ref(info['splat']), 'textureMode': 'image_texture', 'textureSize': cfg['texture_size']}
    if 'mesh_resolution' in cfg:
        body['advancedOptions'] = {'renderHw': 1024, 'renderHwSecondary': cfg['mesh_secondary_size'],
            'normalSource': 'depth', 'depthSource': cfg['mesh_depth_source'], 'resolution': cfg['mesh_resolution'],
            'trimQuantile': cfg.get('mesh_trim_quantile', 0)}
        if cfg.get('mesh_anchor_strategy') == 'capture_cameras':
            from streetlab.atlas_mesh_views import plan as plan_mesh_views
            captured = read(directory/'capture_frames.json')['frames']
            mesh_views = plan_mesh_views(source_directory, captured,
                source_details=cfg.get('mesh_source_detail_views', False),
                use_sky_masks=use_sky_masks, output_directory=directory)
            body['cameras'] = mesh_views['cameras']
            if mesh_views['status'] == 'foreground_frusta':
                print(f'Atlas：空を除いた {len(body["cameras"])} 視点でGLBの面を抽出します。', flush=True)
            elif mesh_views['status'] == 'partial_foreground_frusta':
                print(f'Atlas：{mesh_views["checked_frames"]}視点で空を避けてGLB化し、'
                      f'残り{mesh_views["fallback_frames"]}視点は元の画角で補います。', flush=True)
            elif mesh_views['status'] == 'insufficient_evidence':
                print('Atlas：空を除く視点の確認が不足しています。元の画角を含めてGLB化します。', flush=True)
            if mesh_views['route_detail_views']:
                print(f'Atlas：歩道の途中や奥の細部を抽出する視点を追加しました（{len(mesh_views["route_detail_views"])}地点）。', flush=True)
        elif cfg.get('mesh_anchor_strategy') == 'capture_positions':
            from streetlab.atlas_walk import pose
            captured = read(directory/'capture_frames.json')['frames']
            anchors = {}
            for frame in captured:
                point, _ = pose(frame)
                anchors.setdefault(tuple(round(v, 7) for v in point), list(point))
            if not 1 <= len(anchors) <= 64:
                raise failure('mesh_anchors','メッシュ抽出の視点は1〜64地点にしてください。')
            body['cameras'] = {'strategy': 'manual_anchors', 'anchors': list(anchors.values())}
        else:
            body['cameras'] = {'strategy': 'auto_anchors', 'oriented': False}
    if cfg.get('target_faces'):
        body['targetFaces'] = cfg['target_faces']
    return body


def mesh(directory, client, *, upgrade=False):
    directory = Path(directory)
    source_directory=directory
    if upgrade:
        info=read(directory/'world.json');current=settings()
        keys=('texture_size','target_faces','mesh_resolution','mesh_depth_source','mesh_secondary_size',
              'mesh_anchor_strategy','mesh_source_detail_views','mesh_trim_quantile')
        info['config']={**info['config'],**{k:current[k] for k in keys if k in current}}
        identity=hashlib.sha256(json.dumps(info['config'],sort_keys=True).encode()).hexdigest()[:12]
        exports = directory/'mesh_exports'
        masks_available = (info['config'].get('prevent_sky_geometry')
                           and info['config'].get('mesh_anchor_strategy') == 'capture_cameras'
                           and (directory/'sky_depth/capture.json').is_file())
        revision = 'capture-v4' if masks_available else 'capture-v1'
        current_export = exports/(revision+'-'+identity)
        if not ((current_export/'mesh_request.json').is_file()
                or valid_glb(current_export/'street_textured.glb')):
            for previous in ('capture-v3', 'capture-v2', 'capture-v1'):
                export = exports/(previous+'-'+identity)
                if (export/'mesh_request.json').is_file() and not valid_glb(export/'street_textured.glb'):
                    revision = previous
                    break
        directory=exports/(revision+'-'+identity)
        if not (directory/'world.json').exists():save(directory/'world.json',info)
        if not (directory/'capture_frames.json').exists():
            if (source_directory/'capture_frames.json').exists():
                captured=read(source_directory/'capture_frames.json')
            else:
                stages=['pose','views',*[p.stem.replace('_operation','') for p in sorted(source_directory.glob('walk_*_operation.json'))]]
                captured={'frames':[frame_ref(f) for s in stages if (source_directory/(s+'_operation.json')).exists()
                    for f in read(source_directory/(s+'_operation.json')).get('response',{}).get('frames',[])]}
            save(directory/'capture_frames.json',captured)
    target = directory / 'street_textured.glb'
    if valid_glb(target):
        from streetlab.world_reference import save_reference
        save_reference(target)
        print('保存済みAtlas GLBを再利用します。', flush=True)
        return target
    info = read(directory / 'world.json')
    request_file = directory/'mesh_request.json'
    if request_file.is_file():
        body = read(request_file)['payload']
        if body.get('splatAsset') != asset_ref(info['splat']):
            raise failure('request_changed', '保存したGLB要求と元のスプラットが一致しません。')
    else:
        use_sky_masks = bool(info['config'].get('prevent_sky_geometry')) and (not upgrade or revision == 'capture-v4')
        body = mesh_request_body(directory, source_directory, info, use_sky_masks=use_sky_masks)
    print('Atlas：' + LABELS['mesh'], flush=True)
    response = client.operation(directory, 'mesh', 'splats2Mesh', body)
    save(directory / 'mesh_export.json', response)
    client.download(asset_ref(response.get('mesh')), target, glb=True)
    from streetlab.world_reference import save_reference
    save_reference(target)
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    save(directory / 'atlas_provenance.json', {**info, 'mesh_operation_id': read(directory/'mesh_operation.json')['id'],
         'mesh_request':body,'source_world':str(source_directory.resolve()),
         'glb_sha256': digest, 'glb_original_unchanged': True,
         'lighting_note': 'Overcast prompt reduces baked lighting; it does not guarantee intrinsic albedo or remove all shadows.',
         'coordinate_note': 'No legacy Marble X flip. Native glTF Y-up is imported to Blender Z-up.'})
    print('Atlas：テクスチャ付きGLBの保存完了。既存の準備・照明ループへ進みます。', flush=True)
    return target
