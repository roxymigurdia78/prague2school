"""Oblique upper views in the source coordinate system; unseen roofs are inferred."""
import copy
import math
from pathlib import Path
import numpy as np

from streetlab.atlas_cameras import rotate
from streetlab.atlas_walk import pose,select_context
from streetlab.atlas_client import failure,read,save,Client,world_lock


def verify_source_access(world,client):
    """Check this key can read this world's source before billable submission."""
    from urllib.parse import quote
    from streetlab.pipeline_errors import PipelineError
    first=read(Path(world)/'pose_operation.json')['response']['frames'][0]['imageAsset']
    if not first.get('assetId'):return
    try:asset=client.api('assets/'+quote(first['assetId'],safe=''))
    except PipelineError as exc:
        if exc.code=='atlas_permission':
            raise failure('source_permission','この世界の素材を読み取れません。生成時と同じAtlasプロジェクトのAPIキーと assets.read 権限を確認してください。') from None
        raise
    if asset.get('state')!='READY':
        raise failure('source_unavailable','元の画像素材がAtlas側で利用できません。保存した世界と画像は残しています。')


def look_at(position,target):
    forward=np.asarray(target,dtype=float)-position
    forward/=np.linalg.norm(forward)
    right=np.cross(forward,[0,1,0]);right/=np.linalg.norm(right)
    up=np.cross(right,forward)
    # Convert the camera-to-world RUB rotation matrix to a quaternion.
    from scipy.spatial.transform import Rotation
    return Rotation.from_matrix(np.column_stack((right,up,-forward))).as_quat().tolist()


def route_anchor(frames,source):
    origin,q=pose(source)
    forward=np.asarray(rotate(q,[0,0,-1]));forward[1]=0
    length=np.linalg.norm(forward)
    if length<.5:raise failure('camera','屋根を確認する街路の前方を判定できません。')
    forward/=length
    # Earlier captures drifted slightly in height with camera pitch. Allow that
    # drift while excluding the distinct, elevated roof rig in newer captures.
    heights=[abs(pose(f)[0][1]-origin[1]) for f in frames]
    tolerance=max(1e-4,float(np.median(heights))*3) if heights else 1e-4
    candidates=[f for f in frames if abs(pose(f)[0][1]-origin[1])<=tolerance]
    return max(candidates or [source],key=lambda f:float(np.dot(np.asarray(pose(f)[0])-origin,forward)))


def roof_context(frames,source,*,along_route=False):
    anchor=route_anchor(frames,source) if along_route else source
    return select_context(frames,anchor,maximum=11,preserve_anchor=along_route)


def plan_roofs(source,grid,count=4,*,frames=None):
    if count not in (4,8):raise failure('roof_count','上空の確認視点は4枚または8枚にしてください。')
    position,q=pose(source);intr=source['camera']['intrinsics']
    if (grid.get('width'),grid.get('height'))!=(intr['width'],intr['height']):
        raise failure('depth_grid','屋根用の深度とカメラのサイズが一致しません。')
    visible=[];distances=[]
    for u,v,depth in grid.get('samples',[]):
        if not all(math.isfinite(x) for x in (u,v,depth)) or depth<=0:continue
        if v>intr['height']*.48:continue
        local=[(u-intr['cx'])*depth/intr['fx'],-(v-intr['cy'])*depth/intr['fy'],-depth]
        offset=rotate(q,local)
        visible.append(position[1]+offset[1]);distances.append(depth)
    if len(visible)<20:raise failure('roof_depth','屋根の高さを推定する有効な上部深度が不足しています。')
    scale=float(np.quantile(distances,.25))
    if not math.isfinite(scale) or scale<=0:raise failure('roof_depth','屋根の深度が不正です。')
    estimated=float(np.quantile(visible,.85))
    # Bound a noisy sky-depth estimate; this is an inferred vantage, not a
    # measured collision-free drone position or an accurate roof survey.
    estimated=min(max(estimated,position[1]+scale*.15),position[1]+scale*.8)
    forward=np.asarray(rotate(q,[0,0,-1]));forward[1]=0
    length=np.linalg.norm(forward)
    if length<.5:raise failure('camera','屋根を撮影する水平方向を確認できません。')
    forward/=length;right=np.cross(forward,[0,1,0]);origin=np.asarray(position,dtype=float)
    far_advance=.20
    if frames:
        far_point=np.asarray(pose(route_anchor(frames,source))[0])
        far_advance=max(far_advance,float(np.dot(far_point-origin,forward))/scale)
    targets=[]
    positions=((.03,-.10),(.03,.10),(far_advance,-.10),(far_advance,.10))
    heights=(.64,1.) if count==8 else (1.,)
    for height,advance,side in ((h,a,s) for h in heights for a,s in positions):
        center=origin+forward*scale*advance+right*scale*side
        center[1]=position[1]+height*(estimated+scale*.16-position[1])
        focus=origin+forward*scale*(advance+.28)+right*scale*(side*2)
        focus[1]=min(estimated-scale*.07,center[1]-scale*.18)
        camera=copy.deepcopy(source['camera'])
        camera['intrinsics'].update(fx=intr['width']/(2*math.tan(math.radians(40))),
            fy=intr['width']/(2*math.tan(math.radians(40))),cx=intr['width']/2,cy=intr['height']/2)
        camera['extrinsics']={'position':center.tolist(),'quaternion':look_at(center,focus),'coordinateSystem':'rub'}
        targets.append(camera)
    return targets,{'estimated_roof_height':estimated,'depth_scale':scale,
        'camera_height':estimated+scale*.16,'roof_geometry_verified':False,
        'outside_observed_volume':True,'method':'captured-route-oblique-roof-v2' if frames else 'source-depth-oblique-roof-v1',
        'forward_span':float((far_advance-.03)*scale)}


def preview(world,client,*,read_depth=None):
    from streetlab.atlas_world import depth_grid,frame_ref,archive_assets
    from streetlab.atlas_inputs import write_preview
    world=Path(world);destination=world/'roof_preview_v1';destination.mkdir(exist_ok=True)
    if not (destination/'roofs_operation.json').exists():verify_source_access(world,client)
    posed=read(world/'pose_operation.json')['response']
    source=frame_ref(posed['frames'][0])
    frames=read(world/'capture_frames.json')['frames']
    generation=read(world/'generate_request.json')
    prompt=generation.get('capture_prompt',generation['world_prompt']['text_prompt'])
    request_file=destination/'roofs_request.json'
    if request_file.exists():
        # Retain the exact paid/uncertain request across planner upgrades.
        body=read(request_file)['payload']
        camera_file=destination/'roof_cameras.json'
        details=read(camera_file) if camera_file.exists() else {'method':'saved-request'}
        save(camera_file,{**details,'cameras':body['targetCameras']})
    else:
        grid=(read_depth or depth_grid)(world,posed)
        cameras,details=plan_roofs(source,grid,frames=frames)
        save(destination/'roof_cameras.json',{'cameras':cameras,**details})
        body={'contextFrames':roof_context(frames,source,along_route=True),'targetCameras':cameras,
              'prompt':prompt,'enhancePrompt':False,'returnDepth':True}
    response=client.operation(destination,'roofs','atlasGenerate',body)
    if len(response.get('frames',[]))!=4:raise failure('roof_count','屋根用の4視点が揃いません。')
    archive_assets(client,response,destination/'roofs_assets')
    validated=[frame_ref(f) for f in response['frames']]
    save(destination/'roof_frames.json',{'frames':validated,'review_required':True})
    write_preview(destination,prompt,['roofs'],4)
    print('屋根の4視点を保存しました：'+str(destination/'views_preview.html'),flush=True)
    return destination


def rebuild(world,preview_directory,client):
    """A separate reconstruction from the retained capture plus reviewed roof views."""
    from streetlab.atlas_world import frame_ref,asset_ref,archive_assets,settings,mesh
    world=Path(world);preview_directory=Path(preview_directory)
    destination=world/'roof_rebuild_v1';destination.mkdir(exist_ok=True)
    from streetlab.atlas_budget import prepare_roof_rebuild
    prepare_roof_rebuild(destination)
    if not (destination/'splats_operation.json').exists():verify_source_access(world,client)
    original=read(world/'world.json')
    frames=[frame_ref(f) for f in read(world/'capture_frames.json')['frames']]
    frames.extend(frame_ref(f) for f in read(preview_directory/'roof_frames.json')['frames'])
    if not 2<=len(frames)<=512:raise failure('roof_count','再構成する視点は2〜512枚にしてください。')
    generation=read(world/'generate_request.json')
    prompt=generation.get('capture_prompt',generation['world_prompt']['text_prompt'])
    response=client.operation(destination,'splats','posedImages2Splats',
        {'posedFrames':frames,'prompt':prompt,'enhancePrompt':False,'refine':True})
    archive_assets(client,response,destination/'splats_assets')
    candidates=response.get('refinedSplats') or {}
    if not candidates:raise failure('refined_missing','屋根補完後のRefined結果がありません。')
    best=max(candidates,key=lambda k:int(k) if str(k).isdigit() else -1)
    cfg={**original['config']}
    current=settings()
    for key in ('texture_size','target_faces','mesh_resolution','mesh_depth_source','mesh_secondary_size',
                'mesh_anchor_strategy','mesh_source_detail_views','mesh_trim_quantile'):
        if key in current:cfg[key]=current[key]
    save(destination/'capture_frames.json',{'frames':frames,'prompt_unchanged':True})
    save(destination/'roofs_cameras.json',read(preview_directory/'roof_cameras.json'))
    save(destination/'world.json',{**original,'splat':asset_ref(candidates[best]),'config':cfg,
         'view_count':len(frames),'source_world':str(world.resolve()),'roof_reconstruction':True,
         'source_camera':frames[0]['camera'],'operation_ids':{'splats':read(destination/'splats_operation.json')['id']}})
    target=mesh(destination,client)
    print('屋根補完版GLB：'+str(target),flush=True)
    return target


def main(argv=None):
    import argparse
    from streetlab.paths import ROOT
    from streetlab.world_api import load_api_key
    parser=argparse.ArgumentParser(description='保存済み世界から上空4視点を生成し、3D再構成前で止める')
    parser.add_argument('--world-dir',type=Path)
    parser.add_argument('--rebuild',action='store_true',help='上空画像を確認後、別のSPZ・GLBへ再構成する（追加課金）')
    parser.add_argument('--session-dir',type=Path,help=argparse.SUPPRESS)
    parser.add_argument('--action',choices=['preview','rebuild'],default='preview',help=argparse.SUPPRESS)
    args=parser.parse_args(argv)
    if args.session_dir:return session_worker(args.session_dir,args.action)
    if args.world_dir:world=args.world_dir.resolve()
    else:
        files=[*ROOT.glob('outputs/conversations/*/world/world.json'),*ROOT.glob('outputs/worlds/*/world.json')]
        if not files:raise failure('directory','完成済みのAtlas世界がありません。')
        world=max(files,key=lambda p:p.stat().st_mtime).parent
    with world_lock(world):
        client=Client(load_api_key());result=preview(world,client)
        if args.rebuild:rebuild(world,result,client)


def session_world(directory):
    """Resolve the selected session, never a different 'latest' world."""
    directory=Path(directory);state=read(directory/'worker.json')
    if state.get('build_dir'):
        job=Path(state['build_dir'])/'build.json'
        if job.exists():return Path(read(job)['config']['world_dir']).resolve()
    if state.get('conversation_dir'):return (Path(state['conversation_dir'])/'world').resolve()
    raise failure('directory','選んだ世界のAtlas生成記録がありません。')


def session_worker(directory,action):
    import time
    from streetlab.world_api import load_api_key
    from streetlab.pipeline_errors import error_details
    directory=Path(directory);status=directory/'roof_worker.json'
    previous=read(status) if status.exists() else {}
    value={k:previous[k] for k in ('preview','glb','world_dir') if k in previous}
    value.update(status='running',action=action,phase='connection',started_at=time.time())
    save(status,value)
    try:
        world=session_world(directory)
        with world_lock(world):
            client=Client(load_api_key())
            value.update(phase='upper_views',world_dir=str(world));save(status,value)
            output=preview(world,client)
            value['preview']=str(output/'views_preview.html')
            if action=='rebuild':
                value.update(phase='reconstruction');save(status,value)
                value['glb']=str(rebuild(world,output,client))
        value.update(status='ready',phase='complete',completed_at=time.time())
        save(status,value);return 0
    except Exception as exc:
        value.update(status='error',completed_at=time.time(),**error_details(exc,'world'))
        save(status,value)
        print(value['error'],flush=True)
        return 1


if __name__=='__main__':
    from streetlab.pipeline_errors import PipelineError
    try:raise SystemExit(main() or 0)
    except PipelineError as exc:
        print(str(exc),flush=True)
        print('処理記録を残しています。同じコマンドで再開できます。',flush=True)
        raise SystemExit(2)
