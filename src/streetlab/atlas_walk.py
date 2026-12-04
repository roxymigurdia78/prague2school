"""Depth-bounded translated views, with explicit coverage and no invented metric scale."""
import copy
import math

from streetlab.atlas_cameras import normalize, multiply, rotate
from streetlab.atlas_client import failure


def pose(frame):
    camera=frame['camera'];ext=camera['extrinsics']
    q=normalize(ext['quaternion'])
    if ext.get('coordinateSystem','rub')=='rdf':q=normalize(multiply(q,[1,0,0,0]))
    elif ext.get('coordinateSystem','rub')!='rub':
        raise failure('camera','Atlasのカメラ座標系が不明です。')
    position=ext['position']
    if len(position)!=3 or not all(type(v) in (int,float) and math.isfinite(v) for v in position):
        raise failure('camera','Atlasのカメラ位置が不正です。')
    return position,q


def plan_step(frame,grid,*,fraction=.18,visited=(),frontier=False,compact=False,view_count=6,
              skyline_views=False):
    """Six views at three advancing positions, all inside the observed depth cone.

    Sparse depth cannot certify a walkable volume. This is a conservative
    camera-placement check, not a measured route or a promise of a through road.
    """
    camera=frame['camera'];intr=camera['intrinsics'];position,q=pose(frame)
    width,height=intr['width'],intr['height']
    if (grid.get('width'),grid.get('height'))!=(width,height):
        raise failure('depth_grid','追加視点の深度とカメラの画像サイズが一致しません。')
    if not .05<=fraction<=.22:
        raise failure('config','歩行視点の移動率は0.05〜0.22にしてください。')
    if view_count not in (6,12):
        raise failure('config','各地点で生成する画像の数が不正です。')
    samples=[s for s in grid.get('samples',[]) if len(s)==3 and
             all(type(v) in (int,float) and math.isfinite(v) for v in s) and s[2]>0]
    choices=[]
    for yaw_degrees in (0,-20,20):
        yaw=math.radians(yaw_degrees)
        local_direction=[math.sin(yaw),0,-math.cos(yaw)]
        direction=rotate(q,local_direction)
        # Atlas world is Y-up. Keep eye height while moving through a street.
        horizontal=math.hypot(direction[0],direction[2])
        if horizontal<.5:continue
        direction=[direction[0]/horizontal,0,direction[2]/horizontal]
        inverse=[-q[0],-q[1],-q[2],q[3]]
        ray=rotate(inverse,direction)
        if ray[2]>=-.1:continue
        u=intr['fx']*ray[0]/-ray[2]+intr['cx']
        v=intr['cy']-intr['fy']*ray[1]/-ray[2]
        # Require observations around the corridor, not a single far pixel.
        if not width*.1<u<width*.9 or not height*.15<v<height*.85:continue
        observed=[s[2] for s in samples if abs(s[0]-u)<width*.09 and abs(s[1]-v)<height*.10]
        if len(observed)<8:continue
        observed.sort();clearance=observed[max(0,len(observed)//10)]
        distance=fraction*clearance
        center=[position[i]+direction[i]*distance for i in range(3)]
        # Stay away from already explored camera centers, except this anchor.
        novelty=min((math.dist(center,p) for p in visited if math.dist(position,p)>clearance*.02),
                    default=distance)
        if frontier:
            far=[position[i]+direction[i]*distance*1.3 for i in range(3)]
            novelty=min((math.dist(far,p) for p in visited),default=distance*1.3)
            if novelty<clearance*.04:continue
        score=min(novelty,distance)*(.99 if yaw_degrees else 1)
        choices.append((score,clearance,distance,center,direction))
    if not choices:
        raise failure('walk_blocked','次に進む視点の空間を深度から確認できません。'
                      '確認用画像と深度を保存し、高額な3D再構成の前で停止しました。')
    _,clearance,distance,center,direction=max(choices,key=lambda row:row[0])
    heading=math.atan2(-direction[0],-direction[2])
    base_q=[0,math.sin(heading/2),0,math.cos(heading/2)]
    targets=[]
    # Strong translation plus overlapping forward/side views at each station.
    side_angle=min(18,math.degrees(math.atan(width/(2*intr['fx'])))*.55) if compact else 30
    advances=(.65,1.0,1.3) if view_count==6 else (.55,.80,1.,1.3)
    headings=((-side_angle,-8),(side_angle,-8)) if view_count==6 else (
        (-side_angle,-5),(0,-15),(side_angle,-5))
    for station,advance in enumerate(advances):
        point=[position[i]+direction[i]*distance*advance for i in range(3)]
        for angle,elevation in headings:
            if compact and skyline_views and angle == 0 and station in (0, 2):
                elevation = 17
            yaw=math.radians(angle)
            pitch=math.radians(elevation)
            view_q=normalize(multiply(base_q,multiply([0,-math.sin(yaw/2),0,math.cos(yaw/2)],
                                                     [math.sin(pitch/2),0,0,math.cos(pitch/2)])))
            targets.append({'intrinsics':copy.deepcopy(intr),'extrinsics':{
                'position':point.copy(),'quaternion':view_q,'coordinateSystem':'rub'}})
    return targets,{'clearance':clearance,'step':distance,'positions':3,
                    'safety':'sparse-depth-cone-check','metric_scale_verified':False}


def frontier_order(frames,source):
    """Prefer the farthest usable forward centre, rather than the first yaw match."""
    origin,q=pose(source)
    forward=rotate(q,[0,0,-1]);length=math.hypot(forward[0],forward[2])
    if length<.5:raise failure('camera','街の前方を確認できません。')
    forward=[forward[0]/length,0,forward[2]/length]
    def key(index):
        point,orientation=pose(frames[index]);view=rotate(orientation,[0,0,-1])
        alignment=sum(a*b for a,b in zip(view,forward))
        advance=sum((point[i]-origin[i])*forward[i] for i in range(3))
        return (alignment>.25,advance,alignment)
    return sorted(range(len(frames)),key=key,reverse=True)


def select_context(frames,anchor,maximum=16,*,preserve_anchor=False):
    """Keep the source plus nearby context; preserve returned camera/depth pairs."""
    position,_=pose(anchor)
    ordered=sorted(range(1,len(frames)),key=lambda i:(math.dist(pose(frames[i])[0],position),-i))
    required={0}
    if preserve_anchor:
        matches=[i for i,f in enumerate(frames) if f is anchor]
        if not matches:matches=[i for i,f in enumerate(frames) if f==anchor]
        if not matches:raise failure('context','追加視点の基準画像が参照画像の中にありません。')
        required.add(matches[0])
    if len(required)>maximum:raise failure('context','基準画像を保持する参照枚数が足りません。')
    indices=sorted(required|set([i for i in ordered if i not in required][:maximum-len(required)]))
    return [frames[i] for i in indices]


def coverage(frames):
    positions=[pose(frame)[0] for frame in frames]
    return {'frames':len(frames),'distinct_centers':len({tuple(round(v,7) for v in p) for p in positions}),
            'maximum_baseline':max((math.dist(a,b) for i,a in enumerate(positions) for b in positions[i+1:]),default=0),
            'horizontal_span':math.hypot(max(p[0] for p in positions)-min(p[0] for p in positions),
                                         max(p[2] for p in positions)-min(p[2] for p in positions)) if positions else 0,
            'height_span':max(p[1] for p in positions)-min(p[1] for p in positions) if positions else 0,
            'metric_scale_verified':False,'semantic_street_layout_verified':False}


def export_cameras(frames,*,source_details=False):
    """Preserve capture frusta at the mesh API's 1024-pixel limit.

    Additional overlapping source subviews increase angular sampling for the
    initial view; they render the existing splat, not new generated content.
    """
    cameras=[]
    for frame in frames:
        position,q=pose(frame);original=frame['camera']['intrinsics']
        scale=1024/max(original['width'],original['height'])
        width=round(original['width']*scale);height=round(original['height']*scale)
        intr={**original,'width':width,'height':height}
        intr.update({key:original[key]*scale for key in ('fx','fy','cx','cy')})
        cameras.append({'intrinsics':intr,'extrinsics':{'position':list(position),
                        'quaternion':q,'coordinateSystem':'rub'}})
    if source_details and cameras:
        base=cameras[0];intr=base['intrinsics'];q=base['extrinsics']['quaternion']
        yaw_offset=math.atan(intr['width']/(2*intr['fx']))/2
        pitch_offset=math.atan(intr['height']/(2*intr['fy']))/2
        for yaw in (-yaw_offset,yaw_offset):
            for pitch in (-pitch_offset,pitch_offset):
                camera=copy.deepcopy(base)
                camera['intrinsics']['fx']*=2;camera['intrinsics']['fy']*=2
                turn=[0,math.sin(yaw/2),0,math.cos(yaw/2)]
                tilt=[math.sin(pitch/2),0,0,math.cos(pitch/2)]
                camera['extrinsics']['quaternion']=normalize(multiply(q,multiply(turn,tilt)))
                cameras.append(camera)
    if not 1<=len(cameras)<=512 or len({(c['intrinsics']['width'],c['intrinsics']['height']) for c in cameras})!=1:
        raise failure('mesh_cameras','メッシュ抽出用の画像サイズ・カメラ数が不正です。')
    return cameras
