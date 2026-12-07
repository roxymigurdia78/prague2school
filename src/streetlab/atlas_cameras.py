"""Plan a small translated, overlapping capture in observed free space (Y-up)."""
import math
from streetlab.atlas_client import failure


def multiply(a, b):
    x,y,z,w = a; X,Y,Z,W = b
    return [w*X+x*W+y*Z-z*Y, w*Y-x*Z+y*W+z*X,
            w*Z+x*Y-y*X+z*W, w*W-x*X-y*Y-z*Z]


def normalize(q):
    if len(q) != 4 or not all(math.isfinite(v) for v in q):
        raise failure('camera', 'Atlasのカメラ姿勢が不正です。')
    n = math.sqrt(sum(v*v for v in q))
    if n < 1e-8:
        raise failure('camera', 'Atlasのカメラ姿勢が不正です。')
    return [v/n for v in q]


def rotate(q, vector):
    return multiply(multiply(q, [*vector, 0]), [-q[0], -q[1], -q[2], q[3]])[:3]


def depth_clearance(offset, inverse, intr, samples):
    """Return the projected forward distance and the closest nearby observed surface."""
    x,y,z=rotate(inverse,offset)
    forward=-z
    if forward<=0:
        return None
    u=intr['fx']*x/forward+intr['cx']
    v=intr['cy']-intr['fy']*y/forward
    width,height=intr['width'],intr['height']
    if not (0<=u<width and 0<=v<height):
        return None
    near=sorted(samples,key=lambda sample:(sample[0]-u)**2+(sample[1]-v)**2)[:4]
    if len(near)<4 or any(abs(px-u)>width*.10 or abs(py-v)>height*.10 for px,py,_ in near):
        return None
    return forward,min(depth for _,_,depth in near)


def adjusted_offset(local, orientation, inverse, intr, samples, distance, placed):
    """Try a shorter translation or an adjacent observed ray at the same height."""
    minimum_move=distance*.015
    separation=distance*.0001
    for angle in (0,-8,8,-16,16):
        half=math.radians(angle)/2
        direction=rotate([0,math.sin(half),0,math.cos(half)],local) if angle else local
        offset=rotate(orientation,direction)
        clearance=depth_clearance(offset,inverse,intr,samples)
        if clearance is None:
            continue
        forward,depth=clearance
        if angle==0 and forward<.25*depth and all(math.dist(offset,other)>separation for other in placed):
            return offset,False
        scale=min(1.,.24*depth/forward)
        for factor in (1.,.85,.70):
            candidate=[component*scale*factor for component in offset]
            if (forward*scale*factor>=minimum_move
                    and all(math.dist(candidate,other)>separation for other in placed)):
                return candidate,True
    return None,False


def plan(frame, depth_grid, count=8, *, distributed=False, layout='surround', level_street=False,
         corridor=False, prague_corner=False, compact=False, skyline_views=False,
         initial_span_scale=1.0):
    """All camera centers project into reliable depth and stay in front of it.

    This checks a sparse depth map, not a collision-proof navigation volume.
    Views outside the original image remain generated hypotheses.
    """
    if not 6 <= count <= 12:
        raise failure('camera_count', 'Atlasの追加視点数は6〜12に設定してください。')
    camera = frame['camera']; intr = camera['intrinsics']; ext = camera['extrinsics']
    width, height = intr['width'], intr['height']
    if (width, height) != (1280, 720) or (depth_grid['width'], depth_grid['height']) != (width, height):
        raise failure('depth_grid', 'Atlasのカメラと深度のサイズが一致しません。')
    if min(intr['fx'], intr['fy']) <= 0:
        raise failure('camera', 'Atlasのカメラ焦点距離が不正です。')
    q = normalize(ext['quaternion'])
    convention = ext.get('coordinateSystem', 'rub')
    if convention == 'rdf':
        q = normalize(multiply(q, [1, 0, 0, 0]))
    elif convention != 'rub':
        raise failure('camera', 'Atlasのカメラ座標系が不明です。')
    level_q=q
    if level_street and layout=='street':
        forward=rotate(q,[0,0,-1])
        if math.hypot(forward[0],forward[2])<.5:
            raise failure('camera','地面に沿う向きを元カメラから確認できません。')
        heading=math.atan2(-forward[0],-forward[2])
        level_q=[0,math.sin(heading/2),0,math.cos(heading/2)]
    reliable=[s for s in depth_grid['samples'] if len(s)==3 and all(math.isfinite(v) for v in s) and s[2]>0]
    samples = [s for s in reliable if abs(s[0]-intr['cx']) < width*.18 and abs(s[1]-intr['cy']) < height*.18]
    if len(samples) < 12:
        raise failure('depth_unreliable', '最初の画像の中央で信頼できる深度が不足しています。追加の世界生成を止めました。')
    # Conservative scale; never invent a metre scale from a single generated image.
    distances = sorted(s[2] for s in samples)
    distance = distances[max(0, len(distances)//10)]
    base = ext['position']
    cameras = []
    placed=[]
    adjusted=0
    orientation=level_q if level_street and layout=='street' else q
    inverse=[-q[0],-q[1],-q[2],q[3]]
    half_fov=32 if prague_corner else 40
    focal=width/(2*math.tan(math.radians(half_fov)))
    target_intrinsics = {**intr, 'fx':focal, 'fy':focal, 'cx':width/2, 'cy':height/2}
    if compact:
        target_intrinsics.update(fx=max(focal,intr['fx']),fy=max(focal,intr['fy']))
    if layout == 'street':
        schedule = [(0,.04,-8),(60,.05,-8),(120,.06,-8),(180,.07,-8),
                    (240,.08,-8),(300,.09,-8),(0,.14,-8),(55,.15,-8),
                    (-55,.16,-8),(0,.21,-8),(35,.22,22),(-35,.23,-30)]
        if corridor:
            # Overlapping directions along one corridor, rather than a 360°
            # sweep near the starting point. Roofs have their own elevated rig.
            schedule=[(0,.04,-8),(-25,.05,-8),(25,.06,-8),
                      (0,.09,-8),(-25,.10,-8),(25,.11,-8),
                      (0,.14,-8),(-25,.15,-8),(25,.16,-8),
                      (180,.19,-8),(155,.20,-8),(205,.21,-8)]
        if prague_corner:
            # Follow the main lane and look obliquely into the right opening.
            # Rear views from near the starting point have little source overlap.
            schedule=[(0,.04,-8),(-18,.05,-8),(18,.06,-8),
                      (0,.09,-8),(30,.10,-9),(-22,.11,-8),
                      (10,.14,-9),(38,.15,-10),(-22,.16,-8),
                      (50,.18,-10),(20,.19,-9),(-15,.21,-10)]
        if compact:
            # One close series, with alternating side views and no rear jump.
            # Scale the offset angles to the lens of the posed source image.
            half_angle=math.degrees(math.atan(width/(2*target_intrinsics['fx'])))
            schedule=[(angle*half_angle,advance*initial_span_scale,pitch) for angle,advance,pitch in (
                (0,.04,-5),(-.45,.06,-5),(.45,.08,-6),(0,.10,-6),
                (-.65,.11,-7),(.65,.12,-7),(0,.14,-7),(-.80,.15,-8),
                (.80,.16,-8),(0,.18,-8),(-.45,.20,-8),(.45,.22,-8))]
            if skyline_views:
                # Reuse two translated views for the roof/sky boundary while
                # keeping other views at walking height and aimed towards the ground.
                for index, pitch in ((4, 14), (8, 18)):
                    yaw, advance, _ = schedule[index]
                    schedule[index] = yaw, advance, pitch
        directions = [(math.radians(y),e,f) for y,f,e in schedule[:count]]
    elif layout != 'surround':
        raise failure('camera_layout','不明な視点配置です。')
    elif count==12:
        # Eight surrounding views plus explicit roof/sky and ground coverage.
        directions=[(2*math.pi*i/8,-6) for i in range(8)]
        directions += [(math.pi/8,30),(9*math.pi/8,30),(5*math.pi/8,-35),(13*math.pi/8,-35)]
    else:
        directions=[(2*math.pi*i/count,-6) for i in range(count)]
    for direction in directions:
        theta,elevation = direction[:2]
        # Legacy captures were almost a rotation rig. New scenes distribute the
        # centers across observed free space before exploring farther outward.
        radius,forward=(.06,.18) if distributed else (.012,.09)
        if len(direction)==3:
            radius,forward=.012,direction[2]
            local=[distance*radius*math.sin(theta),0,-distance*forward]
        else:
            local = [distance*radius*math.sin(theta), 0, -distance*(forward + radius*math.cos(theta))]
        offset,used_fallback=adjusted_offset(local,orientation,inverse,intr,reliable,distance,placed)
        if offset is None:
            raise failure('camera_occupied','追加視点を手前や左右に移しても有効な深度を確認できません。'
                          '初期画像と深度を保存し、3D再構成の前で停止しました。')
        placed.append(offset)
        adjusted+=used_fallback
        # Local yaw, with a slight downward view to cover the walkable ground.
        yaw = [0, -math.sin(theta/2), 0, math.cos(theta/2)]
        pitch = [math.sin(math.radians(elevation)/2), 0, 0, math.cos(math.radians(elevation)/2)]
        cameras.append({'intrinsics': dict(target_intrinsics), 'extrinsics': {
            'position': [base[j]+offset[j] for j in range(3)],
            'quaternion': normalize(multiply(orientation,multiply(yaw,pitch))), 'coordinateSystem': 'rub'}})
    if adjusted:
        print(f'Atlas：深度に合わせて追加視点の移動先を {adjusted}/{count} 台調整しました。',flush=True)
    return cameras
