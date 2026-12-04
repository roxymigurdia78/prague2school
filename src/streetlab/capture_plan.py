"""Retain the road survey's floor anchors through camera transfer."""
import copy
import json
import math
from pathlib import Path


class CapturePlanError(ValueError):
    code='capture_plan_invalid'


def validate_views(views):
    """Validate once before opening/saving a scene; keep old unanchored plans."""
    if not isinstance(views,list) or not views:
        raise CapturePlanError('保存済みの撮影計画に視点がありません。道路の撮影計画を確認してください。')
    names=set()
    for view in views:
        if not isinstance(view,dict) or not isinstance(view.get('image'),str) or not view['image']:
            raise CapturePlanError('撮影計画の画像名が不正です。')
        name=Path(view['image']).stem
        if not name or name in names:raise CapturePlanError('撮影計画のカメラ名が重複しています。')
        names.add(name)
        matrix=view.get('matrix_world')
        if (not isinstance(matrix,list) or len(matrix)!=4 or
                any(not isinstance(row,list) or len(row)!=4 or
                    any(type(v) not in (int,float) or not math.isfinite(v) for v in row) for row in matrix)):
            raise CapturePlanError('撮影計画のカメラ位置・向きが不正です。')
        if any(abs(matrix[3][i]-v)>1e-6 for i,v in enumerate((0,0,0,1))):
            raise CapturePlanError('撮影計画の座標変換形式が不正です。')
        a,b,c=matrix[:3]
        determinant=(a[0]*(b[1]*c[2]-b[2]*c[1])-a[1]*(b[0]*c[2]-b[2]*c[0])
                     +a[2]*(b[0]*c[1]-b[1]*c[0]))
        if abs(determinant)<1e-8:raise CapturePlanError('撮影計画のカメラ姿勢を復元できません。')
        if 'floor_position' not in view:continue
        floor=view['floor_position'];position=[matrix[i][3] for i in range(3)]
        if (not isinstance(floor,list) or len(floor)!=3 or
                not all(type(v) in (int,float) and math.isfinite(v) for v in floor)):
            raise CapturePlanError('撮影計画の床位置が不正です。道路処理から再開してください。')
        height=position[2]-floor[2]
        if height<=0 or math.hypot(position[0]-floor[0],position[1]-floor[1])>max(1e-5,height*.001):
            raise CapturePlanError('撮影位置と保存済みの床位置が一致しません。道路処理から再開してください。')
        recorded=view.get('height_above_road',height)
        if (type(recorded) not in (int,float) or not math.isfinite(recorded) or
                not math.isclose(recorded,height,rel_tol=1e-4,abs_tol=1e-5)):
            raise CapturePlanError('撮影位置・床位置・保存された視点の高さが一致しません。')
    return views


def load_views(path):
    path=Path(path)
    try:plan=json.loads(path.read_text(encoding='utf-8-sig'));views=copy.deepcopy(plan['views'])
    except (OSError,ValueError,KeyError,TypeError) as exc:
        raise CapturePlanError('保存済みの撮影計画を読み込めません。道路処理の保存結果を確認してください。') from exc
    validate_views(views)
    # Compatibility for plans saved before floors were included in each view.
    if any('floor_position' not in v for v in views):
        map_path=path.parent.parent/'world_map.json'
        if map_path.is_file():
            try:
                road=json.loads(map_path.read_text(encoding='utf-8-sig'))
                cells={(i,j):z for i,j,z in road['cells']};step=road['step']
                if type(step) not in (int,float) or not math.isfinite(step) or step<=0:raise ValueError()
                stations={s['name']:s for s in plan.get('stations',[])}
            except (OSError,ValueError,KeyError,TypeError) as exc:
                raise CapturePlanError('撮影計画に対応する道路マップを読み込めません。') from exc
            for view in views:
                station=stations.get(Path(view['image']).stem)
                if 'floor_position' not in view and station:
                    cell=station.get('cell')
                    if not isinstance(cell,list) or len(cell)!=2 or any(type(v) is not int for v in cell):
                        raise CapturePlanError('撮影地点の道路マップ座標が不正です。')
                    i,j=cell
                    if (i,j) in cells:
                        view['floor_position']=[i*step,j*step,cells[i,j]]
                        if 'eye' in road:view['height_above_road']=road['eye']
                    else:raise CapturePlanError('撮影する地点が保存済みの道路マップにありません。')
    validate_views(views)
    for view in views:
        if 'floor_position' not in view:continue
        view['height_above_road']=view['matrix_world'][2][3]-view['floor_position'][2]
    return views
