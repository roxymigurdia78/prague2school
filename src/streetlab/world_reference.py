"""Find a saved Atlas reference camera without guessing a spawn from mesh bounds."""
import copy
import json
import math
from pathlib import Path


def canonical_pose(camera):
    """Camera-to-world RUB pose using only Blender's standard Python library."""
    ext=camera['extrinsics'];position=ext['position'];q=ext['quaternion']
    if len(position)!=3 or len(q)!=4 or any(type(v) not in (int,float) or not math.isfinite(v)
                                         for v in [*position,*q]):raise ValueError('Invalid camera pose')
    norm=math.sqrt(sum(v*v for v in q))
    if norm<1e-8:raise ValueError('Invalid camera rotation')
    q=[v/norm for v in q]
    if ext.get('coordinateSystem','rub')=='rdf':q=[q[3],q[2],-q[1],-q[0]]
    elif ext.get('coordinateSystem','rub')!='rub':raise ValueError('Unknown camera convention')
    return list(position),q


def reference_camera(world):
    world=Path(world)
    for filename,kind in [(world.with_suffix('.view.json'),'sidecar'),
                          (world.parent/'capture_frames.json','capture'),
                          (world.parent/'pose_operation.json','pose'),
                          (world.parent/'atlas_provenance.json','provenance'),
                          (world.parent/'world.json','provenance')]:
        try:
            data=json.loads(filename.read_text(encoding='utf-8-sig'))
            if kind=='sidecar':
                if data.get('schema')!='prague/world-view/v1':continue
                camera=data['camera']
            elif kind=='capture':camera=data['frames'][0]['camera']
            elif kind=='pose':camera=data['response']['frames'][0]['camera']
            else:
                if data.get('provider')!='atlas':continue
                camera=data['source_camera']
            canonical_pose(camera)
            intr=camera['intrinsics']
            if any(type(intr.get(k)) not in (int,float) or not math.isfinite(intr[k])
                   for k in ('width','height','fx','fy','cx','cy')):continue
            if min(intr[k] for k in ('width','height','fx','fy'))<=0:continue
            return copy.deepcopy(camera)
        except (OSError,ValueError,TypeError,KeyError,IndexError,RuntimeError):
            continue
    return None


def save_reference(world):
    """A sidecar travels with a raw GLB; the provider's binary remains untouched."""
    camera=reference_camera(world)
    if camera is not None:
        from streetlab.atlas_client import save
        save(Path(world).with_suffix('.view.json'),{'schema':'prague/world-view/v1','camera':camera,
                                                   'source_modified':False})
    return camera
