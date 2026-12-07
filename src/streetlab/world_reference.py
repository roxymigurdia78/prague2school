"""Find a saved Atlas reference camera without guessing a spawn from mesh bounds."""
import copy
import json
import math
from pathlib import Path
import re


OPEN_AIR = re.compile(r'\b(?:outdoors?|open[- ]air|roofless|open to (?:the )?sky|open sk(?:y|ies)|above (?:the )?water)\b|屋外|野外|青空の下', re.I)
UNDERWATER = re.compile(
    r'\b(?:underwater(?![- ]themed)|submerged|sea\s*floor|ocean floor|seabed|'
    r'(?:below|beneath|under) (?:the )?(?:water surface|surface of (?:the water|the sea|the ocean|a lake)|waves))\b|水中|海底|湖底|水面下',
    re.I,
)
INDOOR = re.compile(
    r'\b(?:indoors?|interior(?!\s+(?:courtyard|garden|square|plaza)\b)|'
    r'(?:inside|within) (?:an? |the )?(?:[\w-]+\s+){0,3}'
    r'(?:room|hall|gym(?:nasium)?|warehouse|building|cabin|spacecraft|spaceship|cave|tunnel)|'
    r'(?:in|set in) (?:an? |the )?(?:[\w-]+\s+){0,2}(?:cave|tunnel|cabin)|'
    r'enclosed\s+(?:room|hall|arena|cabin|passage|tunnel)|'
    r'living room|bedroom|control room|cockpit|engine room)\b|屋内|室内|船内|洞窟の中|トンネル内',
    re.I,
)
ENCLOSURE = re.compile(r'\b(?:covered\s+(?:passage|walkway|arcade)|cabin|cave|tunnel|ceiling)\b|天井|洞窟|トンネル', re.I)
TRANSITION = re.compile(r'\b(?:opens? onto|leads? (?:into|out|to)|connects? (?:the|to)|emerges? (?:into|from)|'
                        r'transitions? (?:from|into)|(?:walks?|steps?) (?:into|out))\b|通り抜け|行き来|つなが', re.I)
VIEWPOINT = re.compile(r'\b(?:camera|viewpoint|viewer|scene) (?:is|stands?|stays?|starts?|remains?)\s+([^.!?\n]+)', re.I)


def scene_environment(prompt):
    """Classify the occupied space, keeping an adjacent feature distinct from it."""
    description = prompt.split('\n\n', 1)[0].strip()
    opening = re.split(r'[.!?](?=\s|$)|[。！？\n]', description, maxsplit=1)[0]
    introduction = re.split(r'\b(?:with|without|beside|outside|near|overlooking|next to|alongside|looking toward)\b',
                            opening, maxsplit=1, flags=re.I)[0]
    # A traversable transition or a covered outdoor section needs per-view
    # review. Windows and descriptions of adjacent interiors don't trigger it.
    if (OPEN_AIR.search(description) and (INDOOR.search(description) or
            UNDERWATER.search(description) or ENCLOSURE.search(description)) and TRANSITION.search(description)):
        return 'mixed'
    entry=VIEWPOINT.search(description)
    if entry:
        introduction=re.split(r'\b(?:with|looking|facing|overlooking|near|beside)\b',
                              entry[1],maxsplit=1,flags=re.I)[0]
    if OPEN_AIR.search(introduction):
        return 'outdoor'
    if UNDERWATER.search(introduction):
        return 'underwater'
    if INDOOR.search(introduction) and not re.search(r'\b(?:no|not) indoors?\b', introduction, re.I):
        return 'indoor'
    return 'unspecified'


def indoor_scene(prompt):
    """Recognize an explicitly indoor setting without treating mixed walks as rooms."""
    return scene_environment(prompt) == 'indoor'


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
