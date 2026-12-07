"""Initialize a cleaned street with existing sky tools and render nearby floor viewpoints."""
from datetime import datetime
import json
import math
from pathlib import Path
import sys

import bpy
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from streetlab.sun_sky import set_sun, set_sky, get_sky_settings, save_sky_settings
from streetlab.atmosphere_mapping import initial_atmosphere
from streetlab.render_views import render_views
from streetlab.blender_presentation import configure_gpu, configure_opening_view
from streetlab.atlas_relight import CLOUD_COVER, prepare_atlas_materials, update_atlas_materials, weather_sun


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


class IndoorFloorError(ValueError):
    code = 'indoor_floor_unrecognized'


def indoor_capture_position(scene, manifest):
    """Find a clear camera on a real floor, using the Atlas viewpoint as the anchor."""
    graph = bpy.context.evaluated_depsgraph_get()
    anchor = Vector(manifest['camera_position'])
    low, high = manifest['height_low'], manifest['height_high']
    span = max(high - low, .01)
    nominal_eye = span * .13
    step = span * .12
    up = Vector((0, 0, 1))
    offsets = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, 1), (1, -1), (-1, -1)]
    for z in (anchor.z, low + span * .24):
        for x, y in offsets:
            probe = Vector((anchor.x + x * step, anchor.y + y * step, z))
            hit, floor, normal, *_ = scene.ray_cast(graph, probe, -up, distance=span)
            if not hit or normal.z < .5 or floor.z >= low + span * .55:
                continue
            gap = probe.z - floor.z
            eye = gap if (x, y) == (0, 0) and nominal_eye * .5 <= gap <= nominal_eye * 2 else nominal_eye
            raised = floor + up * (span * .001)
            if scene.ray_cast(graph, raised, up, distance=eye * 1.20)[0]:
                continue
            return list(floor + up * eye)
    raise IndoorFloorError('屋内の撮影位置を確保できません。元GLBの床とAtlasの開始位置を確認してください。')


def main(request_file):
    request = read(request_file)
    planned_views=None
    if request.get('capture_plan'):
        from streetlab.capture_plan import load_views
        planned_views=load_views(request['capture_plan'])
    folder = Path(request['output'])
    prepared = Path(request['prepared_dir'])
    location = request['location']
    atmosphere_file = Path(request['atmosphere_file'])
    reference = read(atmosphere_file)
    when = datetime.fromisoformat(request['local_datetime'])
    altitude = max(0.0, float(location['elevation']))
    source = prepared / 'street_relight.blend'
    bpy.ops.wm.open_mainfile(filepath=str(source))
    scene = bpy.context.scene
    assert not bpy.data.lights and not bpy.data.cameras
    background=next(n for n in scene.world.node_tree.nodes if n.type=='BACKGROUND')
    assert background.inputs['Strength'].default_value == 0
    background.name='Background'
    for material in bpy.data.materials:
        if material.users:
            output = next(n for n in material.node_tree.nodes if n.type == 'OUTPUT_MATERIAL' and n.is_active_output)
            shader = output.inputs['Surface'].links[0].from_node
            assert shader.type == 'BSDF_PRINCIPLED'
            assert shader.inputs['Emission Strength'].default_value == 0
    faces = sum(len(o.data.polygons) for o in scene.objects if o.type == 'MESH')
    initial = folder / 'street_initial.blend'
    scene['streetlab_location'] = json.dumps(location, ensure_ascii=False)
    scene['streetlab_atmosphere_reference_file'] = str(atmosphere_file)
    scene['streetlab_camera_plan_file'] = str(folder/'camera.json')
    inventory_file=request.get('inventory_file')
    inventory=read(inventory_file) if inventory_file else None
    if inventory_file:
        scene['streetlab_inventory_file']=inventory_file
    if request.get('capture_plan'):
        scene['streetlab_road_capture_plan_file'] = request['capture_plan']
    # Add per-build metadata to a copy; inventory/checkpoint hashes refer to
    # the immutable prepared input and must survive failed initialization.
    source=folder/'street_dark.blend'
    bpy.ops.wm.save_as_mainfile(filepath=str(source),compress=True)
    sun_options = {'latitude': location['latitude'], 'longitude': location['longitude'],
                   'date': when.date().isoformat(), 'time': when.timetz().isoformat(), 'altitude': altitude}
    sun = set_sun(scene=scene, **sun_options)
    mapping = initial_atmosphere(reference, altitude)
    cloud_cover = request.get('cloud_cover')
    sunlight = weather_sun(sun['solar_position']['elevation_deg'], cloud_cover)
    set_sky(scene, **mapping['initial'], **sunlight)
    if cloud_cover is not None:
        scene[CLOUD_COVER] = cloud_cover
    texture_preservation = None
    if request.get('preserve_atlas_texture'):
        prepare_atlas_materials(scene)
        texture_preservation = update_atlas_materials(scene)
    scene.view_settings.view_transform=request.get('view_transform','AgX')
    scene.view_settings.look='None'
    scene.view_settings.exposure=float(request.get('exposure',-2.0))
    if inventory:
        ids={obj['id'] for obj in inventory['objects']}
        with bpy.data.libraries.load(request['inventory_blend'],link=False) as (available,target):
            target.objects=[name for name in available.objects if name in ids]
        collection=bpy.data.collections.new('Detected windows and fixtures')
        scene.collection.children.link(collection)
        for marker in target.objects:
            if marker is None or marker.type!='EMPTY':
                raise ValueError('検出マーカーがEmpty以外になっています。')
            collection.objects.link(marker)
        if len(target.objects)!=len(ids):
            raise ValueError('検出結果のマーカーがそろっていません。')
    scene.render.engine = 'CYCLES'
    scene.cycles.samples=int(request.get('samples',16))
    scene.cycles.use_denoising=True
    scene.cycles.preview_samples=64
    scene.cycles.use_preview_denoising=True
    render_device = configure_gpu(scene)
    manifest = read(prepared / 'views.json')
    bounded = request.get('preparation_summary') or {}
    opening_position = manifest['camera_position']
    positions = manifest.get('positions') or [opening_position]
    if bounded.get('preserve_interior'):
        opening_position = indoor_capture_position(scene, manifest)
        positions = [opening_position]
    if request.get('capture_plan'):
        if planned_views:opening_position=[planned_views[0]['matrix_world'][i][3] for i in range(3)]
    configure_opening_view(scene,opening_position)
    scene['streetlab_location'] = json.dumps(location, ensure_ascii=False)
    scene['streetlab_initial_conditions'] = json.dumps({'sun': sun, 'atmosphere': mapping}, ensure_ascii=False)
    save_sky_settings(folder / 'initial_sky.json', scene)
    bpy.ops.wm.save_as_mainfile(filepath=str(initial), compress=True)
    bpy.ops.wm.open_mainfile(filepath=str(initial))
    scene = bpy.context.scene
    applied = get_sky_settings(scene).to_dict()
    assert applied['altitude'] == altitude
    assert abs(applied['aerosols'] - mapping['initial']['aerosols']) < 1e-4
    assert abs(applied['ozone'] - mapping['initial']['ozone']) < 1e-5
    assert not bpy.data.lights and not bpy.data.cameras
    assert scene.view_settings.view_transform==request.get('view_transform','AgX')
    assert scene.view_settings.exposure==float(request.get('exposure',-2.0))
    if inventory:
        assert sum(obj.type=='EMPTY' and obj.name in ids for obj in scene.objects)==len(ids)
    assert sum(len(o.data.polygons) for o in scene.objects if o.type == 'MESH') == faces
    graph = bpy.context.evaluated_depsgraph_get()
    meshes = [o for o in scene.objects if o.type == 'MESH']
    corners = [o.matrix_world @ Vector(c) for o in meshes for c in o.bound_box]
    span = max(max(p[i] for p in corners) - min(p[i] for p in corners) for i in range(3))
    names, records = [], []
    if request.get('capture_plan'):
        from streetlab.capture_world_blender import install_cameras
        capture_plan={'views':planned_views}
        names,heights,transform=install_cameras(initial,Path(request['capture_source']),capture_plan['views'])
        scene=bpy.context.scene
        records=[{'camera':name,'position':[view['matrix_world'][i][3] for i in range(3)],
                  'height_above_floor':height,'plan_image':view['image'],'projection':'equirectangular'}
                 for name,height,view in zip(names,heights,capture_plan['views'])]
        positions=[]
    for position in positions[:3]:
        if bounded.get('fallback_capture') and names:
            break
        origin = Vector(position)
        hit, point, normal, *_ = scene.ray_cast(graph, origin, Vector((0, 0, -1)), distance=max(span, 3))
        if not hit or normal.z < 0.5 or origin.z <= point.z:
            continue
        for index in range(4):
            name = f'initial_{len(names):02d}'
            data = bpy.data.cameras.new(name)
            data.lens = 24
            data.clip_start = max(0.001, span * 0.0001)
            data.clip_end = max(100.0, span * 20)
            camera = bpy.data.objects.new(name, data)
            scene.collection.objects.link(camera)
            camera.location = origin
            angle = index * math.pi / 2
            camera.rotation_euler = Vector((math.cos(angle), math.sin(angle), 0)).to_track_quat('-Z', 'Y').to_euler()
            names.append(name)
            records.append({'camera': name, 'position': list(origin), 'floor': list(point),
                            'height_above_floor': origin.z - point.z})
    if not names:
        raise ValueError('清掃後の街に床のある撮影位置を確認できませんでした。')
    bpy.context.view_layer.update()
    camera=bpy.context.scene.objects[names[0]]
    (folder/'camera.json').write_text(json.dumps({'source_blend':str(initial),
        'compatible_blends':[str(source),str(initial)],'matrix_world':[list(row) for row in camera.matrix_world],
        'altitude_m':altitude,'fixture_inventory':None},indent=2),encoding='utf-8')
    if inventory_file:
        camera_record=read(folder/'camera.json')
        camera_record['semantic_inventory']=inventory_file
        (folder/'camera.json').write_text(json.dumps(camera_record,indent=2),encoding='utf-8')
    settings = None
    residual_summary=next((read(p) for p in (prepared/'sky_residual_status.json',
        prepared/'residual_loop/status.json') if p.exists()),None)
    if request.get('capture_enabled',True):
        settings = render_views({'sun': sun_options, 'sky': {**sunlight, 'altitude': altitude},
        'atmosphere_reference': atmosphere_file, 'width': request['width'], 'height': request['height'],
        'samples': request['samples'],'exposure':request.get('exposure',-2.0)}, folder / 'renders', camera_names=names)
    # Helpers only exist in this background process, after the deliverable was saved.
    result = {'dark_blend': str(source), 'dark_glb': str(prepared / 'street_relight.glb'),
        'initial_blend': str(initial), 'render_settings': str(settings) if settings else None,
        'views': records if settings else [],'camera_plan_views':records,
        'camera_plan_file':str(folder/'camera.json'),'capture_enabled':request.get('capture_enabled',True),
        'preparation_summary':request.get('preparation_summary'),
        'location': location, 'sun': sun, 'sky': applied, 'atmosphere_reference': mapping,
        'cloud_cover': cloud_cover, 'texture_preservation': texture_preservation,
        'reference_file': str(atmosphere_file), 'faces': faces,
        'initial_scene_verified_after_reload': True, 'cameras_saved': 0, 'lights_saved': 0,
        'render_device':render_device,'opening_view':'RENDERED','detection_markers_hidden':True,
        'sky_residual_cleanup':residual_summary,
        'capture_plan':request.get('capture_plan'),
        'inventory_file':inventory_file,'inventory_blend':request.get('inventory_blend'),
        'inventory_summary':{'windows':sum(obj['kind']=='window' for obj in inventory['objects']),
            'fixtures':sum(obj['kind']!='window' for obj in inventory['objects']),
            'lighting_assigned':False,'materials_assigned':False} if inventory else None,
        'capture_color_management':{'view_transform':scene.view_settings.view_transform,
            'look':scene.view_settings.look,'exposure':scene.view_settings.exposure},
        'time_selection':str(folder/'time_selection.json') if (folder/'time_selection.json').exists() else None,
        'weather_reference':str(folder/'weather.json') if (folder/'weather.json').exists() else None,
        'viewpoint_method': 'HPC Mask2Former road masks + HPC VLM branch exploration + verified road camera plan' if request.get('capture_plan') else 'cleanup survey positions with floor raycast; four horizontal directions each'}
    unverified=(request.get('preparation_summary') or {}).get('road_vlm_unverified_views',[])
    if request.get('capture_plan') and unverified:
        result['viewpoint_method']='Mask2Former road masks + verified 3D road geometry; unverified VLM street exits excluded'
    if bounded.get('preserve_interior'):
        floor='Underwater floor' if bounded.get('sky_environment')=='underwater' else 'Indoor floor'
        result['viewpoint_method']=f'{floor} raycast; four horizontal views; original geometry preserved'
    (folder / 'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    request_file=Path(sys.argv[sys.argv.index('--') + 1]).resolve()
    try:main(request_file)
    except Exception as exc:
        from streetlab.capture_world_blender import CaptureGroundError
        from streetlab.capture_plan import CapturePlanError
        if isinstance(exc,(CaptureGroundError,CapturePlanError,IndoorFloorError)):
            from streetlab.atlas_client import save
            save(Path(read(request_file)['output'])/'initialization_error.json',
                 {'code':exc.code,'message':str(exc)})
        raise
