"""Place saved road cameras on a prepared scene and call the settings-aware renderer."""

import argparse
import json
from pathlib import Path
import sys

import bpy
from mathutils import Matrix,Vector

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from streetlab.render_views import render_views
from streetlab.capture_plan import validate_views


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def open_scene(path):
    bpy.ops.wm.open_mainfile(filepath=str(path))
    return bpy.context.scene


def mesh_frames(scene):
    meshes = [obj for obj in scene.objects if obj.type == 'MESH']
    if not meshes:
        raise ValueError('No street meshes found when transferring the capture plan')
    return {obj.name:{'matrix':obj.matrix_world.copy(),'vertices':len(obj.data.vertices),
                      'faces':len(obj.data.polygons)} for obj in meshes}


def shared_transform(source,target):
    if source.keys()!=target.keys():
        raise ValueError('Capture plan and prepared street have different mesh names')
    transform=None
    for name in sorted(source):
        a,b=source[name],target[name]
        if (a['vertices'],a['faces'])!=(b['vertices'],b['faces']):
            raise ValueError('Capture plan and prepared street have different mesh geometry')
        candidate=b['matrix']@a['matrix'].inverted()
        if transform is None:transform=candidate
        elif any(abs(transform[i][j]-candidate[i][j])>1e-4 for i in range(4) for j in range(4)):
            raise ValueError('Street meshes do not share a common capture-plan transform')
    return transform


class CaptureGroundError(ValueError):
    code='capture_floor_invalid'


def ground(scene, graph, position,expected_floor=None):
    if expected_floor is not None:
        height=position.z-expected_floor.z
        if height<=0:raise CaptureGroundError('撮影位置が保存済みの床より下にあります。')
        tolerance=max(1e-5,height*.05)
        distance=height+tolerance
        minimum=height*.02
    else:
        # Legacy external plans may lack anchors. Bound the search by the
        # actual mesh rather than assuming every scene uses metre units.
        lows=[(o.matrix_world@Vector(c)).z for o in scene.objects if o.type=='MESH' for c in o.bound_box]
        distance=max(3,position.z-min(lows)+.15) if lows else 3
        tolerance=None;minimum=.15
    hit, point, normal, *_ = scene.ray_cast(graph, position, (0, 0, -1), distance=distance)
    if not hit or normal.z < 0.5 or position.z - point.z < minimum:
        raise CaptureGroundError(f'撮影位置 {tuple(position)} の下に、計画と一致する床を確認できません。道路処理の保存結果を確認してください。')
    if expected_floor is not None and (point-expected_floor).length>tolerance:
        raise CaptureGroundError('実際の地面と撮影計画の床位置が一致しません。別の面を床として採用せず停止しました。')
    return point


def install_cameras(target, source, views):
    validate_views(views)
    matrices = [Matrix(view['matrix_world']) for view in views]
    transform = Matrix.Identity(4)
    source_floor = None
    if source != target:
        scene = open_scene(source)
        source_frames = mesh_frames(scene)
        graph = bpy.context.evaluated_depsgraph_get()
        source_floor = [ground(scene, graph, pose.translation,
            Vector(view['floor_position']) if 'floor_position' in view else None) for pose,view in zip(matrices,views)]

    scene = open_scene(target)
    if any(obj.type == 'LIGHT' for obj in scene.objects):
        raise ValueError('Use the prepared street_relight.blend with the original lights removed')
    materials = {slot.material for obj in scene.objects if obj.type == 'MESH'
                 for slot in obj.material_slots if slot.material}
    if not materials or any(not mat.get('relight_prepared') for mat in materials):
        raise ValueError('Use the prepared street_relight.blend with relightable materials')

    if source_floor is not None:
        transform=shared_transform(source_frames,mesh_frames(scene))
    graph = bpy.context.evaluated_depsgraph_get()
    poses, offsets = [], []
    for i, matrix in enumerate(matrices):
        pose = transform @ matrix
        expected=(transform@source_floor[i] if source_floor is not None else
                  Vector(views[i]['floor_position']) if 'floor_position' in views[i] else None)
        floor = ground(scene, graph, pose.translation,expected)
        if source_floor is not None:
            expected = transform @ source_floor[i]
            if (floor - expected).length > max(1e-5,(pose.translation.z-expected.z)*.05):
                raise ValueError(f'Capture viewpoint {i + 1} does not align with the prepared road')
        poses.append(pose)
        offsets.append(float(pose.translation.z - floor.z))

    names = []
    for view, pose in zip(views, poses):
        name = Path(view['image']).stem
        data = bpy.data.cameras.new(name)
        data.type = 'PANO'
        data.panorama_type = 'EQUIRECTANGULAR'
        camera = bpy.data.objects.new(name, data)
        scene.collection.objects.link(camera)
        camera.matrix_world = pose
        names.append(camera.name)
    bpy.context.view_layer.update()
    return names, offsets, [list(row) for row in transform]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('target', type=Path)
    parser.add_argument('--capture-plan', type=Path, required=True)
    parser.add_argument('--capture-source', type=Path)
    parser.add_argument('--atmosphere-reference', type=Path, required=True)
    parser.add_argument('--settings', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(sys.argv[sys.argv.index('--') + 1:])
    plan = read_json(args.capture_plan)
    source = args.capture_source or plan.get('source')
    if source is None:
        source = read_json(args.capture_plan.with_name('views.json'))['source']
    source = Path(source).resolve(strict=True)
    from streetlab.capture_plan import load_views
    views = load_views(args.capture_plan)
    if not views or any(view.get('projection') != 'equirectangular' for view in views):
        raise ValueError('Capture plan must contain equirectangular road viewpoints')
    settings = read_json(args.settings) if args.settings else {}
    if 'atmosphere_reference' in settings:
        raise ValueError('Pass the atmosphere reference only with --atmosphere-reference')
    settings.setdefault('width', 2048)
    settings.setdefault('height', settings['width'] // 2)
    settings['atmosphere_reference'] = args.atmosphere_reference

    cameras, heights, transform = install_cameras(args.target.resolve(), source, views)
    manifest = render_views(settings, args.output, camera_names=cameras)
    report = read_json(manifest)
    report['capture_plan'] = {'file': str(args.capture_plan), 'source_blend': str(source),
                              'survey_to_render_matrix': transform}
    for rendered, planned, height in zip(report['views'], views, heights):
        rendered.update(plan_image=planned['image'], height_above_road=height)
    temporary = manifest.with_suffix('.tmp')
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(manifest)
    print(manifest, flush=True)


if __name__ == '__main__':
    main()
