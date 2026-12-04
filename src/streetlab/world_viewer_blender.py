"""Load a selected world and delegate PC/VR presentation to the shared viewer."""
import argparse
from pathlib import Path
import runpy
import sys

import bpy
from mathutils import Vector


def prepare(world):
    if world.suffix.lower() == '.glb':
        bpy.ops.object.select_all(action='SELECT')
        bpy.ops.object.delete(use_global=False)
        bpy.ops.import_scene.gltf(filepath=str(world))
        scene = bpy.context.scene
        scene.render.engine = 'BLENDER_EEVEE'
        if scene.world is None:
            scene.world = bpy.data.worlds.new('Preview world')
        scene.world.use_nodes = True
        background = scene.world.node_tree.nodes.get('Background')
        background.inputs['Color'].default_value = (.6,.6,.6,1)
        background.inputs['Strength'].default_value = .8
    scene = bpy.context.scene
    meshes = [obj for obj in scene.objects if obj.type == 'MESH']
    if not meshes:
        raise ValueError('選んだ世界に表示できるメッシュがありません。')
    points = [obj.matrix_world @ Vector(corner) for obj in meshes for corner in obj.bound_box]
    low = Vector(tuple(min(p[i] for p in points) for i in range(3)))
    high = Vector(tuple(max(p[i] for p in points) for i in range(3)))
    center = (low + high) / 2
    if scene.camera is None:
        data = bpy.data.cameras.new('Preview camera')
        camera = bpy.data.objects.new('Preview camera',data)
        scene.collection.objects.link(camera)
        camera.location = Vector((center.x,center.y,low.z+1.65))
        # Generated street worlds place their reference viewpoint near the
        # origin. A bounding-box centre may lie inside a building instead.
        graph = bpy.context.evaluated_depsgraph_get()
        origin = Vector((0, 0, max(0, low.z) + 1.65))
        hit, point, normal, *_ = scene.ray_cast(graph, origin, (0, 0, -1), distance=5)
        if hit and normal.z >= .65:
            camera.location = point + Vector((0, 0, 1.65))
        camera.rotation_euler = Vector((0,1,0)).to_track_quat('-Z','Y').to_euler()
        from streetlab.world_reference import reference_camera
        reference=reference_camera(world)
        if reference is not None:
            import math
            from mathutils import Quaternion
            from streetlab.world_reference import canonical_pose
            position,q=canonical_pose(reference)
            conversion=Quaternion((1,0,0),math.pi/2)
            camera.location=conversion@Vector(position)
            camera.rotation_mode='QUATERNION'
            camera.rotation_quaternion=conversion@Quaternion((q[3],q[0],q[1],q[2]))
            data.sensor_fit='HORIZONTAL';data.sensor_width=36
            intr=reference['intrinsics'];data.lens=intr['fx']*data.sensor_width/intr['width']
            data.shift_x=.5-intr['cx']/intr['width']
            data.shift_y=(intr['cy']-intr['height']/2)/intr['width']
            scene['prague_reference_camera']='atlas_source'
        data.clip_start = .05
        data.clip_end = max(1000,(high-low).length*3)
        scene.camera = camera
    return {'mesh_count':len(meshes),'camera_available':scene.camera is not None,'source_modified':False}


if __name__ == '__main__':
    import json
    parser = argparse.ArgumentParser()
    parser.add_argument('--world',type=Path,required=True)
    parser.add_argument('--status',type=Path,required=True)
    parser.add_argument('--mode',choices=('desktop','vr'),required=True)
    parser.add_argument('--self-test',type=Path)
    parser.add_argument('--light',action='store_true')
    parser.add_argument('--preview-eevee',dest='eevee',action='store_true')
    args = parser.parse_args(sys.argv[sys.argv.index('--')+1:])
    try:
        result = prepare(args.world)
        if args.self_test:
            result.update(mode=args.mode,openxr_requested=False)
            shared = runpy.run_path(str(Path(__file__).with_name('studio_viewer_blender.py')))
            result['desktop'] = shared['prepare_desktop'](args.light,args.eevee)
            args.self_test.write_text(json.dumps(result),encoding='utf-8')
            print('PRAGUE_WORLD_VIEWER_PREPARE_OK',flush=True)
        else:
            sys.argv = [__file__,'--','--status',str(args.status),'--mode',args.mode]
            if args.light:
                sys.argv.append('--light')
            if args.eevee:
                sys.argv.append('--preview-eevee')
            runpy.run_path(str(Path(__file__).with_name('studio_viewer_blender.py')),run_name='__main__')
    except Exception as exc:
        args.status.write_text(json.dumps({'status':'error','vr':args.mode=='vr',
            'message':'世界を読み込めませんでした（'+type(exc).__name__+'）。GLBまたはBlenderファイルを確認してください。'},ensure_ascii=False),encoding='utf-8')
        raise
