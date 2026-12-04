"""Pack two evaluation copies with exactly the same starting camera."""
import json
from pathlib import Path
import sys

import bpy
from mathutils import Matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from streetlab.blender_vr_quality import configure
from streetlab.blender_presentation import configure_lighting_delivery


def pack(request):
    output = Path(request['output'])
    matrix = request.get('camera')
    if matrix is None:
        bpy.ops.wm.open_mainfile(filepath=request['after'])
        if not bpy.context.scene.camera:
            raise ValueError('両方の世界で共通に使う開始視点がありません。camera.jsonを確認してください。')
        matrix = [list(row) for row in bpy.context.scene.camera.matrix_world]
    results = {'camera': matrix}
    for condition, filename in [('before', '02_before.blend'), ('after', '03_after.blend')]:
        bpy.ops.wm.open_mainfile(filepath=request[condition])
        scene = bpy.context.scene
        if bpy.data.libraries:
            raise ValueError('外部リンクのある世界は評価用に保存できません。')
        camera = bpy.data.objects.new('Evaluation viewpoint', bpy.data.cameras.new('Evaluation viewpoint'))
        scene.collection.objects.link(camera)
        camera.matrix_world = Matrix(matrix)
        camera.data.type = 'PERSP'
        camera.data.lens = 24
        camera.data.clip_start = .05
        camera.data.clip_end = 1000
        scene.camera = camera
        quality = configure(scene)
        configure_lighting_delivery(scene)
        for image in bpy.data.images:
            if image.source == 'FILE' and image.users:
                image.pack()
        for text in list(bpy.data.texts):
            bpy.data.texts.remove(text)
        scene.name = 'Evaluation world'
        bpy.ops.wm.save_as_mainfile(filepath=str(output / filename), check_existing=False, compress=True)
        results[condition] = {'scene': scene.name, 'packed_images': all(
            bool(image.packed_file or image.packed_files) for image in bpy.data.images
            if image.source == 'FILE' and image.users)}
        results['profile'] = quality
    (output / 'packed.json').write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')
    return results


if __name__ == '__main__':
    pack(json.loads(Path(sys.argv[sys.argv.index('--') + 1]).read_text(encoding='utf-8')))
