"""Smooth relightable, normal-less meshes without moving any vertices."""
import math


def configure_mesh_normals(scene,angle_degrees=45):
    changed=[]
    for obj in scene.objects:
        if obj.type!='MESH':continue
        mesh=obj.data
        if mesh.has_custom_normals or not mesh.polygons or any(p.use_smooth for p in mesh.polygons):
            continue
        if not any(slot.material and slot.material.get('relight_prepared') for slot in obj.material_slots):
            continue
        if not hasattr(mesh,'set_sharp_from_angle'):continue
        # Preserve hard architectural corners; only lighting normals interpolate.
        mesh.polygons.foreach_set('use_smooth',[True]*len(mesh.polygons))
        mesh.set_sharp_from_angle(angle=math.radians(angle_degrees))
        mesh.update()
        mesh['prague_smooth_angle_degrees']=angle_degrees
        changed.append(obj.name)
    return {'objects':changed,'angle_degrees':angle_degrees,'vertices_moved':0,
            'faces_added':0,'custom_normals_preserved':True}
