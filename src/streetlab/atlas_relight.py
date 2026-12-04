"""Retain Atlas surface detail when relighting a texture with baked shading."""
import math

from streetlab.sun_sky import BACKGROUND_NODE, get_sky_settings


HORIZON_DEGREES = -.833
WEIGHT_NODE = 'Atlas texture preservation weight'
TEXTURE_NODE = 'Atlas camera texture'
MIX_NODE = 'Atlas texture preservation'
CLOUD_COVER = 'streetlab_cloud_cover'
FACADE_WEIGHT_NODE = 'Atlas facade texture multiplier'
FACADE_MULTIPLIER = 1.33


def saved_cloud_cover(weather):
    sample = (weather or {}).get('selected_sample') or {}
    value = sample.get('cloud_cover')
    if type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 100:
        return float(value)
    return None


def weather_sun(elevation, cover):
    fraction = cover / 100 if cover is not None else 0
    transmission = (1 - fraction)**1.4 if fraction < .95 else 0.0
    return {'sun_disc': elevation > HORIZON_DEGREES and transmission > 0,
            'sun_intensity': transmission}


def prepare_atlas_materials(scene):
    for material in _materials(scene):
        nodes, links = material.node_tree.nodes, material.node_tree.links
        if nodes.get(MIX_NODE):
            _prepare_facade_weight(nodes, links)
            continue
        output = next(n for n in nodes if n.type == 'OUTPUT_MATERIAL' and n.is_active_output)
        surface = output.inputs['Surface'].links[0].from_node
        if surface.type != 'BSDF_PRINCIPLED' or not surface.inputs['Base Color'].is_linked:
            continue
        texture = surface.inputs['Base Color'].links[0].from_socket
        surface.inputs['Roughness'].default_value = 1
        surface.inputs['Specular IOR Level'].default_value = .24
        # This contribution is visible to the camera only. It does not turn
        # the street into a light source or change materials in the dark scene.
        camera = nodes.new('ShaderNodeLightPath')
        weight = nodes.new('ShaderNodeMath')
        weight.name = WEIGHT_NODE
        weight.operation = 'MULTIPLY'
        weight.inputs[1].default_value = 0
        baked = nodes.new('ShaderNodeEmission')
        baked.name = TEXTURE_NODE
        baked.inputs['Strength'].default_value = 0
        mix = nodes.new('ShaderNodeMixShader')
        mix.name = MIX_NODE
        links.new(camera.outputs['Is Camera Ray'], weight.inputs[0])
        links.new(surface.outputs['BSDF'], mix.inputs[1])
        links.new(texture, baked.inputs['Color'])
        links.new(baked.outputs[0], mix.inputs[2])
        links.new(mix.outputs[0], output.inputs['Surface'])
        _prepare_facade_weight(nodes, links)


def _prepare_facade_weight(nodes, links):
    if nodes.get(FACADE_WEIGHT_NODE):
        return
    geometry = nodes.new('ShaderNodeNewGeometry')
    components = nodes.new('ShaderNodeSeparateXYZ')
    slope = nodes.new('ShaderNodeMath')
    slope.operation = 'ABSOLUTE'
    facade = nodes.new('ShaderNodeMapRange')
    facade.interpolation_type = 'SMOOTHERSTEP'
    facade.clamp = True
    # Wall irregularities also tilt the normals of adjacent triangles. Blend
    # gradually up to steep slopes so the correction has no hard boundary.
    facade.inputs['From Min'].default_value = .42
    facade.inputs['From Max'].default_value = .80
    facade.inputs['To Min'].default_value = FACADE_MULTIPLIER
    facade.inputs['To Max'].default_value = 1
    strength = nodes.new('ShaderNodeMath')
    strength.name = FACADE_WEIGHT_NODE
    strength.operation = 'MULTIPLY'
    strength.use_clamp = True
    links.new(geometry.outputs['Normal'], components.inputs['Vector'])
    links.new(components.outputs['Z'], slope.inputs[0])
    links.new(slope.outputs[0], facade.inputs['Value'])
    links.new(nodes[WEIGHT_NODE].outputs[0], strength.inputs[0])
    links.new(facade.outputs[0], strength.inputs[1])
    links.new(strength.outputs[0], nodes[MIX_NODE].inputs[0])


def update_atlas_materials(scene, sky=None, world_strength=None):
    materials = [m for m in _materials(scene) if m.node_tree.nodes.get(MIX_NODE)]
    if not materials:
        return None
    if sky is None:
        sky = get_sky_settings(scene).to_dict()
    if world_strength is None:
        world_strength = scene.world.node_tree.nodes[BACKGROUND_NODE].inputs['Strength'].default_value
    cover = scene.get(CLOUD_COVER, 0)
    elevation = max(0, sky['sun_elevation'])
    daylight = min(1, elevation / 12)
    weight = .72 * (cover / 100)**2 * daylight if world_strength > 0 else 0
    strength = 1.75 * math.sqrt(math.sin(math.radians(elevation)) / .60) * world_strength
    for material in materials:
        nodes = material.node_tree.nodes
        nodes[WEIGHT_NODE].inputs[1].default_value = weight
        nodes[TEXTURE_NODE].inputs['Strength'].default_value = strength
    result = {'cloud_cover': cover, 'camera_texture_weight': weight, 'texture_strength': strength}
    if any(m.node_tree.nodes.get(FACADE_WEIGHT_NODE) for m in materials):
        result['maximum_facade_texture_weight'] = min(1, weight * FACADE_MULTIPLIER)
    return result


def _materials(scene):
    return {slot.material for obj in scene.objects if obj.type == 'MESH'
            for slot in obj.material_slots if slot.material and slot.material.get('relight_prepared')}
