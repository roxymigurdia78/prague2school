"""Shared EEVEE display preset for prague PC/Quest views; never saves sources."""
import json

MAX_TEXTURE_EDGE=16384
PROFILE_NAME="prague-eevee512-native-atlas-v4"


def limit_textures(maximum=MAX_TEXTURE_EDGE):
    import bpy
    count=0
    for image in bpy.data.images:
        width,height=image.size
        if image.source=='FILE' and max(width,height)>maximum:
            factor=maximum/max(width,height)
            image.scale(max(1,round(width*factor)),max(1,round(height*factor)))
            count+=1
    return count


def configure(scene):
    import bpy
    texture_images=[i for i in bpy.data.images if i.source=='FILE' and i.users and i.size[0]]
    source_edge=max((max(i.size) for i in texture_images),default=0)
    system=bpy.context.preferences.system
    if hasattr(system,'anisotropic_filter'):
        system.anisotropic_filter='FILTER_16'
    try:
        scene.render.engine='BLENDER_EEVEE'
    except TypeError:
        scene.render.engine='BLENDER_EEVEE_NEXT'
    settings=scene.eevee
    settings.taa_samples=512
    settings.taa_render_samples=512
    settings.use_raytracing=True
    settings.ray_tracing_method='SCREEN'
    settings.ray_tracing_options.resolution_scale='1'
    settings.ray_tracing_options.screen_trace_quality=1.0
    settings.use_shadow_jitter_viewport=True
    settings.shadow_ray_count=4
    settings.shadow_step_count=8
    settings.shadow_resolution_scale=1.0
    settings.shadow_pool_size='128'
    settings.use_volumetric_shadows=False
    settings.volumetric_samples=16
    settings.volumetric_tile_size='16'
    settings.gi_cubemap_resolution='256'
    settings.use_fast_gi=True
    settings.fast_gi_method='GLOBAL_ILLUMINATION'
    settings.fast_gi_resolution='1'
    settings.fast_gi_ray_count=4
    settings.fast_gi_step_count=32
    scene.render.use_simplify=True
    scene.render.simplify_subdivision=0
    scene.render.simplify_subdivision_render=0
    maximum=MAX_TEXTURE_EDGE
    gpu_limit=None
    if not getattr(getattr(bpy,'app',None),'background',True):
        try:
            import gpu
            detected=gpu.capabilities.max_texture_size_get()
            if isinstance(detected,int) and detected>0:
                gpu_limit=detected;maximum=min(maximum,detected)
        except (ImportError,RuntimeError,AttributeError):
            pass
    changed=limit_textures(maximum)
    from streetlab.mesh_shading import configure_mesh_normals
    normal_settings=configure_mesh_normals(scene)
    report={'profile':PROFILE_NAME,'engine':scene.render.engine,'viewport_samples':settings.taa_samples,
        'render_samples':settings.taa_render_samples,'raytracing':settings.use_raytracing,
        'raytracing_method':settings.ray_tracing_method,
        'raytracing_resolution':settings.ray_tracing_options.resolution_scale,
        'raytracing_precision':settings.ray_tracing_options.screen_trace_quality,
        'shadow_jitter_viewport':settings.use_shadow_jitter_viewport,
        'shadow_ray_count':settings.shadow_ray_count,'shadow_step_count':settings.shadow_step_count,
        'shadow_resolution_scale':settings.shadow_resolution_scale,'shadow_pool_mb':int(settings.shadow_pool_size),
        'volumetric_shadows':settings.use_volumetric_shadows,'volume_samples':settings.volumetric_samples,
        'fast_gi':settings.use_fast_gi,'fast_gi_method':settings.fast_gi_method,
        'fast_gi_resolution':settings.fast_gi_resolution,'fast_gi_rays':settings.fast_gi_ray_count,
        'fast_gi_steps':settings.fast_gi_step_count,'fast_gi_precision':settings.fast_gi_quality,
        'maximum_texture_edge':MAX_TEXTURE_EDGE,'textures_resized':changed,
        'effective_texture_edge':maximum,'gpu_texture_edge':gpu_limit,
        'source_texture_max_edge':source_edge,
        'actual_texture_max_edge':max((max(i.size) for i in texture_images),default=0),
        'anisotropic_filter':getattr(system,'anisotropic_filter',None),
        'lower_resolution_source':bool(source_edge and source_edge<8192),
        'mesh_shading':normal_settings,
        'resolution_control':'OpenXR runtime / SteamVR','refresh_control':'OpenXR runtime / SteamVR',
        'original_file_saved':False}
    scene['prague_vr_quality']=json.dumps(report)
    tracing='ON' if settings.use_raytracing else 'OFF'
    print('表示設定: EEVEE / Viewport '+str(settings.taa_samples)+' / Render '+str(settings.taa_render_samples)+' / 元テクスチャ実寸優先 / Raytracing '+tracing,flush=True)
    print('画像の実解像度: '+str(report['actual_texture_max_edge'])+' px / この環境の上限: '+str(maximum)+' px',flush=True)
    return report
