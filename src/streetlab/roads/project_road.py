"""Run in Blender. Project road observations and validate the traversable grid."""

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector


def hit_floor(scene, graph, x, y, z, distance):
    hit, point, normal, *_ = scene.ray_cast(graph, (x, y, z), (0, 0, -1), distance=distance)
    return point if hit and normal.z >= 0.65 else None


def seed_floor(scene, graph, start, eye):
    """Keep the requested XY, including when reconstruction puts the floor above Z."""
    x, y, z = start
    point = hit_floor(scene, graph, x, y, z, 5)
    if point is None:
        # Atlas surfaces can sit slightly above the nominal origin. Probe from
        # one eye height higher; never jump to a distant rooftop or change XY.
        point = hit_floor(scene, graph, x, y, z + eye, 5 + eye)
    return point


def nearby_offsets(radius, spacing):
    span = math.ceil(radius / spacing)
    return sorted(((i * spacing, j * spacing) for i in range(-span, span + 1)
                   for j in range(-span, span + 1) if math.hypot(i * spacing, j * spacing) <= radius + 1e-8),
                  key=lambda point: (math.hypot(*point), point))


def floor_below_steep_surfaces(scene, graph, x, y, top, bottom, epsilon):
    """Follow one downward ray past steep faces to its first walkable slope."""
    for _ in range(12):
        if top <= bottom:
            break
        hit, point, normal, *_ = scene.ray_cast(graph, (x, y, top), (0, 0, -1), distance=top-bottom)
        if not hit:
            break
        if normal.z >= .65:
            return point
        top = min(top, point.z) - epsilon
    return None


def automatic_seed(scene,graph,request):
    """Find a local supported floor patch; never relax the slope threshold."""
    start=list(request['start']);eye=request['eye'];step=request['step']
    hint=start.copy()
    try:
        metadata=json.loads((Path(request['source']).parent/'views.json').read_text(encoding='utf-8'))
        candidate=metadata.get('camera_position')
        if (isinstance(candidate,list) and len(candidate)==3 and
                all(type(v) in (int,float) and math.isfinite(v) for v in candidate)):
            hint=candidate
    except (OSError,ValueError,TypeError):pass
    reference=request.get('reference_eye')
    if reference is not None:
        if len(reference)!=3 or not all(type(v) in (int,float) and math.isfinite(v) for v in reference):
            raise ValueError('Invalid reference camera position')
        hint=list(reference)
    top=max(hint[2],start[2]+2*eye)
    distance=max(5,eye*3,abs(hint[2]-start[2])+eye*2)
    hit,baseline,*_=scene.ray_cast(graph,(hint[0],hint[1],top),(0,0,-1),distance=distance)
    baseline_z=baseline.z if hit else None
    radius=min(eye,max(eye*.5,step*2));spacing=step/2
    report={'method':'local-supported-floor-v2','requested_start':start,'reference_camera':hint,
            'radius':radius,'baseline_floor_z':baseline_z,'tested':0,'slope_threshold':.65}
    if reference is not None:report['reference_source']='atlas_camera'

    def check_candidate(point, shift, effective_eye):
        blocked,*_=scene.ray_cast(graph,point+Vector((0,0,.04)),(0,0,1),distance=effective_eye+.1)
        if blocked:
            return False
        supported=0
        for sx,sy in ((step/2,0),(-step/2,0),(0,step/2),(0,-step/2)):
            neighbor=hit_floor(scene,graph,point.x+sx,point.y+sy,point.z+step,step*2)
            if neighbor is not None and abs(neighbor.z-point.z)<=step*.7:supported+=1
        if supported<3:
            return False
        # Check the small lateral move at eye level for a wall or obstacle.
        origin=Vector((hint[0],hint[1],point.z+effective_eye))
        delta=point+Vector((0,0,effective_eye))-origin
        if delta.length>1e-5:
            blocked,*_=scene.ray_cast(graph,origin,delta.normalized(),distance=delta.length)
            if blocked:
                return False
        report.update(selected_floor=list(point),horizontal_shift=shift,supported_neighbors=supported,
                      eye_height=effective_eye)
        return True

    low_camera_candidates = []
    report['fallback_tested'] = 0
    steep_hits = 0
    for dx,dy in nearby_offsets(radius, spacing):
        report['tested']+=1
        hit, point, normal, *_ = scene.ray_cast(graph, (hint[0]+dx,hint[1]+dy,top), (0,0,-1), distance=distance)
        if not hit:
            continue
        if normal.z < .65:
            steep_hits += 1
            continue
        if baseline_z is not None and abs(point.z-baseline_z)>eye*.5:continue
        effective_eye=hint[2]-point.z if reference is not None else eye
        shift=math.hypot(dx,dy)
        if effective_eye<eye*.5:
            if effective_eye>0:
                low_camera_candidates.append((point,shift,effective_eye))
            continue
        if top-point.z>=eye*.2 and check_candidate(point,shift,effective_eye):
            return point,report

    # The reconstructed floor can be close to the saved camera. Keep its XY
    # as the search center and verify the configured eye height on that floor.
    for point,shift,saved_eye_height in low_camera_candidates:
        report['fallback_tested']+=1
        if check_candidate(point,shift,eye):
            # Road dimensions can only be calibrated from an accepted Atlas Z.
            report.update(reference_source='atlas_camera_xy',atlas_eye_height=saved_eye_height)
            return point,report

    report['steep_hits'] = steep_hits
    if reference is not None and baseline_z is not None and steep_hits == report['tested']:
        # Every local ray hit a steep face first. Its height is not a reliable
        # floor anchor. Look nearby and below it with the same slope checks.
        recovery_radius = 3 * eye
        bottom = max(top - distance, baseline_z - 3 * eye)
        probe_spacing = max(spacing, recovery_radius / 24)
        report.update(steep_recovery_radius=recovery_radius, steep_recovery_min_z=bottom,
                      steep_recovery_tested=0, steep_recovery_floors=0)
        for dx, dy in nearby_offsets(recovery_radius, probe_spacing):
            report['steep_recovery_tested'] += 1
            point = floor_below_steep_surfaces(scene, graph, hint[0]+dx, hint[1]+dy, top, bottom, eye * 1e-4)
            if point is None:
                continue
            report['steep_recovery_floors'] += 1
            if check_candidate(point, math.hypot(dx,dy), eye):
                report.update(reference_source='atlas_camera_xy', recovery='below_or_around_steep_surface')
                return point,report
    report['error_code']='road_start_floor_missing'
    return None,report


def project_views(scene, graph, request, votes):
    observations = []
    step = request["step"]
    scale=request.get('dimension_scale',1.)
    for view in request["views"]:
        pose = Matrix(view["matrix_world"])
        origin = pose.translation
        image = bpy.data.images.load(view["mask"], check_existing=False)
        width, height = image.size
        rgba = np.empty(width * height * 4, dtype=np.float32)
        image.pixels.foreach_get(rgba)
        mask = rgba.reshape(height, width, 4)[::-1, :, 0] > 0.5
        bpy.data.images.remove(image)
        half_width = 18 / view["lens_mm"]
        half_height = half_width * height / width

        def project(x, y):
            direction = pose.to_3x3() @ Vector(((2 * x - 1) * half_width, (1 - 2 * y) * half_height, -1))
            hit, point, normal, *_ = scene.ray_cast(graph, origin, direction.normalized(), distance=18*scale)
            if hit and normal.z >= 0.65 and point.z <= origin.z - request["eye"] * 0.35:
                return point
            return None

        rows, cols = np.where(mask[::4, ::4])
        projected_samples = 0
        for row, col in zip(rows, cols):
            point = project((col * 4 + 0.5) / width, (row * 4 + 0.5) / height)
            if point is not None:
                cell = (round(point.x / step), round(point.y / step))
                votes[cell].append(point.z)
                projected_samples += 1
        print(f"{view['id']}: mask samples={rows.size}, floor hits={projected_samples}", flush=True)

        rows, cols = np.where(mask[::3, ::3])
        xs, ys = (cols * 3 + 0.5) / width, (rows * 3 + 0.5) / height
        for passage in view["passages"]:
            x, y = (value / 1000 for value in passage["point"])
            projected = None
            if xs.size:
                distances = (xs - x) ** 2 + (ys - y) ** 2
                for index in np.argsort(distances)[:18]:
                    if distances[index] > 0.08 ** 2:
                        break
                    projected = project(xs[index], ys[index])
                    if projected is not None:
                        break
            observations.append({**passage, "view": view["id"], "camera": list(origin),
                                 "position": list(projected) if projected is not None else None})
    return observations


def sample_start_floor(scene, graph, votes, origin, step, eye, scale):
    """Sample only the local surface at the already verified start height."""
    radius = eye * 1.25
    tolerance = 0.18 * scale
    span = math.ceil(radius / step)
    i0, j0 = round(origin.x / step), round(origin.y / step)
    for i in range(i0 - span, i0 + span + 1):
        for j in range(j0 - span, j0 + span + 1):
            if (i, j) in votes or math.hypot(i * step - origin.x, j * step - origin.y) > radius:
                continue
            point = hit_floor(scene, graph, i * step, j * step, origin.z, eye + tolerance)
            if point is not None and abs(point.z - (origin.z - eye)) <= tolerance:
                votes[i, j].append(point.z)


def build_grid(scene, graph, votes, step, eye,scale=1.):
    cells = {}
    for (i, j), heights in votes.items():
        z = float(np.median(heights))
        point = hit_floor(scene, graph, i * step, j * step, z + 0.14*scale, 0.28*scale)
        if point is None:
            continue
        head_hit, *_ = scene.ray_cast(graph, point + Vector((0, 0, 0.05*scale)), (0, 0, 1), distance=eye + 0.1*scale)
        if not head_hit:
            cells[i, j] = point.z

    def connected(a, b):
        start = Vector((a[0] * step, a[1] * step, cells[a]))
        end = Vector((b[0] * step, b[1] * step, cells[b]))
        if abs(start.z - end.z) > step * 0.7:
            return False
        middle = start.lerp(end, 0.5)
        if hit_floor(scene, graph, middle.x, middle.y, middle.z + 0.14*scale, 0.28*scale) is None:
            return False
        delta = end - start
        for height in (0.2*scale, eye):
            blocked, *_ = scene.ray_cast(graph, start + Vector((0, 0, height)), delta.normalized(), distance=delta.length)
            if blocked:
                return False
        return True

    links = [[list(a), list(b)] for a in sorted(cells) for b in ((a[0] + 1, a[1]), (a[0], a[1] + 1))
             if b in cells and connected(a, b)]
    return [[i, j, z] for (i, j), z in sorted(cells.items())], links


def main(request_path, result_path):
    request = json.loads(Path(request_path).read_text(encoding="utf-8"))
    bpy.ops.wm.open_mainfile(filepath=request["source"])
    scene = bpy.context.scene
    graph = bpy.context.evaluated_depsgraph_get()
    if request["mode"] == "seed":
        if request.get('auto_start'):
            point,diagnostics=automatic_seed(scene,graph,request)
            (Path(result_path).parent/'seed_diagnostics.json').write_text(json.dumps(diagnostics),encoding='utf-8')
        else:
            point = seed_floor(scene, graph, request["start"], request["eye"])
            diagnostics={'method':'explicit-start','requested_start':request['start']}
        if point is None:
            raise ValueError("Starting position has no walkable floor underneath. Supply --start X Y Z.")
        result = {"floor": list(point), "eye": [point.x, point.y, point.z + diagnostics.get('eye_height',request['eye'])],
                  'seed_diagnostics':diagnostics}
    else:
        scale=request.get('dimension_scale',1.)
        step, eye = request["step"], request["eye"]
        votes = defaultdict(list, {(i, j): [z] for i, j, z in request["previous"]})
        floor_seed = request.get("local_floor_seed")
        if floor_seed is not None:
            origin = Vector(floor_seed) + Vector((0, 0, eye))
            sample_start_floor(scene, graph, votes, origin, step, eye, scale)
            observations = []
        else:
            observations = project_views(scene, graph, request, votes)
            if not request["previous"] and votes:
                # The road directly below the starting camera is outside its forward views.
                origin = Matrix(request["views"][0]["matrix_world"]).translation
                sample_start_floor(scene, graph, votes, origin, step, eye, scale)
        cells, links = build_grid(scene, graph, votes, step, eye, scale)
        print(f"Floor grid: candidate cells={len(votes)}, walkable cells={len(cells)}, links={len(links)}", flush=True)
        result = {"cells": cells, "links": links, "passages": observations}
    temporary=Path(result_path).with_suffix('.json.tmp')
    temporary.write_text(json.dumps(result, ensure_ascii=False,allow_nan=False), encoding="utf-8")
    temporary.replace(result_path)


if __name__ == '__main__':
    main(*map(Path, sys.argv[sys.argv.index("--") + 1:]))
