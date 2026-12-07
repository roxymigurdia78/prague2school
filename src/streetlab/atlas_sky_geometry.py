"""Identify coarse overhead sheets above supported surfaces in Atlas street meshes."""
import hashlib
import json
from pathlib import Path

import numpy as np

from streetlab.atlas_cameras import rotate
from streetlab.world_reference import canonical_pose


def overhead_candidates(points, triangles, floor_cutoff, height_span):
    """Look for coarse faces above the nearby finely reconstructed envelope."""
    faces = points[triangles]
    edge = np.max(np.linalg.norm(faces - np.roll(faces, 1, axis=1), axis=2), axis=1)
    lower = faces[:, :, 2].min(axis=1)
    fine = edge < height_span * .0105
    coarse = (edge > height_span * .017) & (lower >= floor_cutoff)
    candidates = np.flatnonzero(coarse)
    if len(candidates) == 0 or fine.sum() < .10 * len(triangles):
        return candidates[:0]
    cell = height_span * .041
    center = faces.mean(axis=1)
    xy = ((center[:, :2] - center[:, :2].min(axis=0)) / cell).astype(np.int32)
    shape = xy.max(axis=0) + 1
    if np.prod(shape, dtype=np.int64) > 2_000_000:
        return candidates[:0]
    upper = np.full(shape, -np.inf, dtype=np.float32)
    np.maximum.at(upper, tuple(xy[fine].T), faces[fine, :, 2].max(axis=1))
    local = np.full(len(candidates), -np.inf, dtype=np.float32)
    x, y = xy[candidates].T
    padded = np.pad(upper, 2, constant_values=-np.inf)
    for dx in range(5):
        for dy in range(5):
            np.maximum(local, padded[x + dx, y + dy], out=local)
    limit = np.maximum(local, floor_cutoff + height_span * .073) + height_span * .05
    return candidates[lower[candidates] > limit]


def observed_surfaces(points, observations):
    """Protect geometry aligned with original photographed roofs or facades."""
    centers = points[:, [0, 2, 1]].copy()
    centers[:, 2] *= -1  # Blender Z-up to Atlas Y-up.
    protected = np.zeros(len(centers), dtype=bool)
    for camera, depth, foreground in observations:
        position, quaternion = canonical_pose(camera)
        rotation = np.column_stack([rotate(quaternion, axis) for axis in np.eye(3)])
        local = (centers - position) @ rotation
        z = -local[:, 2]
        intr = camera['intrinsics']
        denom = np.maximum(z, .001)
        u = intr['fx'] * local[:, 0] / denom + intr['cx']
        v = intr['cy'] - intr['fy'] * local[:, 1] / denom
        h, w = depth.shape
        indices = np.flatnonzero((z > 0) & (u >= 4) & (u < w - 4) & (v >= 4) & (v < h - 4))
        x, y = u[indices].astype(int), v[indices].astype(int)
        measured = depth[y, x]
        valid = foreground[y, x] & np.isfinite(measured) & (measured > 0)
        protected[indices] |= valid & (np.abs(z[indices] - measured) <= measured * .08)
    return protected


def atlas_street_evidence(source):
    """Find the RGBD archive belonging to an original or identical staged GLB."""
    source = Path(source).resolve()
    directory = source.parent
    link = directory / 'atlas_capture_source.json'
    if link.is_file():
        try:
            record = json.loads(link.read_text(encoding='utf-8'))
            original = Path(record['source']).resolve()
            for candidate in (source, original):
                with candidate.open('rb') as stream:
                    if hashlib.file_digest(stream, 'sha256').hexdigest() != record['sha256']:
                        return None
            directory = original.parent
        except (OSError, ValueError, KeyError, TypeError):
            return None
    # A mesh-only export contains the same splat but has its own GLB bytes.
    # Verify that relationship before using depth from the original capture.
    if directory.parent.name == 'mesh_exports':
        original_directory = directory.parent.parent
        try:
            exported = json.loads((directory / 'world.json').read_text(encoding='utf-8'))
            original = json.loads((original_directory / 'world.json').read_text(encoding='utf-8'))
            splat = original.get('splat')
            if not splat or exported.get('splat') != splat:
                return None
            directory = original_directory
        except (OSError, ValueError, AttributeError):
            return None
    capture = directory / 'sky_depth'
    if not (capture / 'capture.json').is_file() or not (directory / 'world.json').is_file():
        return None
    try:
        world = json.loads((directory / 'world.json').read_text(encoding='utf-8'))
        if world.get('provider') == 'atlas' and world.get('config', {}).get('capture_layout') == 'street':
            return directory
    except (OSError, ValueError, AttributeError):
        return None
    return None


def stage_atlas_capture(source, target, digest):
    """Carry the camera and a checked reference to the original depth archive."""
    from streetlab.atlas_client import read, save
    from streetlab.world_reference import reference_camera

    source, target = Path(source).resolve(), Path(target).resolve()
    archive = atlas_street_evidence(source)
    if archive is None:
        return
    original = source
    previous = source.parent / 'atlas_capture_source.json'
    if previous.is_file():
        try:
            original = Path(read(previous)['source']).resolve()
        except (OSError, ValueError, TypeError, KeyError):
            return
    camera = reference_camera(source)
    if camera is not None:
        save(target.with_suffix('.view.json'), {'schema': 'prague/world-view/v1',
             'camera': camera, 'source_modified': False})
    save(target.parent / 'atlas_capture_source.json', {'source': str(original), 'sha256': digest})


def load_capture_depth(path, shape):
    import bpy

    image = bpy.data.images.load(str(path.resolve()), check_existing=False)
    try:
        if tuple(image.size) != tuple(reversed(shape)):
            return None
        image.colorspace_settings.name = 'Non-Color'
        values = np.empty(np.prod(shape) * image.channels, dtype=np.float32)
        image.pixels.foreach_get(values)
        return values.reshape((*shape, image.channels))[::-1, :, 0].copy()
    finally:
        bpy.data.images.remove(image)


def roof_observations(source):
    """Use locally archived Atlas images and masks, with no API requests."""
    from streetlab.sky_semantics import load_foreground, load_sky, semantic_regions

    directory = atlas_street_evidence(source)
    if directory is None:
        return []
    capture = directory / 'sky_depth'
    record = json.loads((capture / 'capture.json').read_text(encoding='utf-8'))
    observations = []
    roofs = 0
    for index, (stage, number) in enumerate(record['sources']):
        camera = record['original_frames'][index]['camera']
        if stage not in {'pose', 'roofs'}:
            _, rotation = canonical_pose(camera)
            if rotate(rotation, [0, 0, -1])[1] < .15:
                continue
        intr = camera['intrinsics']
        shape = intr['height'], intr['width']
        view = f'depth_{index:03d}'
        sky, solid = load_sky(capture, view, shape), load_foreground(capture, view, shape)
        original = directory / f'{stage}_assets/frames_{number}_depth_depthAsset.exr'
        if sky is None or solid is None or not original.is_file():
            continue
        _, solid = semantic_regions(sky, margin=4, foreground=solid)
        depth = load_capture_depth(original, shape)
        if depth is None or np.count_nonzero(solid & np.isfinite(depth) & (depth > 0)) < depth.size * .03:
            continue
        observations.append((camera, depth, solid))
        roofs += stage == 'roofs'
    return observations if roofs >= 2 else []


def archived_sky_observations(source):
    """Read a bounded mix of original roof, walking and initial captures."""
    from streetlab.sky_semantics import load_foreground, load_sky, semantic_regions

    directory = atlas_street_evidence(source)
    if directory is None:
        return []
    capture = directory / 'sky_depth'
    record = json.loads((capture / 'capture.json').read_text(encoding='utf-8'))
    sources = record['sources']
    roof_and_seed = [i for i, (stage, _) in enumerate(sources) if stage in {'roofs', 'pose'}]
    others = [i for i, (stage, _) in enumerate(sources) if stage not in {'roofs', 'pose'}]
    selected = roof_and_seed[:12]
    count = min(len(others), 24 - len(selected))
    selected.extend(others[i] for i in np.linspace(0, len(others) - 1, count, dtype=int))
    observations = []
    for index in selected:
        stage, number = sources[index]
        try:
            camera = record['original_frames'][index]['camera']
            intr = camera['intrinsics']
            shape = intr['height'], intr['width']
            view = f'depth_{index:03d}'
            sky = load_sky(capture, view, shape)
            foreground = load_foreground(capture, view, shape)
            path = directory / f'{stage}_assets/frames_{number}_depth_depthAsset.exr'
            if sky is None or foreground is None or not path.is_file():
                continue
            depth = load_capture_depth(path, shape)
            if depth is None or foreground.mean() < .01 or sky.mean() > .85:
                continue
            origin, quaternion = canonical_pose(camera)
            rotation = np.column_stack([rotate(quaternion, axis) for axis in np.eye(3)])
            sky_core, solid_core = semantic_regions(sky & ~foreground, margin=4, foreground=foreground)
            depth[~foreground | ~np.isfinite(depth) | (depth <= 0)] = 0
            observations.append((origin, rotation, intr, sky_core, solid_core, depth))
        except (OSError, ValueError, RuntimeError, KeyError, IndexError, TypeError):
            continue  # An unavailable capture contributes neither support nor contradiction.
    return observations


def archive_votes(samples, observation, height_span):
    """Classify projected samples as empty space, with surface support as a veto."""
    origin, rotation, intr, sky, solid, depth = observation
    local = (samples - origin) @ rotation
    z = -local[:, 2]
    denominator = np.maximum(z, .001)
    u = intr['fx'] * local[:, 0] / denominator + intr['cx']
    v = intr['cy'] - intr['fy'] * local[:, 1] / denominator
    h, w = depth.shape
    inside = np.flatnonzero((z > .001) & (u >= 4) & (u < w - 4) & (v >= 4) & (v < h - 4))
    x, y = u[inside].astype(int), v[inside].astype(int)
    measured = depth[y, x]
    difference = measured - z[inside]
    empty = np.zeros(len(samples), dtype=bool)
    surface = empty.copy()
    # A point well in front of observed solid depth occupies empty space.
    # Behind a solid surface the image provides no reliable classification.
    empty[inside] = sky[y, x] | (solid[y, x] & (measured > 0)
                               & (difference > np.maximum(measured * .18, height_span * .065)))
    surface[inside] = (measured > 0) & (np.abs(difference) <= np.maximum(measured * .10, height_span * .02))
    return empty, surface


def select_archived_free_space(points, triangles, removed, minimum_z, height_span,
                               observations, protected=()):
    """Remove residual upper faces only with independent, calibrated observations."""
    empty = np.empty(0, dtype=np.int32)
    report = {'views': len(observations), 'removed_faces': 0}
    if len(observations) < 2 or not np.isfinite(height_span) or height_span <= 0:
        return empty, report
    origins = np.asarray([row[0] for row in observations])
    separated = np.linalg.norm(origins[:, None] - origins[None, :], axis=2) >= height_span * .035
    if not separated.any():
        return empty, report
    candidates = np.flatnonzero(~removed & (points[triangles, 2].min(axis=1) >= minimum_z))
    if protected:
        candidates = candidates[~np.isin(candidates, list(protected))]
    selected = []
    weights = np.asarray([[1, 0, 0], [0, 1, 0], [0, 0, 1], [.5, .5, 0],
                          [0, .5, .5], [.5, 0, .5], [1/3, 1/3, 1/3]])
    for start in range(0, len(candidates), 16384):
        ids = candidates[start:start + 16384]
        corners = points[triangles[ids]][:, :, [0, 2, 1]].copy()
        corners[:, :, 2] *= -1  # Blender Z-up to Atlas Y-up.
        samples = (weights @ corners).reshape(-1, 3)
        votes = []
        veto = np.zeros(len(ids), dtype=bool)
        for observation in observations:
            positive, surface = archive_votes(samples, observation, height_span)
            votes.append(positive.reshape(-1, len(weights)).all(axis=1))
            veto |= surface.reshape(-1, len(weights)).any(axis=1)
        votes = np.asarray(votes)
        corroborated = np.zeros(len(ids), dtype=bool)
        for i, row in enumerate(votes):
            corroborated |= row & votes[separated[i]].any(axis=0)
        selected.append(ids[corroborated & ~veto])
    faces = np.concatenate(selected) if selected else empty
    if len(faces) > max(1, len(triangles) * .02):
        report['withheld_faces'] = len(faces)
        return empty, report
    report['removed_faces'] = len(faces)
    return faces, report


def select_overhead(points, triangles, floor_cutoff, height_span, observations):
    if not observations or not np.isfinite(height_span) or height_span <= 0:
        return np.empty(0, dtype=np.int32)
    candidates = overhead_candidates(points, triangles, floor_cutoff, height_span)
    if not len(candidates) or len(candidates) > len(triangles) * .08:
        return candidates[:0]
    centers = points[triangles[candidates]].mean(axis=1)
    cut = candidates[~observed_surfaces(centers, observations)]
    if len(cut) < len(triangles) * .001:
        return cut

    # A cut through a sheet can leave small sheets floating above the street.
    # Only consider fragments connected to the new cut and keep any fragment
    # that has independent support in the original building images.
    from streetlab.sky_cleanup import mesh_components
    kept = np.ones(len(triangles), dtype=bool)
    kept[cut] = False
    cut_vertices = np.zeros(len(points), dtype=bool)
    cut_vertices[triangles[cut]] = True
    for component in mesh_components(points, triangles, kept):
        if len(component) > len(triangles) * .01:
            continue
        vertices = triangles[component]
        if (not cut_vertices[vertices].any()
                or points[vertices, 2].min() <= floor_cutoff + height_span * .15):
            continue
        if not observed_surfaces(points[vertices].mean(axis=1), observations).any():
            kept[component] = False
    candidate = np.flatnonzero(~kept)
    return candidate if len(candidate) <= len(triangles) * .08 else cut


def captured_surface_points(observations):
    """Unproject confirmed structure into the same Z-up frame as the GLB."""
    surfaces = []
    for camera, depth, foreground in observations:
        pos, quat = canonical_pose(camera)
        intr = camera['intrinsics']
        sub_depth = depth[::4, ::4]
        y, x = np.nonzero(foreground[::4, ::4] & np.isfinite(sub_depth) & (sub_depth > 0))
        z = sub_depth[y, x]
        local = np.column_stack(((4*x-intr['cx'])*z/intr['fx'], (intr['cy']-4*y)*z/intr['fy'], -z))
        rotation = np.column_stack([rotate(quat, axis) for axis in np.eye(3)])
        points = (local @ rotation.T + pos)[:, [0, 2, 1]]
        points[:, 1] *= -1
        surfaces.append(points)
    return np.concatenate(surfaces, axis=0)


def select_roof_extensions(points, triangles, removed, floor_cutoff, height_span, observations,
                           *, minimum_z=None):
    """Clear the coarse fringe above or well away from a captured surface."""
    from mathutils.kdtree import KDTree

    low = floor_cutoff - height_span * .13 if minimum_z is None else minimum_z
    above = np.flatnonzero(~removed & (points[triangles, 2].min(axis=1) >= low))
    faces = points[triangles[above]]
    edges = np.linalg.norm(faces - np.roll(faces, 1, axis=1), axis=2).max(axis=1)
    coarse = edges >= height_span * .015
    candidates, faces, edges = above[coarse], faces[coarse], edges[coarse]
    if not len(candidates):
        return candidates
    centers = faces.mean(axis=1)
    cloud = captured_surface_points(observations)
    if not len(cloud):
        return candidates[:0]
    # Only sample within the mesh's horizontal neighborhood. A bad far-depth
    # pixel must not make the local envelope grid unbounded.
    cell = height_span * .041
    scene_low = points[:, :2].min(axis=0) - cell * 3
    scene_high = points[:, :2].max(axis=0) + cell * 3
    cloud = cloud[((cloud[:, :2] >= scene_low) & (cloud[:, :2] <= scene_high)).all(axis=1)]
    shape = np.ceil((scene_high - scene_low) / cell).astype(np.int32) + 1
    if not len(cloud) or np.prod(shape, dtype=np.int64) > 2_000_000:
        return candidates[:0]
    top = np.full(shape, -np.inf, dtype=np.float32)
    np.maximum.at(top, tuple(((cloud[:, :2]-scene_low)/cell).astype(np.int32).T), cloud[:, 2])
    x, y = ((centers[:, :2]-scene_low)/cell).astype(np.int32).T
    bound = np.full(len(candidates), -np.inf, dtype=np.float32)
    for dx in range(-2, 3):
        for dy in range(-2, 3):
            np.maximum(bound, top[x+dx, y+dy], out=bound)
    lower = faces[:, :, 2].min(axis=1)
    crest = np.isfinite(bound) & (lower > bound + height_span * .04)
    tree = KDTree(len(cloud))
    for i, point in enumerate(cloud):
        tree.insert(point, i)
    tree.balance()
    distance = np.fromiter((tree.find(p)[2] for p in centers), dtype=np.float32, count=len(centers))
    # Never cut near a measured roof. The half-edge allowance also protects
    # triangles whose centroid is far away but whose boundary touches one.
    separated = distance > height_span * .065 + edges * .5
    # Sparse roof captures leave gaps on the facades, especially at the far
    # end of the street. Distance alone cannot identify sky below a roof.
    isolated = (distance > height_span * .13 + edges * .5) & (lower >= bound - height_span * .15)
    cut = separated & (crest | isolated) & ~observed_surfaces(centers, observations)
    selected = candidates[cut]
    return selected if len(selected) <= len(triangles) * .04 else selected[:0]


def select_reference_sky(source, points, triangles, removed, minimum_z, observations):
    """Recover sky between roofs by using the original, calibrated reference image."""
    from streetlab.sky_semantics import load_foreground, load_sky, semantic_regions

    empty = np.empty(0, dtype=np.int32)
    archive = atlas_street_evidence(source)
    if archive is None or not observations:
        return empty
    capture = archive / 'sky_depth'
    record = json.loads((capture / 'capture.json').read_text(encoding='utf-8'))
    if not record['sources'] or record['sources'][0] != ['pose', 0]:
        return empty
    camera = record['original_frames'][0]['camera']
    intr = camera['intrinsics']
    h, w = intr['height'], intr['width']
    sky = load_sky(capture, 'depth_000', (h, w))
    foreground = load_foreground(capture, 'depth_000', (h, w))
    if sky is None or foreground is None or not .005 <= sky.mean() <= .85:
        return empty
    sky, _ = semantic_regions(sky & ~foreground, margin=2)
    candidates = np.flatnonzero(~removed & (points[triangles, 2].min(axis=1) >= minimum_z))
    if not len(candidates):
        return empty
    vertices, reverse = np.unique(triangles[candidates], return_inverse=True)
    corners = reverse.reshape(-1, 3)
    coordinates = points[vertices].copy()
    samples = np.concatenate((coordinates, coordinates[corners].mean(axis=1)))
    origin, quaternion = canonical_pose(camera)
    rotation = np.column_stack([rotate(quaternion, axis) for axis in np.eye(3)])
    atlas = samples[:, [0, 2, 1]]
    atlas[:, 2] *= -1
    local = (atlas - origin) @ rotation
    z = -local[:, 2]
    positive_z = np.maximum(z, .01)
    x = intr['fx'] * local[:, 0] / positive_z + intr['cx']
    y = intr['cy'] - intr['fy'] * local[:, 1] / positive_z
    in_frame = (z > .01) & (x >= 2) & (x < w - 2) & (y >= 2) & (y < h - 2)
    sky_hits = np.zeros(len(samples), dtype=bool)
    sky_hits[in_frame] = sky[y[in_frame].astype(int), x[in_frame].astype(int)]
    sky_faces = sky_hits[len(vertices):] & sky_hits[corners].all(axis=1)
    # If a second capture actually measured the surface as part of the town,
    # preserve the triangle even when its first projection indicates sky.
    eligible = candidates[sky_faces]
    if len(eligible) > len(triangles) * .01:
        return empty
    checks = points[triangles[eligible]]
    measured = observed_surfaces(np.concatenate((checks, checks.mean(axis=1, keepdims=True)), axis=1)
                                 .reshape(-1, 3), observations)
    return eligible[~measured.reshape(-1, 4).any(axis=1)]


def peel_airborne_fragments(points, triangles, removed, floor_cutoff, height_span,
                            observations, positions, protected=(), *, minimum_z=None):
    """Remove detached fragments on open sky rays and repeat until no layer moves."""
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    from mathutils.kdtree import KDTree
    from streetlab.sky_cleanup import mesh_components

    empty = np.empty(0, dtype=np.int32)
    if not observations or not positions or height_span <= 0 or not np.isfinite(height_span):
        return empty, []
    cloud = captured_surface_points(observations)
    if not len(cloud):
        return empty, []
    surface_tree = KDTree(len(cloud))
    for i, point in enumerate(cloud):
        surface_tree.insert(point, i)
    surface_tree.balance()
    protection = set(protected)
    floor = floor_cutoff - height_span * .09 if minimum_z is None else minimum_z
    remaining = ~removed
    groups = []
    candidates = np.zeros(len(triangles), dtype=bool)
    for group in mesh_components(points, triangles, remaining, precision=max(height_span * 1e-5, 1e-6)):
        if len(group) > 2000 or not protection.isdisjoint(group):
            continue
        corners = points[triangles[group]]
        bounds = corners.reshape(-1, 3)
        if bounds[:, 2].min() < floor or np.ptp(bounds, axis=0).max() > height_span * .16:
            continue
        if any(surface_tree.find(point)[2] <= height_span * .10 for point in bounds):
            continue
        centers = corners.mean(axis=1)
        if observed_surfaces(centers, observations).any():
            continue
        groups.append(group)
        candidates[group] = True
    if not groups or candidates.sum() > len(triangles) * .01:
        return empty, []

    vertices = points.tolist()
    structure = BVHTree.FromPolygons(vertices, triangles[remaining & ~candidates].tolist(), all_triangles=True)
    origins = [Vector(position) for position in positions]
    open_rays = []
    for group in groups:
        rows = group[np.linspace(0, len(group) - 1, min(48, len(group)), dtype=int)]
        corners = points[triangles[rows]]
        centers = corners.mean(axis=1)
        # A tiny facet can be hidden at its centre but visible at one corner.
        samples = (np.concatenate((centers, (.75 * corners + .25 * centers[:, None]).reshape(-1, 3)))
                   if len(group) <= 32 else centers)
        rays = []
        for origin in origins:
            for sample in samples:
                direction = (Vector(sample) - origin).normalized()
                if direction.z >= .15 and structure.ray_cast(origin, direction)[2] is None:
                    rays.append((origin, direction))
        open_rays.append(rays)

    # The large structure tree stays fixed. Rebuild only the small tree for the
    # changing fragment layers, so each pass sees through the last removal.
    labels = np.full(len(triangles), -1, dtype=np.int32)
    for i, group in enumerate(groups):
        labels[group] = i
    active = np.flatnonzero(candidates)
    rounds = []
    while len(active):
        front = BVHTree.FromPolygons(vertices, triangles[active].tolist(), all_triangles=True)
        hit_groups = set()
        for i, rays in enumerate(open_rays):
            if rays is None:
                continue
            for origin, direction in rays:
                hit = front.ray_cast(origin, direction)[2]
                if hit is not None and labels[active[hit]] == i:
                    hit_groups.add(i)
                    break
        if not hit_groups:
            break
        count = sum(len(groups[i]) for i in hit_groups)
        rounds.append({'components': len(hit_groups), 'faces': count})
        for i in hit_groups:
            open_rays[i] = None
        active = active[~np.isin(labels[active], list(hit_groups))]
    candidates[active] = False
    return np.flatnonzero(candidates), rounds
