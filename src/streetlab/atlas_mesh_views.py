"""Restrict Atlas mesh-render frusta to the captured street and rooftops."""
from pathlib import Path

import numpy as np
from scipy import ndimage

from streetlab.atlas_cameras import multiply, normalize, rotate
from streetlab.atlas_client import read, save
from streetlab.atlas_walk import export_cameras, pose
from streetlab.sky_semantics import load_foreground, load_sky

MASK_PLAN_REVISION = 2


def crop_frame(frame, bounds):
    """Keep the world rays of a rectangular image crop at the original pose."""
    x0, y0, x1, y1 = bounds
    camera = frame['camera']
    intr = camera['intrinsics']
    return {'camera': {**camera, 'intrinsics': {**intr, 'width': x1 - x0, 'height': y1 - y0,
            'cx': intr['cx'] - x0, 'cy': intr['cy'] - y0}}}


def foreground_windows(sky, principal, *, factors=(.9, .8, .7, .6, .5, .4)):
    """Choose overlapping 16:9 windows without confirmed sky or off-image rays."""
    height, width = sky.shape
    if not sky.any():
        return [(0, 0, width, height)]
    integral = np.pad(sky.cumsum(axis=0, dtype=np.int32).cumsum(axis=1, dtype=np.int32),
                      ((1, 0), (1, 0)))
    # All windows are integer multiples of the camera's 16:9 grid. Keep the
    # optical center inside the sub-image unless the camera will be re-aimed.
    candidates = []
    for factor in factors:
        units = int(width / 16 * factor)
        w, h = 16 * units, 9 * units
        for x in np.linspace(0, width - w, 9, dtype=int).tolist():
            for y in np.linspace(0, height - h, 13, dtype=int).tolist():
                if principal is not None and not (
                        x + 4 <= principal[0] < x + w - 4 and y + 4 <= principal[1] < y + h - 4):
                    continue
                if integral[y+h, x+w] - integral[y, x+w] - integral[y+h, x] + integral[y, x] == 0:
                    candidates.append((x, y, x+w, y+h))
    coverage = np.zeros(((height + 15) // 16, (width + 15) // 16), dtype=bool)
    windows = []

    def gain(bounds):
        x0, y0, x1, y1 = (v // 16 for v in bounds)
        return np.count_nonzero(~coverage[y0:y1, x0:x1])

    while candidates and len(windows) < 3:
        best = max(candidates, key=gain)
        if gain(best) < coverage.size * .025:
            break
        windows.append(best)
        candidates.remove(best)
        x0, y0, x1, y1 = (v // 16 for v in best)
        coverage[y0:y1, x0:x1] = True
    return windows


def reaimed_crop(frame, bounds):
    """Aim into an off-center crop and check that its whole frustum fits."""
    x0, y0, x1, y1 = bounds
    width, height = x1 - x0, y1 - y0
    intr = frame['camera']['intrinsics']
    fx, fy, cx, cy = (intr[key] for key in ('fx', 'fy', 'cx', 'cy'))
    ray_x = ((x0 + x1) / 2 - cx) / fx
    ray_y = (cy - (y0 + y1) / 2) / fy
    turn = normalize([ray_y, -ray_x, 0, 1 + (1 + ray_x**2 + ray_y**2)**.5])
    for zoom in (1., 1.25, 1.5, 2.):
        corners = [rotate(turn, [x * width / (2 * fx * zoom), y * height / (2 * fy * zoom), -1])
                   for x in (-1, 1) for y in (-1, 1)]
        if not all(z < 0 and x0 + 1 <= cx - fx * x / z <= x1 - 1
                   and y0 + 1 <= cy + fy * y / z <= y1 - 1 for x, y, z in corners):
            continue
        position, orientation = pose(frame)
        return {'camera': {'intrinsics': {**intr, 'width': width, 'height': height,
                    'cx': width / 2, 'cy': height / 2, 'fx': fx * zoom, 'fy': fy * zoom},
                'extrinsics': {'position': list(position), 'coordinateSystem': 'rub',
                               'quaternion': normalize(multiply(orientation, turn))}}}
    return None


def source_detail_crops(frame):
    intr = frame['camera']['intrinsics']
    width, height = intr['width'], intr['height']
    units = int(width / 16 * .65)
    w, h = 16 * units, 9 * units
    return [crop_frame(frame, (x, y, x+w, y+h))
            for x in (0, width-w) for y in (0, height-h)
            if x+4 <= intr['cx'] < x+w-4 and y+4 <= intr['cy'] < y+h-4]


def route_detail_indices(frames):
    """Pick the middle and far end of the issued, forward-facing eye-level views."""
    origin, orientation = pose(frames[0])
    forward = np.asarray(rotate(orientation, (0, 0, -1)))
    forward[1] = 0
    length = np.linalg.norm(forward)
    if length < .5:
        return []
    forward /= length
    candidates = []
    for index, frame in enumerate(frames[1:], 1):
        position, orientation = pose(frame)
        offset = np.asarray(position) - origin
        advance = float(offset @ forward)
        heading = np.asarray(rotate(orientation, (0, 0, -1)))
        alignment = float(heading @ forward)
        if advance > 1e-5 and abs(offset[1]) <= .12 * advance and alignment > .65 and abs(heading[1]) < .35:
            candidates.append((advance, alignment, index))
    if not candidates:
        return []
    far = max(advance for advance, _, _ in candidates)
    middle = [row for row in candidates if .3 * far <= row[0] <= .75 * far]
    outer = [row for row in candidates if row[0] > .75 * far]
    result = []
    if middle:
        result.append(min(middle, key=lambda row: (abs(row[0] - .55 * far), -row[1]))[2])
    result.append(min(outer, key=lambda row: (abs(row[0] - .9 * far), -row[1]))[2])
    return result


def add_route_detail_cameras(result, frames, indices, masks):
    """Render bounded details from the same SPZ at existing walking positions."""
    for index in indices:
        frame = frames[index]
        intr = frame['camera']['intrinsics']
        width, height = intr['width'], intr['height']
        if width * 9 != height * 16:
            continue
        sky, foreground = masks.get(index, (None, None))
        crop_mask = sky.copy() if sky is not None else np.zeros((height, width), dtype=bool)
        crop_mask[:height//4] = True
        added = []
        for bounds in foreground_windows(crop_mask, None, factors=(.62, .55, .45)):
            x0, y0, x1, y1 = bounds
            if foreground is not None and not foreground[y0:y1, x0:x1].any():
                continue
            detail = reaimed_crop(frame, bounds)
            if detail is not None:
                camera = export_cameras([detail])[0]
                if camera not in result['cameras'] and len(result['cameras']) < 512:
                    result['cameras'].append(camera)
                    added.append(list(bounds))
            if len(added) == 2 or len(result['cameras']) == 512:
                break
        if added:
            result['route_detail_views'].append({'frame_index': index, 'windows': added})


def plan(directory, frames, *, source_details, use_sky_masks=True, output_directory=None):
    """Use exactly the capture masks paired with the reconstruction frames."""
    directory = Path(directory)
    plan_file = (Path(output_directory) if output_directory is not None else directory) / 'mesh_sky_views.json'
    if plan_file.is_file():
        saved_plan = read(plan_file)
        if saved_plan.get('mask_plan_revision') == MASK_PLAN_REVISION:
            return saved_plan
    capture = directory / 'sky_depth'
    record = read(capture / 'capture.json') if use_sky_masks and (capture / 'capture.json').is_file() else {}
    source_rows = record.get('sources', [])
    selected = []
    unmasked = []
    evidence = []
    masks = {}
    route_indices = route_detail_indices(frames) if source_details and frames else []
    if record.get('frames') == frames and len(source_rows) == len(frames):
        for index, (frame, (stage, number)) in enumerate(zip(frames, source_rows)):
            intr = frame['camera']['intrinsics']
            shape = intr['height'], intr['width']
            view_id = f'depth_{index:03d}'
            try:
                sky = load_sky(capture, view_id, shape)
                foreground = load_foreground(capture, view_id, shape)
            except (OSError, ValueError):
                sky = foreground = None
            if sky is None or foreground is None:
                evidence.append({'stage': stage, 'frame': number, 'status': 'no_mask'})
                unmasked.append((index, frame))
                continue
            sky = ndimage.binary_dilation(sky & ~foreground, iterations=3)
            if index in route_indices:
                masks[index] = sky, foreground
            windows = foreground_windows(sky, (intr['cx'], intr['cy']))
            selected.extend((index, crop_frame(frame, window)) for window in windows)
            reaimed = []
            if not windows:
                detail_windows = foreground_windows(sky, None)
            elif index == 0 and source_details and sky.any():
                # Use the same render resolution on small upper-wall and roof regions.
                upper = sky.copy()
                upper[shape[0]*2//3:] = True
                detail_windows = foreground_windows(upper, None, factors=(.55, .45, .4))[:2]
            else:
                detail_windows = []
            for bounds in detail_windows:
                x0, y0, x1, y1 = bounds
                if not foreground[y0:y1, x0:x1].any():
                    continue
                camera = reaimed_crop(frame, bounds)
                if camera is not None:
                    selected.append((index, camera))
                    reaimed.append(bounds)
            evidence.append({'stage': stage, 'frame': number, 'status': 'checked',
                             'sky_pixels': int(sky.sum()), 'windows': [list(bounds) for bounds in windows + reaimed],
                             'reaimed_windows': [list(bounds) for bounds in reaimed]})
    centers = {tuple(round(v, 7) for v in pose(frame)[0]) for _, frame in selected}
    retained = len({index for index, _ in selected})
    # Keep the original banks if the full capture lacks enough review data.
    # An isolated or missing camera must not erase the far end of a street.
    if len(centers) < 2 or retained * 3 < len(frames) * 2 or len(selected) + len(unmasked) > 512:
        result = {'status': 'insufficient_evidence' if use_sky_masks else 'capture_frusta',
                  'cameras': export_cameras(frames, source_details=source_details and len(frames) <= 508),
                  'views': evidence}
    else:
        # Keep proven crops even when an unrelated frame lacks a mask.
        mesh_frames = [frame for _, frame in sorted(selected + unmasked, key=lambda pair: pair[0])]
        # Detail cameras also stay within the source frustum.
        if source_details and evidence[0].get('sky_pixels') == 0:
            mesh_frames.extend(source_detail_crops(frames[0])[:512-len(mesh_frames)])
        status = 'partial_foreground_frusta' if unmasked else 'foreground_frusta'
        result = {'status': status, 'cameras': export_cameras(mesh_frames), 'views': evidence}
    result['mask_plan_revision'] = MASK_PLAN_REVISION
    result['route_detail_views'] = []
    if route_indices:
        add_route_detail_cameras(result, frames, route_indices, masks)
    save(plan_file, result)
    return result
