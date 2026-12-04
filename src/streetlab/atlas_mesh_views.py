"""Restrict Atlas mesh-render frusta to the captured street and rooftops."""
from pathlib import Path

import numpy as np
from scipy import ndimage

from streetlab.atlas_cameras import multiply, normalize, rotate
from streetlab.atlas_client import read, save
from streetlab.atlas_walk import export_cameras, pose
from streetlab.sky_semantics import load_foreground, load_sky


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


def plan(directory, frames, *, source_details, output_directory=None):
    """Use exactly the capture masks paired with the reconstruction frames."""
    directory = Path(directory)
    plan_file = (Path(output_directory) if output_directory is not None else directory) / 'mesh_sky_views.json'
    if plan_file.is_file():
        return read(plan_file)
    capture = directory / 'sky_depth'
    record = read(capture / 'capture.json') if (capture / 'capture.json').is_file() else {}
    source_rows = record.get('sources', [])
    selected = []
    evidence = []
    if record.get('frames') == frames and len(source_rows) == len(frames):
        for index, (frame, (stage, number)) in enumerate(zip(frames, source_rows)):
            intr = frame['camera']['intrinsics']
            shape = intr['height'], intr['width']
            view_id = f'depth_{index:03d}'
            sky = load_sky(capture, view_id, shape)
            foreground = load_foreground(capture, view_id, shape)
            if sky is None or foreground is None:
                evidence.append({'stage': stage, 'frame': number, 'status': 'no_mask'})
                continue
            sky = ndimage.binary_dilation(sky & ~foreground, iterations=3)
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
    checked = sum(row['status'] == 'checked' for row in evidence)
    retained = len({index for index, _ in selected})
    # Keep the original banks if the full capture lacks enough review data.
    # An isolated or missing camera must not erase the far end of a street.
    if len(centers) < 2 or checked != len(frames) or retained * 3 < len(frames) * 2:
        result = {'status': 'insufficient_evidence', 'cameras': export_cameras(frames, source_details=source_details),
                  'views': evidence}
    else:
        mesh_frames = [frame for _, frame in selected]
        # Detail cameras also stay within the source frustum.
        if source_details and evidence[0]['sky_pixels'] == 0:
            mesh_frames.extend(source_detail_crops(frames[0]))
        result = {'status': 'foreground_frusta', 'cameras': export_cameras(mesh_frames), 'views': evidence}
    save(plan_file, result)
    return result
