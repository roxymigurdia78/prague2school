"""Check whether two posed depth images describe overlapping surfaces."""
import math

import numpy as np
from scipy.spatial import cKDTree

from streetlab.atlas_walk import pose
from streetlab.atlas_cameras import rotate


class DepthView:
    def __init__(self, frame, grid):
        self.intr = frame['camera']['intrinsics']
        width, height = self.intr['width'], self.intr['height']
        if (grid['width'], grid['height']) != (width, height):
            raise ValueError('Atlas depth dimensions differ from the camera grid')
        position, quaternion = pose(frame)
        self.position = np.asarray(position)
        self.rotation = np.column_stack([rotate(quaternion, axis) for axis in np.eye(3)])
        samples = np.asarray(grid['samples'], dtype=float).reshape(-1, 3)
        samples = samples[np.isfinite(samples).all(axis=1) & (samples[:, 2] > 0)]
        u, v, self.depth = samples.T
        self.pixels = cKDTree(samples[:, :2])
        # Avoid using far, nearly featureless sky depth as evidence of overlap.
        near = self.depth <= np.quantile(self.depth, .85) if self.depth.size else self.depth > 0
        local = np.column_stack(((u-self.intr['cx'])*self.depth/self.intr['fx'],
                                 (self.intr['cy']-v)*self.depth/self.intr['fy'], -self.depth))
        self.points = local[near] @ self.rotation.T + self.position

    def agreement(self, other):
        """Project this view's samples into the other view and compare depths."""
        if len(self.points) < 24 or len(other.depth) < 24:
            return 0, 0, 0.
        local = (self.points-other.position) @ other.rotation
        z = -local[:, 2]
        local = local[z > 0]
        z = z[z > 0]
        intr = other.intr
        u = intr['fx']*local[:, 0]/z+intr['cx']
        v = intr['cy']-intr['fy']*local[:, 1]/z
        visible = (u >= 0) & (u < intr['width']) & (v >= 0) & (v < intr['height'])
        gap, index = other.pixels.query(np.column_stack((u[visible], v[visible])))
        # The extractor uses a 51 by 31 lattice. Never bridge an invalid cell.
        nearby = gap <= .65*math.hypot(intr['width']/51, intr['height']/31)
        predicted = z[visible][nearby]
        observed = other.depth[index[nearby]]
        matches = np.count_nonzero(np.abs(predicted-observed) <= .22*np.maximum(predicted,observed))
        return int(matches), len(predicted), matches/len(self.points)


def supporting_view(candidate, accepted):
    """Find a connected reference with mutually supported depth and translation."""
    best = None
    for index, reference in accepted.items():
        if np.linalg.norm(candidate.position-reference.position) < 1e-5:
            continue
        a, total_a, fraction_a = candidate.agreement(reference)
        b, total_b, fraction_b = reference.agreement(candidate)
        if (min(a,b) < 24 or min(fraction_a,fraction_b) < .10 or
                (a+b)/(total_a+total_b) < .55):
            continue
        score = min(fraction_a,fraction_b)
        if best is None or score > best['shared_depth_fraction']:
            best = {'reference_index':index,'shared_depth_fraction':float(score),
                    'depth_agreement':(a+b)/(total_a+total_b)}
    return best
