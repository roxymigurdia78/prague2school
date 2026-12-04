"""Canonicalize unambiguous polygon encodings without inventing geometry."""
import math


def normalized_polygons(value, *, max_polygons=8, max_vertices=64):
    if not isinstance(value, list):
        raise ValueError('Polygon list is missing')
    if not value:
        return []

    def numeric(item):
        return type(item) in (int, float)

    def point(item):
        return isinstance(item, list) and len(item) == 2 and all(numeric(v) for v in item)

    # A single contour may arrive without the outer polygon-list brackets.
    if all(point(item) for item in value) or all(numeric(item) for item in value):
        value = [value]
    if len(value) > max_polygons:
        raise ValueError('Too many polygons')
    result = []
    for contour in value:
        if not isinstance(contour, list):
            raise ValueError('Invalid polygon contour')
        # Flat x,y,x,y encodings are losslessly grouped; odd tails are rejected.
        if contour and all(numeric(item) for item in contour):
            if len(contour) % 2 or len(contour) > max_vertices * 2:
                raise ValueError('Invalid flat polygon contour')
            contour = [contour[i:i+2] for i in range(0, len(contour), 2)]
        if not 3 <= len(contour) <= max_vertices:
            raise ValueError('Invalid polygon vertex count')
        canonical = []
        for pair in contour:
            if not point(pair) or any(not 0 <= v <= 1000 or not math.isfinite(v)
                                      or isinstance(v, float) and not v.is_integer() for v in pair):
                raise ValueError('Polygon coordinates must be integers in 0..1000')
            canonical.append([int(v) for v in pair])
        result.append(canonical)
    return result
