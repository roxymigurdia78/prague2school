"""Small JSON-line protocol over anonymous pipes; no HTTP, secret files or shell."""
import json
import math

PREFIX = '@PRAGUE:'
MAX_LINE = 2 * 1024 * 1024


def encode(message):
    return PREFIX + json.dumps(message, ensure_ascii=False, allow_nan=False, separators=(',', ':')) + '\n'


def decode(line):
    if not line.startswith(PREFIX):
        return None
    if len(line) > MAX_LINE:
        raise ValueError('メッセージが大きすぎます。')
    data = json.loads(line[len(PREFIX):])
    if not isinstance(data, dict):
        raise ValueError('不正なメッセージです。')
    return data


def panel_hit(origin, direction, rectangles, y=2.4):
    """Intersect a controller aim ray with bounded UI rectangles (x, z)."""
    if len(origin) != 3 or len(direction) != 3 or not all(math.isfinite(v) for v in (*origin, *direction)):
        return None, None
    if abs(direction[1]) < 1e-7:
        return None, None
    distance = (y - origin[1]) / direction[1]
    if not 0 < distance < 8:
        return None, None
    point = tuple(origin[i] + direction[i] * distance for i in range(3))
    for action, x, z, width, height in reversed(rectangles):
        if abs(point[0] - x) <= width / 2 and abs(point[2] - z) <= height / 2:
            return action, point
    return None, point
