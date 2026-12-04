"""Brightness evidence helps allocate VLM confirmations; it never casts a vote."""
from hashlib import sha256
import io
from pathlib import Path

from PIL import Image

from streetlab.brightness_model import BrightnessModel, image_features
from streetlab.build_world import read, save
from streetlab.paths import ROOT

VERSION = 'brightness-assisted-vlm-v1'
DEFAULT_MODEL = ROOT / 'config/brightness_feature_model.json'


class FeatureGuidance:
    def __init__(self, model_path=DEFAULT_MODEL):
        self.model = BrightnessModel(model_path)

    def signature(self):
        return {'protocol': VERSION, 'model': self.model.id, 'revision': self.model.revision,
                'implementation': sha256(Path(__file__).read_bytes()).hexdigest(),
                'role': 'confirmation_priority_only', 'final_judge': 'vlm'}

    def evaluate(self, search, candidate, knobs, names):
        folder = search.images(candidate, knobs[candidate], names)
        panels = [(name, search.panel(candidate, folder / name)) for name in names]
        identity = {'signature': self.signature(),
                    'images': [(name, sha256(path.read_bytes()).hexdigest()) for name, path in panels]}
        # Compact cache names avoid the Windows temporary-path failure seen in
        # earlier experiments. Identity still contains the complete image hashes.
        key = sha256(repr([candidate, names]).encode('utf-8')).hexdigest()[:24]
        target = search.output / 'feature_guidance' / (key + '.json')
        if target.exists():
            cached = read(target)
            # JSON stores pairs as lists.
            expected = {**identity, 'images': [list(item) for item in identity['images']]}
            if cached['identity'] != expected:
                raise ValueError('特徴量の補助判定の画像・モデルが保存時と一致しません。')
            return cached['result']
        rows = []
        for name, path in panels:
            with Image.open(path) as original:
                panel = original.convert('RGB')
                if panel.height % 2:
                    raise ValueError('前後方向の比較画像を読み取れません。')
                height = panel.height // 2
                for direction in range(2):
                    # The custom VLM client decodes this same JPEG panel and
                    # sends each half as PNG. Measure those exact RGB pixels.
                    stream = io.BytesIO()
                    panel.crop((0, direction * height, panel.width, (direction + 1) * height)).save(stream, format='PNG')
                    stream.seek(0)
                    features = image_features(stream)
                    rows.append({'view': name, 'direction': direction, 'features': features,
                                 **self.model.score(features)})
        valid = bool(rows) and all(not row['outside_training_range'] for row in rows)
        result = {'model': self.model.id, 'revision': self.model.revision, 'trusted_for_priority': valid,
                  'mean_score': sum(row['score'] for row in rows) / len(rows) if rows else None,
                  'outside_range_images': sum(bool(row['outside_training_range']) for row in rows),
                  'views': rows}
        save(target, {'identity': identity, 'result': result})
        return result


def confirmation_order(vlm_priority, limit, distance):
    """Reserve VLM, numeric, diverse and broad choices; none is auto-accepted."""
    trusted = [row for row in vlm_priority if row.get('feature_aux', {}).get('trusted_for_priority')]
    if not trusted or len(vlm_priority) <= 1:
        return vlm_priority
    numeric = sorted(trusted, key=lambda row: row['feature_aux']['mean_score'], reverse=True)
    selected = []
    def add(row):
        if row is not None and row['id'] not in {item['id'] for item in selected} and len(selected) < limit:
            selected.append(row)
    add(vlm_priority[0])
    add(numeric[0])
    # Untrusted/OOD candidates can still occupy the diversity and global slots.
    remaining = [row for row in vlm_priority if row['id'] not in {item['id'] for item in selected}]
    if remaining:
        add(max(remaining, key=distance))
    add(next((row for row in vlm_priority if row['kind'] == 'broad' and
              row['id'] not in {item['id'] for item in selected}), None))
    for numeric_row, vlm_row in zip(numeric, vlm_priority):
        add(vlm_row)
        add(numeric_row)
    for row in vlm_priority:
        add(row)
    chosen = {row['id'] for row in selected}
    return selected + [row for row in vlm_priority if row['id'] not in chosen]
