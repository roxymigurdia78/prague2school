"""Client for the user's named, trained lighting models on HPC."""
import base64
import io
import json
import os
import re
from pathlib import Path
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener
from streetlab.pipeline_errors import PipelineError, http_failure, network_failure


KEYS = ('LIGHTING_API_URL', 'LIGHTING_API_TOKEN', 'LIGHTING_MODEL',
        'LIGHTING_CF_CLIENT_ID', 'LIGHTING_CF_CLIENT_SECRET', 'LIGHTING_JUPYTER_TOKEN')


def settings(path):
    values = {}
    if Path(path).is_file():
        for line in Path(path).read_text(encoding='utf-8-sig').splitlines():
            if not line.strip() or line.lstrip().startswith('#') or '=' not in line:
                continue
            key, value = line.split('=', 1)
            key = key.strip()
            if key in KEYS:
                values[key] = value.strip().strip('"\'')
    values.update({key: os.environ[key].strip() for key in KEYS if key in os.environ})
    return values


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *_args, **_kwargs):
        return None


class LightingAPI:
    def __init__(self, config, model=None):
        name = (model or config.get('LIGHTING_MODEL') or '').strip()
        if not name:
            raise ValueError('.env に LIGHTING_MODEL=a_all のように使うモデル名を指定してください。')
        self.configure_connection(config)
        models = self.request('/v1/models')
        selected = next((row for row in models['models'] if row['id'] == name), None)
        if selected is None or selected.get('protocol') != 'lighting-pair-v1':
            available = [row.get('id') for row in models.get('models', [])
                         if row.get('protocol') == 'lighting-pair-v1' and
                         isinstance(row.get('id'), str) and re.fullmatch(r'[A-Za-z0-9_.:/-]{1,160}', row['id'])]
            suffix = ' 登録済み：' + '、'.join(available[:12]) if available else ''
            raise PipelineError('lighting_model_missing', 'lighting',
                '指定した評価モデル「' + (name if re.fullmatch(r'[A-Za-z0-9_.:/-]{1,160}', name) else '不正なID') +
                '」が照明APIに登録されていないか、対応形式が違います。アプリの「一覧を更新」で選び直してください。' + suffix)
        self.model = selected['id']
        self.revision = selected['revision']

    def configure_connection(self, config):
        """Authentication shared by catalogue reads and actual inference."""
        self.url = config['LIGHTING_API_URL'].rstrip('/')
        parsed = urlsplit(self.url)
        if (parsed.scheme != 'https' and not (parsed.scheme == 'http' and parsed.hostname in ('127.0.0.1', 'localhost'))
                or parsed.username or parsed.password or parsed.query or parsed.fragment):
            raise ValueError('LIGHTING_API_URL は公開したHTTPSのURLを指定してください。')
        token = config.get('LIGHTING_API_TOKEN', '')
        if not token:
            raise ValueError('LIGHTING_API_TOKEN を設定してください。')
        self.headers = {'Authorization': 'Bearer ' + token, 'Content-Type': 'application/json',
                        'User-Agent': 'Streetlab-Lighting/1.0', 'Accept': 'application/json'}
        hub_token = config.get('LIGHTING_JUPYTER_TOKEN', '')
        if '/hub/user-api/' in parsed.path and not hub_token:
            raise ValueError('この公開URLはJupyterHub経由です。.envのLIGHTING_JUPYTER_TOKENにポータルのJupyterHub API Tokenを設定してください。')
        if hub_token:
            self.headers['Authorization'] = 'token ' + hub_token
            self.headers['X-Lighting-API-Token'] = token
        client_id, secret = config.get('LIGHTING_CF_CLIENT_ID'), config.get('LIGHTING_CF_CLIENT_SECRET')
        if bool(client_id) != bool(secret):
            raise ValueError('CloudflareのClient IDとSecretを両方設定してください。')
        if client_id:
            self.headers.update({'CF-Access-Client-Id': client_id, 'CF-Access-Client-Secret': secret})
        self.opener = build_opener(NoRedirect())

    @classmethod
    def catalogue(cls, config, timeout=20):
        """Read registered models without selecting/loading any model or using GPUs."""
        client = object.__new__(cls)
        client.configure_connection(config)
        client.request_timeout, client.request_attempts = timeout, 1
        payload = client.request('/v1/models')
        if not isinstance(payload, dict) or not isinstance(payload.get('models'), list):
            raise PipelineError('lighting_response', 'lighting', '照明APIのモデル一覧の形式が不正です。')
        models, seen = [], set()
        for row in payload['models']:
            if (not isinstance(row, dict) or not isinstance(row.get('id'), str) or
                    not re.fullmatch(r'[A-Za-z0-9_.:/-]{1,160}', row['id']) or row['id'] in seen):
                raise PipelineError('lighting_response', 'lighting', '照明APIのモデル一覧に不正・重複したIDがあります。')
            seen.add(row['id'])
            if row.get('protocol') != 'lighting-pair-v1':
                continue
            if not isinstance(row.get('revision'), str) or not 1 <= len(row['revision']) <= 256:
                raise PipelineError('lighting_response', 'lighting', '照明APIのモデルの版を確認できません。')
            models.append({key: row[key] for key in ('id', 'revision', 'protocol')})
        if not models:
            raise PipelineError('lighting_models_empty', 'lighting', '照明比較に対応したモデルがAPIに登録されていません。')
        return {'models': models, 'default_model': payload.get('default_model') if
                payload.get('default_model') in {row['id'] for row in models} else models[0]['id']}

    def request(self, path, payload=None):
        data = json.dumps(payload).encode() if payload is not None else None
        attempts = getattr(self, 'request_attempts', 3)
        for attempt in range(attempts):
            request = Request(self.url + path, data=data, headers=self.headers)
            try:
                with self.opener.open(request, timeout=getattr(self, 'request_timeout', 600)) as response:
                    result = json.loads(response.read(1024 * 1024))
                return result
            except HTTPError as exc:
                if exc.code in {502, 503, 504} and attempt < attempts - 1:
                    print(f'照明APIの再接続: HTTP {exc.code}、{attempt+1}/2回目', flush=True)
                    time.sleep(2 * (attempt + 1))
                    continue
                if exc.code == 403 and b'1010' in exc.read(32000):
                    raise PipelineError('lighting_cloudflare', 'lighting', '照明APIへの要求がCloudflareのクライアント識別チェック（1010）で拒否されました。', 403) from None
                raise http_failure('lighting', exc.code) from None
            except (URLError, TimeoutError, OSError) as exc:
                raise network_failure('lighting', isinstance(exc, TimeoutError) or
                                      isinstance(getattr(exc, 'reason', None), TimeoutError)) from None
            except (ValueError, UnicodeError):
                raise PipelineError('lighting_response', 'lighting', '照明APIからJSONを受け取れません。公開URLを確認してください。') from None

    def compare(self, images, condition):
        result = self.request('/v1/compare', {'model': self.model, 'revision': self.revision,
                                             'images': images, 'context': condition})
        if (result.get('model') != self.model or result.get('revision') != self.revision
                or result.get('protocol') != 'lighting-pair-v1'
                or result.get('winner') not in ('A', 'B', 'tie')):
            raise RuntimeError('照明APIのモデル名・版・判定が開始時と一致しません。')
        return result

    def compare_photos(self, left, right, condition):
        """Compare a pair of already aligned perspective PNGs."""
        images = [base64.b64encode(path.read_bytes()).decode('ascii') for path in (left, right)]
        return self.compare(images, condition)

    def __call__(self, left, right, condition):
        from PIL import Image

        # The search stores the forward/backward views in two rows. Feed each
        # direction as a separate two-photo comparison, matching notebook inputs.
        panels = []
        for path in (left, right):
            with Image.open(path) as image:
                panels.append(image.convert('RGB'))
        if panels[0].size != panels[1].size or panels[0].height % 2:
            raise ValueError('比較用の前後画像のサイズが一致しません。')
        directions = []
        height = panels[0].height // 2
        for index in range(2):
            images = []
            for panel in panels:
                stream = io.BytesIO()
                panel.crop((0, index * height, panel.width, (index + 1) * height)).save(stream, format='PNG')
                images.append(base64.b64encode(stream.getvalue()).decode())
            directions.append(self.compare(images, condition))
        winners = [row['winner'] for row in directions]
        winner = winners[0] if winners[0] == winners[1] else 'tie'
        return {'winner': winner, 'reason': f'前方 {winners[0]}・後方 {winners[1]}',
                'model': self.model, 'revision': self.revision, 'directions': directions}


def main(argv=None):
    import argparse
    from streetlab.paths import ROOT

    parser = argparse.ArgumentParser(description='照明APIに接続し、使うモデル名と版を確認')
    parser.add_argument('--env-file', type=Path, default=ROOT / '.env')
    parser.add_argument('--model')
    args = parser.parse_args(argv)
    config = settings(args.env_file)
    if not config.get('LIGHTING_API_URL'):
        parser.error('.env に LIGHTING_API_URL を設定してください。')
    try:
        client = LightingAPI(config, args.model)
        print('接続成功。モデル:', client.model, '版:', client.revision[:12])
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        parser.exit(1, f'停止: {error}\n')


if __name__ == '__main__':
    main()
