"""Atlas v2 HTTP transport and durable, idempotent operations. No SDK required."""
import hashlib
from contextlib import contextmanager
import json
from pathlib import Path
import shutil
import struct
import sqlite3
import socket
import ssl
import time
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlsplit
from urllib.request import Request, build_opener, HTTPRedirectHandler, urlopen
import uuid

from streetlab.pipeline_errors import PipelineError, http_failure, network_failure

BASE = 'https://api.atlas.worldlabs.ai/api/v2/'


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def failure(code, message):
    return PipelineError('atlas_' + code, 'atlas', message)


@contextmanager
def world_lock(directory):
    """Cross-process lock; two launches cannot create different billing keys."""
    connection = sqlite3.connect(Path(directory)/'atlas_lock.sqlite3', timeout=0)
    try:
        try:
            connection.execute('BEGIN EXCLUSIVE')
        except sqlite3.OperationalError:
            raise failure('busy', '同じ世界を別の処理で生成中です。完了を待ってから再開してください。') from None
        yield
    finally:
        connection.rollback()
        connection.close()


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None  # Never forward the project key to an asset host.


class Client:
    def __init__(self, key, *, transport=None, download_open=None, sleep=time.sleep,
                 clock=time.monotonic, poll_seconds=10, wait_seconds=7200):
        if not key:
            raise failure('key_missing', '.env の ATLAS_API_KEY を設定してください。Marbleのキーは利用できません。')
        self.key = key
        self.transport = transport or build_opener(NoRedirect()).open
        self.download_open = download_open or urlopen
        self.sleep, self.clock = sleep, clock
        self.poll_seconds, self.wait_seconds = poll_seconds, wait_seconds

    def api(self, route, payload=None, idempotency=None):
        if route.startswith('/') or '://' in route or '..' in route:
            raise failure('route', 'Atlas APIの要求先が不正です。')
        headers = {'WLT-Api-Key': self.key, 'Accept': 'application/json'}
        body = None
        if payload is not None:
            headers['Content-Type'] = 'application/json'
            body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode('utf-8')
        if idempotency:
            headers['Idempotency-Key'] = idempotency
        request = Request(BASE + route, data=body, headers=headers,
                          method='GET' if body is None else 'POST')
        try:
            with self.transport(request, timeout=120) as response:
                result = json.load(response)
            if not isinstance(result, dict):
                raise ValueError('Expected object')
            return result
        except HTTPError as exc:
            # Only expose whitelisted codes, never a raw provider message/body.
            try:
                body = json.loads(exc.read(65536))
                provider_code = body.get('code') or (body.get('error') or {}).get('code')
            except (ValueError, TypeError, AttributeError, OSError):
                provider_code = None
            messages = {'CREDITS_UNAVAILABLE': 'AtlasがこのAPIキーでの課金処理を受け付けませんでした。'
                        'キーを発行したアカウントの「設定 → Developer Platform」で利用可能なAPI残高を確認してください。',
                        'SPEND_LIMIT_EXCEEDED': 'Atlasの支出上限に達しました。開発者画面の上限設定を確認してください。',
                        'REGION_NOT_DECLARED': 'Atlasアカウントの利用地域が未設定です。開発者画面で設定してください。',
                        'REGION_NOT_SUPPORTED': 'Atlasは設定された地域で利用できません。提供地域を確認してください。'}
            if isinstance(provider_code, str) and provider_code in messages:
                raise PipelineError('atlas_' + provider_code.lower(), 'atlas', messages[provider_code], exc.code) from None
            if exc.code == 451:
                raise failure('region', 'Atlasはこの地域からの利用を受け付けていません。提供地域を確認してください。') from None
            raise http_failure('atlas', exc.code) from None
        except (TimeoutError, URLError, OSError) as exc:
            reason=getattr(exc,'reason',exc)
            if isinstance(reason,socket.gaierror):
                raise failure('dns','Atlas APIの接続先アドレスを解決できません。DNS・ネットワーク接続を確認してください。APIキーの認証前に停止しています。') from None
            if isinstance(reason,ssl.SSLError):
                raise failure('tls','Atlas APIへの暗号化接続に失敗しました。通信環境と証明書の設定を確認してください。') from None
            if isinstance(reason,ConnectionRefusedError):
                raise failure('connection_refused','Atlas APIへの接続が拒否されました。通信環境を確認してください。APIキーの認証前に停止しています。') from None
            raise network_failure('atlas', isinstance(exc, TimeoutError) or
                                  isinstance(getattr(exc, 'reason', None), TimeoutError)) from None
        except (ValueError, UnicodeError):
            raise failure('response', 'Atlasの応答形式を読み取れません。保存済み処理は再送せず確認できます。') from None

    def operation(self, directory, stage, task, payload):
        directory = Path(directory)
        record_path = directory / (stage + '_request.json')
        op_path = directory / (stage + '_operation.json')
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':'),
                                           ensure_ascii=False, allow_nan=False).encode()).hexdigest()
        if record_path.exists():
            record = read(record_path)
            if record['task'] != task or record['sha256'] != digest:
                raise failure('request_changed', '再開時に生成条件が変わりました。元の記録を残し、新しい制作から開始してください。')
        else:
            record = {'task': task, 'sha256': digest, 'idempotency_key': 'prague2-' + uuid.uuid4().hex,
                      'payload': payload, 'created_at': time.time()}
        if not op_path.exists():
            from streetlab.atlas_budget import reserve_tasks
            reserve_tasks(directory,[(stage,task,payload)])
        save(record_path, record)  # Persist BEFORE the billable POST, after budget validation.
        if op_path.exists():
            job = read(op_path)
        else:
            # An interrupted submission uses the SAME key and exact payload.
            # No blind retry loop and no fresh request on network failure.
            job = self.api('tasks:' + task, record['payload'], record['idempotency_key'])
            save(op_path, job)
        started = self.clock()
        failures = 0
        while job.get('done') is not True:
            operation_id = job.get('id')
            if not isinstance(operation_id, str) or not operation_id:
                raise failure('operation_id', 'Atlasの処理IDがありません。要求記録を残して停止しました。')
            if self.clock() - started >= self.wait_seconds:
                raise failure('wait_timeout', 'Atlasの完了待ちを中断しました。サーバー処理は続く場合があります。同じ制作を再開してください。')
            print('Atlas / ' + task + '：処理待ち・実行中（完了を確認しています）', flush=True)
            self.sleep(min(30, self.poll_seconds * (1 + failures)))
            try:
                updated = self.api('operations/' + quote(operation_id, safe=''))
                if updated.get('id') != operation_id:
                    raise failure('operation_mismatch', 'Atlasから異なる処理IDが返りました。保存記録を確認してください。')
                job, failures = updated, 0
                save(op_path, job)
            except PipelineError as exc:
                if exc.http_status in (404, 429, 500, 502, 503, 504) or exc.code in ('atlas_timeout', 'atlas_connection'):
                    failures += 1
                    if failures < 5:
                        continue
                raise
        if job.get('error'):
            details = job['error'] if isinstance(job['error'], dict) else {}
            reasons = [d.get('reason') for d in details.get('details', []) if isinstance(d, dict)]
            reason = next((r for r in reasons if r in {'CONTENT_POLICY', 'THROTTLED', 'EXECUTION_FAILED', 'EXECUTION_TIMEOUT'}), None)
            messages = {'CONTENT_POLICY': 'Atlasのコンテンツ条件により生成できませんでした。',
                        'THROTTLED': 'Atlasの処理枠が不足しています。',
                        'EXECUTION_TIMEOUT': 'Atlas側の実行時間上限に達しました。',
                        'EXECUTION_FAILED': 'Atlas側の生成処理が失敗しました。'}
            raise failure('task_' + (reason or 'failed').lower(), messages.get(reason, 'Atlasの生成処理が失敗しました。') +
                          ' 完了済みの段階は保持しています。自動で別の生成を繰り返しません。')
        if not isinstance(job.get('response'), dict):
            raise failure('response', 'Atlasの完了結果がありません。処理記録を確認してください。')
        print('Atlas / ' + task + '：完了', flush=True)
        return job['response']

    def download(self, asset, target, *, glb=False):
        target = Path(target)
        if target.exists():
            if target.stat().st_size and (not glb or valid_glb(target)):
                return target
            raise failure('asset_incomplete', '保存済みファイルが不完全です。該当ファイルを別名で保管してから再開してください。')
        target.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(2):
            if asset.get('assetId'):
                result = self.api('assets/' + quote(asset['assetId'], safe='') + ':createReadUrl', {})
                url = result.get('readUrl')
            else:
                url = asset.get('url')
            parsed = urlsplit(url or '')
            if parsed.scheme != 'https' or not parsed.hostname or parsed.username or parsed.password:
                raise failure('asset_url', 'AtlasのダウンロードURLがありません。素材IDと取得権限を確認してください。')
            partial = target.with_suffix(target.suffix + '.part')
            try:
                # Plain URL, NEVER WLT-Api-Key on CDN requests, including redirects.
                with self.download_open(url, timeout=180) as source, partial.open('wb') as destination:
                    shutil.copyfileobj(source, destination)
                if partial.stat().st_size == 0 or (glb and not valid_glb(partial)):
                    raise failure('glb_invalid' if glb else 'asset_empty', 'Atlasの素材が空、または有効なGLBではありません。元の処理IDを保管しています。')
                partial.replace(target)
                return target
            except HTTPError as exc:
                if exc.code in (401, 403) and asset.get('assetId') and attempt == 0:
                    continue  # Refresh signed URL, never regenerate a world.
                raise failure('asset_download', 'Atlas素材をダウンロードできません（HTTP ' + str(exc.code) + '）。素材の有効期限・取得権限を確認してください。') from None
            except (TimeoutError, URLError, OSError):
                raise failure('asset_connection', 'Atlas素材のダウンロードが中断しました。同じ制作を再開して取得をやり直してください。') from None


def valid_glb(path):
    try:
        with Path(path).open('rb') as stream:
            magic, version, size = struct.unpack('<4sII', stream.read(12))
        return magic == b'glTF' and version == 2 and size == Path(path).stat().st_size
    except (OSError, struct.error):
        return False
