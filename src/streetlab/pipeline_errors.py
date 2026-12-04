"""Actionable pipeline errors with no provider bodies, URLs or credentials."""
from urllib.error import HTTPError, URLError
import subprocess
from streetlab.time_selection import TimeSelectionError


class PipelineError(RuntimeError):
    def __init__(self, code, service, message, http_status=None, *, diagnostics=None):
        super().__init__(message)
        self.code = code
        self.service = service
        self.http_status = http_status
        self.diagnostics = diagnostics


class ExtractionError(PipelineError, ValueError):
    """Controlled extraction validation failures retain the ValueError contract."""

    def __init__(self, code, message):
        super().__init__(code, 'hpc', message)


SERVICES = {'atlas': 'Atlas API', 'marble': 'Atlas API', 'lighting': '照明API', 'hpc': 'HPCのAI', 'openai':'GPT API',
            'weather': '天気API', 'atmosphere': '大気データAPI'}


def http_failure(service, status):
    label = SERVICES[service]
    if status == 401:
        code, message = 'authentication', f'{label}の認証に失敗しました。APIキー・認証トークンを確認してください。'
    elif status == 403:
        code, message = 'permission', f'{label}へのアクセスが拒否されました。キーの権限・公開URL・接続先の認証設定を確認してください。'
    elif status == 402:
        code, message = 'credits', f'{label}の残高・課金設定を確認してください。'
    elif status == 404:
        code, message = 'not_found', f'{label}の接続先または指定データが見つかりません。URLと登録名を確認してください。'
    elif status == 429:
        code, message = 'rate_limit', f'{label}の利用上限に達しました。利用枠を確認し、時間を置いて再試行してください。'
    elif status == 409:
        code, message = 'conflict', f'{label}のモデルや処理の状態が開始時と変わりました。登録内容と処理の記録を確認してください。'
    elif status in (408, 504):
        code, message = 'timeout', f'{label}の応答が時間内に返りませんでした。通信とサーバーの起動状態を確認してください。'
    elif status >= 500:
        code, message = 'server', f'{label}側でサーバーエラーが発生しました。サーバーの起動状態を確認し、時間を置いて再試行してください。'
    elif status in (400, 413, 422):
        code, message = 'request', f'{label}が送信内容を受け付けませんでした。生成条件・モデル・データ形式を確認してください。'
    else:
        code, message = 'http', f'{label}からエラーが返りました。接続設定と処理の記録を確認してください。'
    return PipelineError(f'{service}_{code}', service, message + f'（HTTP {status}）', status)


def network_failure(service, timeout=False):
    label = SERVICES[service]
    message = (f'{label}の応答が時間内に返りませんでした。' if timeout else f'{label}に接続できませんでした。')
    return PipelineError(f'{service}_' + ('timeout' if timeout else 'connection'), service,
                         message + '通信・接続先URL・サーバーの起動状態を確認してください。')


def network_types():
    """Blender utilities also import this module without optional HTTP SDKs."""
    timeouts=(TimeoutError,subprocess.TimeoutExpired)
    connections=(URLError,)
    try:
        from openai import APIConnectionError,APITimeoutError
        timeouts+=(APITimeoutError,);connections+=(APIConnectionError,)
    except ImportError:pass
    try:
        from httpx import TimeoutException,TransportError
        timeouts+=(TimeoutException,);connections+=(TransportError,)
    except ImportError:pass
    return timeouts,connections


def error_details(exc, stage):
    """Only return controlled messages; arbitrary exception text stays private."""
    service = ('atlas' if stage in {'world', 'mesh'} else
               'lighting' if stage in {'lighting_check', 'lighting', 'lighting_prepare', 'finalizing'} else
               stage if stage in {'weather', 'atmosphere'} else 'hpc')
    if not isinstance(exc, PipelineError):
        timeouts,connections=network_types()
        status = exc.code if isinstance(exc, HTTPError) else getattr(exc, 'status_code', None)
        if isinstance(exc, TimeSelectionError):
            stage = 'date_time_selection'
            exc = PipelineError(exc.code, 'local', str(exc))
        elif isinstance(status, int):
            exc = http_failure(service, status)
        elif isinstance(exc, timeouts):
            exc = network_failure(service, timeout=True)
        elif isinstance(exc, connections):
            exc = network_failure(service)
        elif isinstance(exc, (ValueError, RuntimeError)) and '残高' in str(exc) and ('不足' in str(exc) or '足り' in str(exc)):
            exc = PipelineError('atlas_credits', 'atlas', 'Atlasの生成・3Dデータ取得に必要なクレジットが不足しています。API残高を確認してください。')
        elif isinstance(exc, (ValueError, RuntimeError)) and 'ATLAS_API_KEY' in str(exc):
            exc = PipelineError('atlas_key_missing', 'atlas', 'AtlasのAPIキーが未設定です。作成画面で入力してください。')
        elif isinstance(exc, (ValueError, RuntimeError)) and '送信結果が不明' in str(exc):
            exc = PipelineError('atlas_submission_unknown', 'atlas', 'Atlasへの前回の送信結果が不明です。重複課金を避けるため停止しました。World Labs Platformで処理の有無を確認してください。')
        elif isinstance(exc, PermissionError):
            exc = PipelineError('local_file_locked','local',
                '保存先への書き込みが拒否されました。ファイルが別のアプリで使用中か、保存先の権限が不足しています。処理記録を開いているアプリと保存先を確認してください。')
        elif isinstance(exc, FileNotFoundError) or (isinstance(exc, (ValueError, RuntimeError)) and 'Blender' in str(exc)):
            exc = PipelineError('local_file_or_blender', 'local', '必要なファイルまたはBlenderが見つからないか、起動に失敗しました。インストール先と処理の記録を確認してください。')
        else:
            kind=type(exc).__name__
            exc = PipelineError('processing_failed', 'local',
                '処理プログラム内のエラーで停止しました。エラー種別：'+kind+
                '。今回のpipeline.logとbuild/preparation内の記録を確認してください。',
                diagnostics={'error_type':kind})
    result={'error_code': exc.code, 'error_service': exc.service,
            'error_http_status': exc.http_status, 'error_stage': stage,
            'error': str(exc)}
    if isinstance(exc.diagnostics,dict):
        # Preserve child-process origin without exposing exception bodies or URLs.
        import re
        kind=exc.diagnostics.get('error_type')
        if isinstance(kind,str) and re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]{0,100}',kind):
            result['error_origin_type']=kind
        frames=[]
        origins=exc.diagnostics.get('error_frames',[])
        for row in origins if isinstance(origins,list) else []:
            if not isinstance(row,dict):continue
            name,line,function=(row.get(k) for k in ('file','line','function'))
            if (isinstance(name,str) and re.fullmatch(r'[A-Za-z0-9_-]+\.py',name)
                    and type(line) is int and 0<line<1000000 and isinstance(function,str)
                    and re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]{0,100}',function)):
                frames.append({'file':name,'line':line,'function':function})
        if frames:result['error_origin_frames']=frames[-6:]
    return result
