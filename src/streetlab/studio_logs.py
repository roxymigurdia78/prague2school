"""Read-only live progress viewer. Never starts, resumes or stops a worker."""
import json
import os
from pathlib import Path
import re
import time

from streetlab.paths import ROOT


FIXED = {
    '空の回答形式を再確認: 1視点ずつ判定します。',
    '条件の整理が完了したため、自動で世界の生成に進みます。',
    '準備をスキップしました。保存済みの形状で光と空の初期設定へ進みます。',
    '同じ世界の保存済み照明判定・撮影画像を引き継いで再開します。',
    '照明探索は周回の途中で終了しました。画像判定は保存済みで、初期設定の世界を表示します。',
    '保存済みの空の残骸分析を形式確認して再利用します。',
    '同じGLBの保存済み撮影・分析をコピーして再利用します。',
    '保存済みの初期シーンと撮影画像を確認しました。準備を繰り返さず照明ループへ進みます。',
    '保存済みの空の分析回答を検証して再利用します。',
    '空の形状を保存しました。比較画像が途中でも、この形状から再開できます。',
    '空の確認画像：GPUで描画します。',
    '空の確認画像：CPUで描画します。',
    'Blenderで確認用の視点を撮影しています…', 'HPCのVLMで空の位置を確認しています…',
    '空の色と高さで候補を絞り、コピーを作成しています…',
    '同じ保護範囲・分析で完了した空除去結果を再利用します。',
    'HPC Mask2Formerで空と建物の保護範囲を照合しています…',
    'HPC応答が途切れたため、短い矩形形式で再取得します。',
    '現在の保護を反映した形を残し、清掃済みファイルを保存します。',
    '欠片候補なし。元の解像度を使う最終の細部検査を行います。',
    '疑わしい部分だけを復元し、保護領域が戻ったことを画像で検証しました。',
    '建物への影響があるため候補を戻し、保護範囲を追加しました。',
    '再検査で空の範囲が変わったため、新しい候補を処理します。',
    '残りを別の拡大範囲と文脈で精査し直します。',
    '停滞したため、最良案を残して広い範囲を再探索します。',
    '道の準備: 開始位置を計算', '道の準備: 道路画像を撮影', '道の準備: 道路を判定',
    '道の準備: 道路の3D位置を計算', '道の準備: 視点を撮影', '道の準備: 完了',
    '準備: 再開用の世界を保存',
    '準備の追加処理を省略: 空の細部確認', '準備の追加処理を省略: 窓・街灯の追加検出',
    '準備の追加処理を省略: 道路の追加探索',
    '準備上限による追加確認を終了。完了済みの結果で保存・初期撮影へ進みます。',
    '準備上限により窓・灯具の検出は未完了です。今回は空と太陽の調整へ進みます。',
    '確定した窓・灯具がないため、人工照明の配置を省略して空と太陽の調整へ進みます。',
}
VIEWS = r'view_\d+(?:, view_\d+)*'
PATTERNS = [re.compile(pattern) for pattern in (
    r'Atlas / (?:atlasTextToImage|images2PosedRGBD|atlasGenerate|posedImages2Splats|splats2Mesh)：(?:処理待ち・実行中（完了を確認しています）|完了)',
    r'Atlas：(世界の基準画像を生成|カメラと深度を推定|周囲の視点を生成|世界を3Dに再構成|テクスチャ付きGLBへ変換|3D再構成まで完了。続いてテクスチャ付きGLBを用意します。|テクスチャ付きGLBの保存完了。既存の準備・照明ループへ進みます。)',
    r'画像分析 \d+/\d+',
    r'上側の候補: [\d,]+ / [\d,]+ 面',
    r'清掃確認 \d+/\d+: (?:蓋除去後|仕上げ後)',
    r'清掃確認 \d+/\d+ \((?:蓋除去後|仕上げ後)\): 新規保護 \d+件、(?:\d+画素 / [\d.]+%|不明)',
    r'清掃の終了条件: 追加修復なし／小さい変化が\d+回連続／形状不変／確認上限\d+回',
    r'HPCが追加した建物の保護範囲: \d+',
    r'HPCで建物の誤除去を前後比較: ' + VIEWS + r' \(\d+/\d+\)',
    r'空の確認を保留した視点: ' + VIEWS,
    r'空の線・面の確認を中断: AIの回答形式を確認できなかった視点が残っています （残骸の確認が必要）',
    r'保護を反映: 形状差 (?:[\d.]+%|不明)、小さい変化 \d+/\d+回連続',
    r'最後の小片を確認: \d+ 視点',
    r'空の線・面の再確認: 除去 \d+/(?:\d+|制限なし)回',
    r'空の処理時間上限: [\d.]+ 分',
    r'空の確認: 地上 [1-5] 箇所から上向きと横方向を撮影します。',
    r'準備全体の時間上限: [\d.]+ 分',
    r'(?:準備|照明ループ)を再開: 消化済み [\d.]+ 分、残り上限 [\d.]+ 分',
    r'準備の時間配分: 空の処理 [\d.]+ 分、窓・街灯と道のために確保 [\d.]+ 分',
    r'空の細部確認: 時間切れになった周回から保存済みの小片判定を使って再開します。',
    r'空の線・面の確認を中断: 指定時間の上限に到達（細部未確認） （残骸の確認が必要）',
    r'空の残骸: 細い線 \d+画素 / 小片 \d+画素 / HPC候補 \d+画素',
    r'(?:HPCで空の線・面を検知|残っている空を拡大して再確認): ' + VIEWS,
    r'照明探索 \d+周目: \d+候補、\d+枝',
    r'照明候補 [a-f0-9]{16} を \d+ 地点で撮影',
    r'照明探索 \d+周目完了: 暫定最良 [a-f0-9]{16}、\d+枝',
    r'Studio stopped: [a-z_]{1,70}(?: \d{3})?\s*',
    r'Prepared view_\d+ from position \d+/\d+',
    r'空の細部確認: 視点 \d+/\d+ \(view_\d+\) (?:開始|小片 \d+/\d+|完了)',
    r'周回\d+ 窓・器具の位置確認 \d+〜\d+/\d+',
    r'配置情報: 窓\d+、器具\d+',
    r'窓・街灯検出: 周回 \d+/\d+ (?:撮影|位置確認|3D位置計算|位置を記録|周回完了|検出完了)',
    r'道路の通路確認: \d+〜\d+/\d+',
    r'道路AIの回答を確認できません: v\d+。この視点の通路情報を使わず道路マスクで続行します。',
    r'照明APIの再接続: HTTP (?:502|503|504)、[12]/2回目',
)]


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def tail_lines(path, offset=0):
    with Path(path).open('rb') as handle:
        handle.seek(0, 2)
        end = handle.tell()
        start = max(min(max(0, offset), end), end - 262144)
        handle.seek(start)
        data = handle.read(262144).decode('utf-8-sig', errors='replace')
    return data.splitlines(), Path(path).stat().st_mtime


def safe_line(line):
    """Allow known progress grammar, not arbitrary stdout or provider responses."""
    from streetlab.production_studio import BUILD_PHASES, LABELS
    if line in BUILD_PHASES:
        return LABELS[BUILD_PHASES[line]]
    if re.fullmatch(r'空の残骸確認用に [0-9]+(?:\.[0-9]+)? 分を確保します。',line):
        return line
    if line in FIXED or any(pattern.fullmatch(line) for pattern in PATTERNS):
        return line
    if re.fullmatch(r'EAC4: [0-9T:+.Z-]+（処理待ち・ダウンロード）', line):
        return '外部の大気データサービス（EAC4）の処理・ダウンロードを待っています。'
    if line.startswith('清掃終了: '):
        from streetlab.cleanup_convergence import REASONS
        if any(re.fullmatch(re.escape('清掃終了: ' + value) + r' （確認 \d+回）', line) for value in REASONS.values()):
            return line
    match = re.search(r"(?:Saved: ['\"]|Saved as ['\"])([^'\"]+)['\"]$", line)
    if match:
        name = Path(match[1]).name
        if re.fullmatch(r'(?:view_\d+(?:_after|_overlay|_mask)?|r\d+_v\d+(?:_mapped)?)\.png', name):
            return 'Blender：確認画像を保存 ' + name
        if name in {'prepared.blend', 'sky_review.blend', 'street_clean.blend', 'street_relight.blend', 'street_mapped.blend'}:
            return 'Blender：世界を保存 ' + name
    return None


_RESIDUAL_SNAPSHOTS = {}


def residual_details(cleanup):
    key = str(cleanup.resolve())
    cached = _RESIDUAL_SNAPSHOTS.get(key)
    if cached and time.monotonic() - cached[0] < 2:
        return cached[1]
    result = _read_residual_details(cleanup)
    if result:
        if len(_RESIDUAL_SNAPSHOTS) > 32:
            _RESIDUAL_SNAPSHOTS.clear()
        _RESIDUAL_SNAPSHOTS[key] = (time.monotonic(), result)
    return result


def _read_residual_details(cleanup):
    """Track real result/image writes even when an older worker prints nothing."""
    matches = []
    parent = ROOT / 'outputs/sky_residuals'
    for file in parent.glob('*/state.json'):
        try:
            record = read_json(file)
            if Path(record.get('source', '')).resolve() == cleanup.resolve():
                matches.append((not record.get('finished', False), file.stat().st_mtime, file.parent, record))
        except (OSError, ValueError):
            continue
    if not matches:
        return None
    _, _, workspace, record = max(matches, key=lambda row: row[:2])
    reviews = [p for p in workspace.glob('fragment_review_*') if p.is_dir()]
    if not reviews or record.get('finished'):
        return None
    review = max(reviews, key=lambda p: p.stat().st_mtime)
    files = [p for p in review.rglob('*') if p.is_file() and p.suffix in {'.png', '.json'}]
    if not files:
        return None
    modified = max(p.stat().st_mtime for p in files)
    # Later correction/capture steps write elsewhere in the same workspace.
    latest_work = [p.stat().st_mtime for p in workspace.rglob('*') if p.is_file() and
                   p.suffix in {'.png', '.json', '.log', '.blend', '.glb'}]
    modified = max([modified, *latest_work])
    saved = sorted(p.name.removesuffix('_verified_artifacts.png') for p in review.glob('view_*_verified_artifacts.png')
                   if re.fullmatch(r'view_\d+_verified_artifacts\.png', p.name))
    manifest = cleanup / 'views.json'
    total = len(read_json(manifest).get('views', [])) if manifest.is_file() else 0
    summary = f'細部確認：{len(saved)}視点の結果を保存' + (f'（撮影全{total}視点）' if total else '')
    messages = [summary]
    if saved:
        messages.append('最後に確認結果を保存：' + saved[-1])
    status_file = review / 'fragment_progress.json'
    if status_file.is_file():
        status = read_json(status_file)
        counts = [status.get(k) for k in ('completed_views', 'total_views', 'component', 'total_components')]
        if all(type(n) is int and 0 <= n <= 1000000 for n in counts):
            completed, total_views, component, components = counts
            summary = f'細部確認：{completed} / {total_views} 視点完了'
            messages = [summary]
            view = status.get('view', '')
            if isinstance(view, str) and re.fullmatch(r'view_\d+', view):
                messages.append(f'対象の視点：{view}　小片 {component} / {components} 件')
    stamp = time.strftime('%H:%M:%S', time.localtime(modified))
    messages.append('拡大画像・判定結果の最終更新：' + stamp)
    completed = (review / 'fragment_review.json').is_file()
    return {'updated_at': modified, 'summary': summary, 'records': messages,
            'phase_label': '空の細部確認結果を反映' if completed else '空に残った細い線・小片を確認'}


def inventory_details(directory, state, lines, log_modified):
    """Read both old file layouts and new explicit inventory progress records."""
    build = Path(state.get('build_dir') or directory / 'build').resolve()
    allowed = build / 'inventory'
    output = None
    for line in reversed(lines):
        if line.startswith('配置情報の保存先:'):
            candidate = Path(line.partition(':')[2].strip()).resolve()
            if candidate.is_relative_to(allowed) and (candidate / 'job.json').is_file():
                output = candidate
                break
    if output is None:
        jobs = list(allowed.glob('*/job.json'))
        if jobs:
            output = max(jobs, key=lambda p: p.stat().st_mtime).parent
    if output is None:
        return None
    job = read_json(output / 'job.json')
    if job.get('task') != 'semantic_inventory':
        return None
    files = [p for p in output.rglob('*') if p.is_file() and p.suffix in {'.png', '.json', '.log', '.txt'}]
    if not files:
        return None
    latest = max(files, key=lambda p: p.stat().st_mtime)
    modified = max(log_modified, latest.stat().st_mtime)
    batches = [match for line in lines if (match := re.fullmatch(r'周回(\d+) 窓・器具の位置確認 (\d+)〜(\d+)/(\d+)', line))]
    batch = batches[-1] if batches else None
    latest_round = None
    for part in latest.relative_to(output).parts:
        match = re.fullmatch(r'round_(\d+)', part) or re.fullmatch(r'(?:scan|project|mark)_(\d+)\.log', part)
        if match:
            latest_round = int(match[1]) + 1
    round_number = int(batch[1]) if batch and log_modified >= latest.stat().st_mtime else latest_round
    if round_number is None:
        round_number = int(batch[1]) if batch else 1
    progress_file = output / 'inventory_progress.json'
    progress = read_json(progress_file) if progress_file.is_file() else {}
    if type(progress.get('round')) is int:
        round_number = progress['round']
    rounds = job.get('rounds', 1)
    if type(round_number) is not int or type(rounds) is not int or not 1 <= round_number <= rounds <= 4:
        return None
    folder = output / f'round_{round_number-1:02}'
    manifest_file = folder / 'views.json'
    views = read_json(manifest_file).get('views', []) if manifest_file.is_file() else []
    images = [p for p in folder.glob('r*_v*.png') if re.fullmatch(r'r\d+_v\d+\.png', p.name)]
    action = progress.get('phase')
    if action not in {'scan', 'detect', 'project', 'mark', 'round_complete', 'complete'}:
        action = ('complete' if (output / 'result.json').is_file() else 'scan' if not manifest_file.is_file() else
                  'detect' if not (folder / 'detections.json').is_file() else
                  'project' if not (folder / 'projected.json').is_file() else 'mark')
    labels = {'scan': 'Blenderで窓・街灯の確認画像を撮影', 'detect': 'HPCで窓・街灯の位置を確認',
              'project': '窓・街灯の位置を3Dへ対応付け', 'mark': '窓・街灯の位置を世界に記録',
              'round_complete': '窓・街灯の周回を完了', 'complete': '窓・街灯の検出を完了'}
    summary = f'窓・街灯：{round_number} / {rounds} 周目'
    messages = [summary, labels[action]]
    if views:
        messages.append(f'確認用の画像：{len(images)} / {len(views)} 枚を保存')
    elif images:
        messages.append(f'確認用の画像：{len(images)} 枚を保存')
    if action == 'detect':
        start, end, total = (progress.get(k) for k in ('batch_start', 'batch_end', 'total_views'))
        if not all(type(n) is int for n in (start, end, total)) and batch and int(batch[1]) == round_number:
            start, end, total = map(int, batch.group(2, 3, 4))
        if all(type(n) is int and 0 <= n <= 100000 for n in (start, end, total)):
            messages.append(f'位置を確認中：{start}〜{end} / {total} 枚')
    inventory = output / 'inventory.json'
    if inventory.is_file():
        objects = read_json(inventory).get('objects', [])
        windows = sum(row.get('kind') == 'window' for row in objects if isinstance(row, dict))
        fixtures = sum(row.get('kind') in {'lantern', 'streetlight'} for row in objects if isinstance(row, dict))
        messages.append(f'記録済み：窓 {windows}、器具 {fixtures}')
    logs = [p for p in output.glob('*.log')]
    records = []
    if logs:
        child = max(logs, key=lambda p: p.stat().st_mtime)
        child_lines, _ = tail_lines(child)
        records = ['── Blenderの検出用撮影・位置記録 ──',
                   *[text for line in child_lines if (text := safe_line(line))][-15:]]
    return {'summary': summary, 'phase_label': labels[action], 'updated_at': modified,
            'records': [*records, '── 窓・街灯の処理状況 ──', *messages]}


def progress_details(directory, state):
    directory = Path(directory)
    result = {'records': [], 'updated_at': None, 'cleanup_summary': '', 'phase_label': ''}
    log = directory / 'pipeline.log'
    if not log.is_file():
        return result
    lines, modified = tail_lines(log, state.get('pipeline_log_offset', 0))
    result['updated_at'] = modified
    result['records'] = [text for line in lines if (text := safe_line(line))]
    # Pick only cleanup paths printed by this run, and constrain them to outputs.
    cleanup = None
    allowed = (ROOT / 'outputs/sky_cleanup').resolve()
    for line in reversed(lines):
        if line.startswith('保存先:'):
            candidate = Path(line.partition(':')[2].strip()).resolve()
            if candidate.is_relative_to(allowed) and (candidate / 'job.json').is_file():
                cleanup = candidate
                break
    if cleanup and state.get('phase') == 'cleanup':
        progress = cleanup / 'cleanup_progress.json'
        if progress.is_file():
            record = read_json(progress)
            completed = record.get('reviews_completed', 0)
            maximum = record.get('policy', {}).get('max_reviews')
            result['cleanup_summary'] = f'建物の保護確認：{completed}' + (f' / 最大{maximum}回' if maximum else '回まで記録')
        logs = [p for p in cleanup.glob('*.log') if p.is_file()]
        if logs:
            current = max(logs, key=lambda p: p.stat().st_mtime)
            child_lines, child_modified = tail_lines(current)
            messages = [text for line in child_lines if (text := safe_line(line))]
            if messages:
                result['records'] += ['── Blenderの処理ログ（' + current.name + '）──', *messages[-45:]]
                result['updated_at'] = max(modified, child_modified)
        residual = residual_details(cleanup)
        if residual:
            result['records'] += ['── 空の細部確認 ──', *residual['records']]
            result['updated_at'] = max(result['updated_at'], residual['updated_at'])
            result['cleanup_summary'] = residual['summary']
            result['phase_label'] = residual['phase_label']
    if state.get('phase') == 'inventory':
        inventory = inventory_details(directory, state, lines, modified)
        if inventory:
            result['records'] += inventory['records']
            result['updated_at'] = max(result['updated_at'], inventory['updated_at'])
            result['cleanup_summary'] = inventory['summary']
            result['phase_label'] = inventory['phase_label']
    if state.get('phase') in {'lighting','finalizing'}:
        from streetlab.lighting_status import owned_runs,counts
        build=Path(state.get('build_dir') or directory/'build').resolve()
        runs=owned_runs(build)
        if runs:
            current=counts(runs[0][0])
            message=f'照明：画像判定 {current["image_judgments"]}件・完了 {current["completed_rounds"]}周'
            result['records']+=['── 照明の比較状況 ──',message]
            result['cleanup_summary']=message
    result['records'] = result['records'][-220:]
    return result


def latest_session():
    root = ROOT / 'outputs/studio/sessions'
    selected = []
    for file in [root / 'desktop.json', *root.glob('*/desktop.json')]:
        try:
            identifier = read_json(file).get('id', '')
            if isinstance(identifier, str) and re.fullmatch(r'[0-9a-f-]{36}', identifier):
                directory = file.parent / identifier
                if (directory / 'worker.json').is_file():
                    selected.append((file.stat().st_mtime, directory))
        except (OSError, ValueError):
            pass
    if selected:
        return max(selected, key=lambda row: row[0])[1]
    candidates = []
    for file in root.rglob('worker.json') if root.exists() else []:
        if 'demo' in file.relative_to(root).parts:
            continue
        try:
            state = read_json(file)
            candidates.append((state.get('status') in {'generating', 'preparing'}, file.stat().st_mtime, file.parent))
        except (OSError, ValueError):
            continue
    return max(candidates, key=lambda item: item[:2])[2] if candidates else None


def log_file(directory, state):
    build = Path(state.get('build_dir') or directory / 'build').resolve()
    stage = state.get('error_stage') or state.get('phase')
    if stage in {'initializing', 'initializing_and_rendering', 'initializing_scene'}:
        candidates = [build / 'initialize.log']
    elif state.get('error_code') == 'preparation_base_failed':
        candidates = [build / 'preparation/base.log']
    elif stage in {'roads', 'road_recognition_and_camera_planning'}:
        candidates = (build / 'roads').glob('**/project_road.log')
    elif state.get('error_code') == 'lighting_render_failed' and state.get('search_dir'):
        search = Path(state['search_dir']).resolve()
        candidates = search.glob('**/blender.log') if search.is_relative_to(build) else []
    else:
        candidates = []
    latest = max((path for path in candidates if path.is_file()),
                 key=lambda path: path.stat().st_mtime, default=None)
    return latest or directory / 'pipeline.log'


def log_text(info, state):
    lines = []
    if state.get('error'):
        lines.append(state['error'])
    if state.get('error_code') and not any(state['error_code'] in line for line in lines):
        lines.append('エラー番号：' + state['error_code'])
    for frame in state.get('error_origin_frames') or []:
        lines.append(f"{frame['file']}:{frame['line']} ({frame['function']})")
    if info['records']:
        if lines:
            lines.extend(('', '── 処理ログ ──'))
        lines.extend(info['records'])
    return '\n'.join(lines) or '処理の記録を待っています。'


class LogWindow:
    def __init__(self, window, directory=None):
        import tkinter as tk
        from tkinter import ttk
        self.window = window
        self.directory = Path(directory) if directory else latest_session()
        self.last_text = None
        self.state = {}
        window.title('prague — 処理ログ')
        window.geometry('1040x720')
        window.configure(bg='#000000')
        self.heading = tk.Label(window, text='処理ログ', bg='#000000', fg='#eeeeee', font=('Yu Gothic UI', 18), anchor='w')
        self.heading.pack(fill='x', padx=20, pady=(18, 8))
        self.status = tk.Label(window, bg='#000000', fg='#bbbbbb', font=('Yu Gothic UI', 11), anchor='w', justify='left')
        self.status.pack(fill='x', padx=20, pady=(0, 12))
        frame = tk.Frame(window, bg='#000000')
        frame.pack(fill='both', expand=True, padx=20, pady=(0, 20))
        self.text = tk.Text(frame, bg='#151515', fg='#eeeeee', font=('Consolas', 11), wrap='word',
                            state='disabled', relief='flat', padx=12, pady=12)
        scrollbar = ttk.Scrollbar(frame, command=self.text.yview)
        self.text.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side='right', fill='y')
        self.text.pack(side='left', fill='both', expand=True)
        actions = tk.Frame(window, bg='#000000')
        actions.pack(fill='x', padx=20, pady=(0, 16))
        ttk.Button(actions, text='表示内容をコピー', command=self.copy).pack(side='left')
        self.raw_button = ttk.Button(actions, text='ログファイルを開く', command=self.open_log)
        self.raw_button.pack(side='left', padx=10)
        self.window.protocol('WM_DELETE_WINDOW', self.close)
        self.refresh()

    def copy(self):
        if self.last_text:
            self.window.clipboard_clear()
            self.window.clipboard_append(self.last_text)

    def open_log(self):
        if self.directory:
            try:
                path = log_file(self.directory, self.state)
                if path.is_file():
                    os.startfile(str(path))
                    return
            except OSError:
                pass
        self.status.configure(text='ログファイルを開けませんでした。')

    def close(self):
        self.window.after_cancel(self.refresh_job)
        self.window.destroy()

    def refresh(self):
        from streetlab.production_studio import BUILD_PHASES, LABELS
        try:
            if self.directory is None:
                self.directory = latest_session()
            if self.directory:
                state = read_json(self.directory / 'worker.json')
                self.state = state
                build_file = Path(state.get('build_dir') or self.directory) / 'build.json'
                if state.get('status') in {'generating', 'preparing'} and build_file.is_file():
                    stage = BUILD_PHASES.get(read_json(build_file).get('status'))
                    if stage:
                        state['phase'] = stage
                info = progress_details(self.directory, state)
                self.heading.configure(text=info.get('phase_label') or LABELS.get(state.get('phase'), '処理ログ'))
                modified = info['updated_at']
                age = max(0, int(time.time() - modified)) if modified else None
                status = info['cleanup_summary']
                if modified:
                    status += '\n最新の処理記録：' + time.strftime('%H:%M:%S', time.localtime(modified)) + f'（{age}秒前）'
                if state.get('status') in {'generating', 'preparing'}:
                    status += '\n工程の切り替え・画像の保存時に更新します。'
                self.status.configure(text=status.strip())
                content = log_text(info, state)
            else:
                content = '実行記録がまだありません。'
            if content != self.last_text:
                bottom = self.text.yview()[1] >= .99
                self.text.configure(state='normal')
                self.text.delete('1.0', 'end')
                self.text.insert('1.0', content)
                self.text.configure(state='disabled')
                if bottom:
                    self.text.see('end')
                self.last_text = content
        except (OSError, ValueError, KeyError):
            self.status.configure(text='記録を更新中です。次の読み込みで再確認します。')
        self.refresh_job = self.window.after(1000, self.refresh)


def main():
    import argparse
    import tkinter as tk
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session', type=Path)
    args = parser.parse_args()
    window = tk.Tk()
    LogWindow(window, args.session)
    window.mainloop()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
