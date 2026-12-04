"""Standalone PC/VR display test. Never creates a world or submits an API job."""
from __future__ import annotations

import json
import os
from pathlib import Path
import struct
import subprocess
import tkinter as tk
from tkinter import filedialog, ttk
import uuid

from streetlab.paths import ROOT, CODE_DIR


def validate_world(value):
    path = Path(value).expanduser()
    if not path.is_file() or path.suffix.lower() not in {'.blend', '.glb'}:
        raise ValueError('世界のGLBまたはBlenderファイルを選んでください。')
    if path.suffix.lower() == '.glb':
        with path.open('rb') as stream:
            header = stream.read(12)
        if len(header) != 12:
            raise ValueError('GLBファイルを読み取れません。')
        magic, version, size = struct.unpack('<4sII', header)
        if magic != b'glTF' or version != 2 or size != path.stat().st_size:
            raise ValueError('GLBファイルが不完全です。別の世界を選んでください。')
    return path.resolve()


class Viewer:
    def __init__(self, root=None):
        self.root = Path(root) if root is not None else ROOT / 'outputs/studio/viewer-tests'
        self.process = None
        self.directory = None

    @property
    def running(self):
        return self.process is not None and self.process.poll() is None

    def open(self, world, vr=False, light=False):
        if self.running:
            raise ValueError('世界はすでに開いています。別の表示を試すときは、そのBlenderを閉じてください。')
        source = validate_world(world)
        from streetlab.sky_cleanup import find_blender
        from streetlab.quest_runtime import blender_environment
        blender = find_blender()
        self.directory = self.root / str(uuid.uuid4())
        self.directory.mkdir(parents=True)
        status = self.directory / 'viewer.json'
        status.write_text(json.dumps({'status':'starting','vr':vr,'message':'Blenderで世界を開いています…'}, ensure_ascii=False), encoding='utf-8')
        (self.directory / 'selection.json').write_text(json.dumps({'world':str(source),'vr':vr,
            'world_generation_requested':False,'lighting_loop_requested':False,'light':light}, ensure_ascii=False, indent=2), encoding='utf-8')
        command = display_command(blender,source,status,vr=vr,light=light)
        with (self.directory / 'viewer.log').open('w', encoding='utf-8') as log:
            self.process = subprocess.Popen(command, cwd=ROOT, env=blender_environment(os.environ),
                stdout=log, stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)

    def state(self):
        if self.directory is None:
            return {'status':'idle','message':'表示する世界を選んでください。'}
        try:
            state = json.loads((self.directory / 'viewer.json').read_text(encoding='utf-8'))
        except (OSError,ValueError):
            state = {'status':'starting','message':'世界を読み込んでいます…'}
        if state.get('status') in {'starting', 'error'}:
            path = self.directory / 'viewer.log'
            try:
                with path.open('rb') as stream:
                    stream.seek(max(0,path.stat().st_size-12000))
                    tail = stream.read().decode('utf-8', errors='replace')
                if any(text in tail for text in ['Failed to query OpenXR runtime information',
                                                 'Failed to create OpenXR instance']):
                    state.update(status='error',message='OpenXRの接続に失敗しました。Steam LinkでQuestとPCを接続し、SteamVRを有効なOpenXRランタイムに設定してください。設定後、この表示用Blenderを閉じて再試行できます。')
            except OSError:
                pass
        if self.process is not None and not self.running and state.get('status') != 'error':
            code = self.process.poll()
            state = {'status':'closed' if code == 0 else 'error',
                     'message':'表示を閉じました。PC・VRの表示をもう一度選べます。' if code == 0 else
                               'Blenderの表示が終了しました。世界ファイルとBlenderの設定を確認してください。'}
        return state


def display_command(blender, source, status, vr=False, light=False):
    """Shared launch path for finished production worlds and selected files."""
    source=Path(source)
    command=[str(blender),'--factory-startup','--disable-autoexec','--python-exit-code','1']
    if vr:
        command += ['--gpu-backend','opengl']
    if source.suffix.lower()=='.blend':
        command.append(str(source))
    command += ['--python',str(CODE_DIR/'world_viewer_blender.py'),'--',
                '--world',str(source),'--status',str(status)]
    command.append('--light' if light else '--preview-eevee')
    return command+['--mode','vr' if vr else 'desktop']


class ViewerWindow:
    def __init__(self, window, viewer=None):
        BG, PANEL, TEXT, MUTED = '#000000', '#151515', '#eeeeee', '#999999'
        self.window, self.viewer = window, viewer or Viewer()
        window.title('prague — Eevee 512 表示')
        window.geometry('780x460')
        window.minsize(650,420)
        window.configure(bg=BG)
        style = ttk.Style(window)
        style.theme_use('clam')
        style.configure('.', background=BG,foreground=TEXT,font=('Yu Gothic UI',11))
        style.configure('TFrame',background=BG)
        style.configure('TLabel',background=BG,foreground=TEXT)
        style.configure('TButton',background=PANEL,foreground=TEXT,padding=(22,12))
        style.map('TButton',background=[('active','#303030')])
        style.configure('TEntry',fieldbackground=PANEL,foreground=TEXT,padding=8)
        style.map('TEntry',fieldbackground=[('readonly',PANEL)],foreground=[('readonly',TEXT)])
        body = ttk.Frame(window,padding=28)
        body.pack(fill='both',expand=True)
        ttk.Label(body,text='世界を選択',font=('Yu Gothic UI',20,'bold')).pack(anchor='w',pady=(0,18))
        self.source = tk.StringVar(window)
        bundled_worlds = sorted(p for p in (ROOT / 'worlds').glob('*') if p.suffix.lower() in {'.blend', '.glb'})
        connection_test = ROOT / 'worlds/connection_test.blend'
        if connection_test.is_file():
            self.source.set(str(connection_test.resolve()))
        elif len(bundled_worlds) == 1:
            self.source.set(str(bundled_worlds[0].resolve()))
        row = ttk.Frame(body)
        row.pack(fill='x')
        ttk.Entry(row,textvariable=self.source,state='readonly').pack(side='left',fill='x',expand=True,padx=(0,12))
        self.choose_button = ttk.Button(row,text='世界を選ぶ',command=self.choose)
        self.choose_button.pack(side='right')
        choices = ttk.Frame(body)
        choices.pack(pady=24)
        self.pc_button = ttk.Button(choices,text='PCで見る',command=lambda:self.open(False))
        self.vr_button = ttk.Button(choices,text='VRで見る',command=lambda:self.open(True))
        self.pc_button.pack(side='left',padx=10)
        self.vr_button.pack(side='left',padx=10)
        self.light = tk.BooleanVar(window,False)
        ttk.Checkbutton(body,text='超軽量表示（接続確認のみ）',variable=self.light).pack(anchor='w')
        ttk.Label(body,text='Eevee：サンプル512・テクスチャ最大8K・レイトレーシング有効。超軽量表示では照明を省略します。',
                  wraplength=710,foreground=MUTED).pack(anchor='w',pady=5)
        self.message = tk.StringVar(window,'表示する世界を選んでください。')
        ttk.Label(body,textvariable=self.message,wraplength=710,foreground=MUTED).pack(anchor='w',pady=8)
        ttk.Label(body,text='別の表示を試すときは、開いたBlenderを閉じてください。',foreground=MUTED).pack(anchor='w')
        self.update()

    def choose(self):
        filename = filedialog.askopenfilename(parent=self.window,title='表示する世界を選択',
            initialdir=str(ROOT/'worlds' if (ROOT/'worlds').is_dir() else ROOT/'outputs'),filetypes=[('世界のファイル','*.blend *.glb'),('Blender','*.blend'),('GLB','*.glb')])
        if filename:
            try:
                self.source.set(str(validate_world(filename)))
                self.message.set('PCまたはVRを選んでください。')
            except (OSError,ValueError) as exc:
                self.message.set(str(exc) if isinstance(exc,ValueError) else '世界のファイルを読み取れません。')
            self.buttons()

    def open(self, vr):
        try:
            self.viewer.open(self.source.get(),vr=vr,light=self.light.get())
            self.message.set(self.viewer.state()['message'])
        except ValueError as exc:
            self.message.set(str(exc))
        except OSError:
            self.message.set('世界を開けませんでした。Blenderと保存先を確認してください。')
        self.buttons()

    def buttons(self):
        active = self.viewer.running
        state = 'normal' if self.source.get() and not active else 'disabled'
        self.pc_button.configure(state=state)
        self.vr_button.configure(state=state)
        self.choose_button.configure(state='disabled' if active else 'normal')

    def update(self):
        if self.viewer.directory is not None:
            self.message.set(self.viewer.state()['message'])
        self.buttons()
        self.window.after(500,self.update)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true', help='ウィンドウやVRを開かずに実行環境を確認')
    options = parser.parse_args()
    if options.check:
        import sys
        from streetlab.sky_cleanup import find_blender
        try:
            tcl = tk.Tcl()
            tcl.eval('info patchlevel')
            blender = find_blender()
            print(json.dumps({'ok': True, 'python_bundled': Path(sys.prefix).resolve().is_relative_to(ROOT.resolve()),
                              'blender_found': blender.is_file(), 'api_required': False}, ensure_ascii=False))
            return 0
        except Exception as exc:
            print(json.dumps({'ok': False, 'error_type': type(exc).__name__, 'message': 'Blender 5.3と実行環境を確認してください。'}, ensure_ascii=False))
            return 1
    # This app has its own window/logs and never opens the production queue.
    os.chdir(ROOT)
    window = tk.Tk()
    ViewerWindow(window)
    window.mainloop()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
