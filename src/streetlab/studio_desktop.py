"""Native desktop front end for the existing Studio pipeline (no web server)."""
from __future__ import annotations

import json
from contextlib import contextmanager
import os
from pathlib import Path
import queue
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from streetlab import production_studio as backend
from streetlab.studio_queue import WorldQueue, model_choices, fetch_model_choices

BG, PANEL, TEXT, MUTED, ACCENT = '#000000', '#151515', '#eeeeee', '#999999', '#dddddd'
SEASONS = dict(spring='春', summer='夏', autumn='秋', winter='冬')
TIMES = dict(dawn='明け方', early_morning='早朝', morning='朝', noon='昼',
             afternoon='午後', evening='夕方', night='夜', midnight='深夜')
LOG_STATUSES = {'error', 'interrupted', 'needs_review'}


def duration(seconds):
    if seconds is None:
        return '—'
    seconds = max(0, int(seconds))
    if seconds < 60:
        return f'{seconds} 秒'
    if seconds < 3600:
        return f'{(seconds + 59) // 60} 分'
    return f'{seconds // 3600} 時間 {(seconds % 3600 + 59) // 60} 分'


def can_open_evaluation(state):
    return bool(state.get('evaluation_dir') or (
        state.get('build_dir') and (Path(state['build_dir']) / 'result.json').is_file()))


class Desktop:
    def __init__(self, window, demo=False, session_folder=None, studio=None):
        self.window = window
        self.demo = demo
        window.title('prague2.5 — Atlas')
        window.geometry('1060x820')
        window.minsize(860, 720)
        window.configure(bg=BG)
        window.protocol('WM_DELETE_WINDOW', self.close)
        style = ttk.Style(window)
        style.theme_use('clam')
        style.configure('.', font=('Yu Gothic UI', 11), background=BG, foreground=TEXT)
        style.configure('TFrame', background=BG)
        style.configure('TLabel', background=BG, foreground=TEXT)
        style.configure('Muted.TLabel', foreground=MUTED)
        style.configure('Title.TLabel', font=('Yu Gothic UI', 27, 'bold'))
        style.configure('TButton', padding=(18, 10), background=PANEL, foreground=TEXT,
                        borderwidth=0, relief='flat', focuscolor='#444444', bordercolor=BG)
        style.map('TButton', background=[('active', '#303030')])
        style.configure('Accent.TButton', background=ACCENT, foreground=BG)
        style.map('Accent.TButton', background=[('active', '#ffffff')])
        style.configure('Link.TButton',background=BG,foreground=MUTED,padding=(8,4),font=('Yu Gothic UI',9))
        style.map('Link.TButton',background=[('active',PANEL)],foreground=[('active',TEXT)])
        style.configure('TEntry', fieldbackground=PANEL, foreground=TEXT, padding=8,
                        bordercolor='#444444', lightcolor='#444444', darkcolor='#444444')
        style.map('TEntry', bordercolor=[('focus', ACCENT)])
        style.configure('TCombobox', fieldbackground=PANEL, foreground=TEXT, padding=5)
        style.map('TCombobox', fieldbackground=[('readonly', PANEL)], foreground=[('readonly', TEXT)])
        style.configure('Horizontal.TProgressbar', background=ACCENT, troughcolor=PANEL)
        style.configure('TCheckbutton', background=BG, foreground=TEXT)
        style.configure('Treeview', background=PANEL, fieldbackground=PANEL, foreground=TEXT, rowheight=38)
        style.configure('Treeview.Heading', background='#222222', foreground=TEXT)
        style.map('Treeview', background=[('selected', '#444444')], foreground=[('selected', '#ffffff')])
        session_folder = session_folder or (backend.SESSIONS / 'demo' if demo else backend.SESSIONS)
        self.studio, self.current, self.pending = studio or WorldQueue(session_folder), None, False
        self.events = queue.Queue()
        self.model_events = queue.Queue()
        self.model_catalogue = None
        self.model_loading = False
        self.model_error = ''
        self.live_voice = None
        self.voice_identifier = None
        self.voice_finish_requested = False
        self.voice_close_requested = False
        self.voice_error = False
        self.file_viewer = None
        from streetlab.world_evaluation import EvaluationViewer
        self.evaluation_viewer = EvaluationViewer()
        self.evaluation_trial = None
        self.evaluation_default = None
        self.evaluation_origin = None
        self.evaluation_restart_pending = False
        self._closed = False
        self.screen = ''
        self.last_session = session_folder / 'desktop.json'
        self.header = ttk.Frame(window, padding=(35, 18))
        self.header.pack(fill='x')
        self.summary = ttk.Label(self.header, text='', style='Muted.TLabel')
        self.summary.pack(side='right')
        self.body = ttk.Frame(window, padding=(25, 12, 25, 12))
        self.body.pack(fill='both', expand=True, padx=20, pady=(0, 14))
        self.notice = tk.StringVar()
        self.notice_label = ttk.Label(window, textvariable=self.notice, foreground='#e5bb9d', wraplength=950,
                                      padding=(35, 10))
        self.notice_label.pack(fill='x', side='bottom')
        self.error_log_button = ttk.Button(window, text='エラーログを見る', command=self.show_current_error_log)
        self.welcome()
        window.after(250, self.tick)

    def page(self, name, title, subtitle=''):
        if name != 'voice':
            self.stop_voice()
            self.voice_finish_requested = False
        self.screen = name
        self.error_log_button.pack_forget()
        if name in {'welcome', 'menu', 'review'}:
            self.header.pack_forget()
        else:
            self.header.pack(fill='x', before=self.body)
        if name in {'welcome', 'menu'}:
            self.notice_label.pack_forget()
        else:
            self.notice_label.pack(fill='x', side='bottom')
        for child in self.body.winfo_children():
            child.destroy()
        self.notice.set('')
        if title:
            ttk.Label(self.body, text=title, style='Title.TLabel').pack(anchor='w', pady=(12, 8))
        if subtitle:
            ttk.Label(self.body, text=subtitle, style='Muted.TLabel', wraplength=930).pack(anchor='w', pady=(0, 20))

    def button(self, parent, text, command, primary=False):
        widget = ttk.Button(parent, text=text, command=command,
                            style='Accent.TButton' if primary else 'TButton')
        widget.pack(anchor='w', pady=7)
        return widget

    def text(self, parent, height=8):
        frame = ttk.Frame(parent)
        frame.pack(fill='both', expand=True, pady=8)
        box = tk.Text(frame, height=height, wrap='word', bg=PANEL, fg=TEXT,
                      insertbackground=TEXT, relief='flat', padx=18, pady=14,
                      font=('Yu Gothic UI', 11), selectbackground='#435b47')
        scroll = ttk.Scrollbar(frame, command=box.yview)
        box.configure(yscrollcommand=scroll.set)
        scroll.pack(side='right', fill='y')
        box.pack(side='left', fill='both', expand=True)
        return box

    def welcome(self):
        self.page('welcome', '')
        start = ttk.Button(self.body, text='スタート', command=self.menu, style='Accent.TButton')
        start.place(relx=.5, rely=.5, anchor='center', width=200, height=56)

    def menu(self):
        self.current = None
        self.page('menu', '')
        for text, command, position in [('つくる', self.setup, .43), ('入る', self.catalogue, .57)]:
            ttk.Button(self.body, text=text, command=command).place(relx=.5, rely=position, anchor='center', width=200, height=56)
        shortcuts=ttk.Frame(self.body)
        shortcuts.place(relx=.5,rely=.92,anchor='center')
        if not self.demo:
            ttk.Button(shortcuts,text='世界を選んでループ',command=self.existing_setup,
                       style='Link.TButton').pack(side='left',padx=10)
        ttk.Button(shortcuts,text='世界を選んで表示',command=self.view_worlds,
                   style='Link.TButton').pack(side='left',padx=10)
        ttk.Button(shortcuts,text='A/B評価',command=self.evaluation_setup,
                   style='Link.TButton').pack(side='left',padx=10)
        ttk.Button(shortcuts, text='待ち行列', command=self.queue_page,
                   style='Link.TButton').pack(side='left', padx=10)

    def evaluation_setup(self, folder=None, *, origin=None):
        self.evaluation_origin = origin
        if folder:
            self.evaluation_default = str(folder)
            relative = Path(folder).resolve()
            if relative.is_relative_to(backend.ROOT):
                relative = relative.relative_to(backend.ROOT)
            backend.save(self.last_session.with_name('evaluation-default.json'), {'folder': str(relative)})
        if self.evaluation_default is None:
            try:
                saved = backend.read(self.last_session.with_name('evaluation-default.json'))['folder']
                path = backend.ROOT / saved
                self.evaluation_default = str(path) if (path / 'evaluation.json').is_file() else ''
            except (OSError, ValueError, KeyError):
                self.evaluation_default = ''
            example = backend.ROOT / 'outputs/evaluation/評価サンプル'
            if not self.evaluation_default and (example / 'evaluation.json').is_file():
                self.evaluation_default = str(example)
        self.current = None
        self.summary.configure(text='')
        self.page('evaluation_setup', 'A/B評価')
        self.evaluation_folder = tk.StringVar(self.window, self.evaluation_default)
        self.evaluation_mode = tk.StringVar(self.window, 'vr')
        ttk.Label(self.body, text='世界のフォルダ').pack(anchor='w', pady=(16, 6))
        row = ttk.Frame(self.body)
        row.pack(fill='x', pady=(0, 24))
        ttk.Entry(row, textvariable=self.evaluation_folder, state='readonly').pack(side='left', fill='x', expand=True, padx=(0, 12))
        self.button(row, '別の世界を選ぶ', self.choose_evaluation_folder).pack(side='right')
        modes = ttk.Frame(self.body)
        modes.pack(anchor='w', pady=(0, 22))
        for title, value in [('Questで評価', 'vr'), ('PCで評価', 'desktop')]:
            ttk.Radiobutton(modes, text=title, value=value, variable=self.evaluation_mode).pack(side='left', padx=(0, 24))
        self.button(self.body, '評価を始める', self.begin_evaluation, True)
        self.button(self.body, '戻る', self.leave_evaluation)

    def choose_evaluation_folder(self):
        from streetlab.world_evaluation import load_set, SETS
        folder = filedialog.askdirectory(parent=self.window, title='評価する世界のフォルダを選択',
                    initialdir=self.evaluation_folder.get() or str(SETS))
        if folder:
            try:
                load_set(folder)
                self.evaluation_folder.set(folder)
                self.notice.set('')
            except (ValueError, OSError, KeyError):
                self.notice.set('evaluation.jsonと3段階の世界が入ったフォルダを選んでください。')

    def begin_evaluation(self):
        from streetlab.world_evaluation import Trial, new_participant
        try:
            if self.evaluation_viewer.running:
                raise ValueError('前の評価の表示を閉じてから始めてください。')
            if ((self.file_viewer and self.file_viewer.running) or
                    any(p.poll() is None for p in self.studio.viewers.values())):
                raise ValueError('通常表示のBlenderを閉じてから評価を始めてください。')
            trial = Trial(self.evaluation_folder.get(), new_participant(), self.evaluation_mode.get())
            self.evaluation_trial = trial
            self.evaluation_restart_pending = False
            self.evaluation_default = str(trial.folder)
            relative = trial.folder.relative_to(backend.ROOT) if trial.folder.is_relative_to(backend.ROOT) else trial.folder
            backend.save(self.last_session.with_name('evaluation-default.json'), {'folder': str(relative)})
            self.evaluation_page()
        except (ValueError, OSError, KeyError) as error:
            self.notice.set(str(error) if isinstance(error, ValueError) else '評価用の世界を読み取れません。フォルダの内容と保存先を確認してください。')

    def evaluation_page(self):
        self.page('evaluation', 'A/B評価')
        row = ttk.Frame(self.body)
        row.pack(anchor='w', pady=5)
        self.evaluation_a = ttk.Button(row, text='Aを見る', command=lambda: self.show_evaluation('A'))
        self.evaluation_a.pack(side='left', padx=(0, 12))
        self.evaluation_b = ttk.Button(row, text='Bを見る', command=lambda: self.show_evaluation('B'))
        self.evaluation_b.pack(side='left')
        self.evaluation_message = tk.StringVar(self.window, 'A・Bを選ぶと世界を表示します。')
        ttk.Label(self.body, textvariable=self.evaluation_message, style='Muted.TLabel', wraplength=900).pack(anchor='w', pady=(8, 12))
        self.evaluation_final = self.button(self.body, '比較を終えて世界を見る', self.open_evaluation_final, True)
        ttk.Label(self.body, text='AとBの表示が済むと、完成した世界に進めます。',
                  style='Muted.TLabel').pack(anchor='w', pady=(0, 12))
        controls = ttk.Frame(self.body)
        controls.pack(anchor='w', side='bottom', pady=12)
        for text, command in [('別の評価／世界を選ぶ', self.next_evaluation), ('戻る', self.leave_evaluation)]:
            ttk.Button(controls, text=text, command=command, style='Link.TButton').pack(side='left', padx=(0, 12))
        self.update_evaluation()

    def show_evaluation(self, label):
        self.display_evaluation(lambda: self.evaluation_viewer.show(self.evaluation_trial, label))
        self.update_evaluation()

    def display_evaluation(self, show):
        try:
            show()
            self.notice.set('')
            return True
        except (ValueError, OSError) as error:
            self.notice.set(str(error) if isinstance(error, ValueError) else '世界の表示を開始できませんでした。')
            return False

    def update_evaluation(self):
        if self.evaluation_restart_pending and not self.evaluation_viewer.running:
            self.evaluation_restart_pending = False
            self.evaluation_trial = None
            self.evaluation_setup(origin=self.evaluation_origin)
            return
        state = (self.evaluation_viewer.state() if self.evaluation_viewer.trial is self.evaluation_trial
                 else {'status': 'idle'})
        if state.get('message'):
            self.evaluation_message.set(state['message'])
        busy = state['status'] in {'loading', 'warming', 'connecting', 'closing'}
        self.evaluation_a.configure(state='disabled' if busy else 'normal')
        self.evaluation_b.configure(state='disabled' if busy else 'normal')
        both_viewed = self.evaluation_trial.public_state()['viewed'] == ['A', 'B']
        self.evaluation_final.configure(state='normal' if both_viewed and not busy else 'disabled')

    def open_evaluation_final(self):
        if not self.display_evaluation(lambda: self.evaluation_viewer.show_final(self.evaluation_trial)):
            return
        self.page('evaluation_final', 'ループ後の世界')
        self.evaluation_final_message = tk.StringVar(self.window)
        ttk.Label(self.body, textvariable=self.evaluation_final_message, style='Muted.TLabel',
                  wraplength=900).pack(anchor='w', pady=(8, 12))
        self.evaluation_final_reopen = self.button(self.body, 'もう一度表示する', self.open_evaluation_final)
        self.button(self.body, 'A/B評価に戻る', self.return_to_evaluation, True)
        self.update_evaluation_final()

    def update_evaluation_final(self):
        state = self.evaluation_viewer.state()
        closed = state['status'] == 'closed'
        message = '表示を閉じました。もう一度開けます。' if closed else state.get('message', '')
        self.evaluation_final_message.set(message)
        self.evaluation_final_reopen.configure(state='normal' if closed or state['status'] == 'error' else 'disabled')

    def return_to_evaluation(self):
        if self.evaluation_viewer.running:
            last_label = self.evaluation_trial.value['views'][-1]['label']
            if not self.display_evaluation(lambda: self.evaluation_viewer.show(self.evaluation_trial, last_label)):
                return
        self.evaluation_page()

    def next_evaluation(self):
        if self.evaluation_viewer.running:
            self.evaluation_restart_pending = True
            self.evaluation_viewer.close()
            self.update_evaluation()
            return
        self.evaluation_trial = None
        self.evaluation_setup(origin=self.evaluation_origin)

    def leave_evaluation(self):
        self.evaluation_restart_pending = False
        self.evaluation_viewer.close()
        self.evaluation_trial = None
        origin, self.evaluation_origin = self.evaluation_origin, None
        if origin:
            self.submit(lambda: self.studio.state(origin))
        else:
            self.menu()

    def view_worlds(self):
        from streetlab.world_viewer import Viewer

        if self.file_viewer is None:
            self.file_viewer=Viewer()
            default=backend.ROOT/'worlds/prague_loop.blend'
            if not default.is_file():
                default=backend.ROOT/'outputs/evaluation/評価サンプル/03_after.blend'
            self.view_source=tk.StringVar(self.window,str(default) if default.is_file() else '')
        self.current=None
        self.summary.configure(text='')
        self.page('world_view','世界を表示')
        ttk.Label(self.body,text='世界のファイル（Blender／GLB）').pack(anchor='w',pady=(12,6))
        row=ttk.Frame(self.body)
        row.pack(fill='x',pady=(0,20))
        ttk.Entry(row,textvariable=self.view_source,state='readonly').pack(side='left',fill='x',expand=True,padx=(0,12))
        self.view_choose=ttk.Button(row,text='世界を選ぶ',command=self.choose_view_world)
        self.view_choose.pack(side='right')
        self.view_pc=self.button(self.body,'PCで見る',lambda:self.open_view_world(False),True)
        self.view_vr=self.button(self.body,'Questで見る',lambda:self.open_view_world(True))
        self.view_message=tk.StringVar(self.window)
        ttk.Label(self.body,textvariable=self.view_message,style='Muted.TLabel',wraplength=920).pack(anchor='w',pady=20)
        self.button(self.body,'戻る',self.menu)
        self.update_file_viewer()

    def choose_view_world(self):
        from streetlab.world_viewer import validate_world

        filename=filedialog.askopenfilename(parent=self.window,title='表示する世界を選択',
            initialdir=str(backend.ROOT/'worlds' if (backend.ROOT/'worlds').is_dir() else backend.ROOT/'outputs'),
            filetypes=[('世界のファイル','*.blend *.glb'),('Blender','*.blend'),('GLB','*.glb')])
        if filename:
            try:
                self.view_source.set(str(validate_world(filename)))
                self.notice.set('')
            except (ValueError,OSError) as error:
                self.notice.set(str(error) if isinstance(error,ValueError) else '世界のファイルを読み取れません。')
        self.update_file_viewer()

    def open_view_world(self,vr):
        try:
            self.file_viewer.open(self.view_source.get(),vr=vr)
            self.notice.set('')
        except (ValueError,OSError) as error:
            self.notice.set(str(error) if isinstance(error,ValueError) else '世界を表示できませんでした。Blenderと保存先を確認してください。')
        self.update_file_viewer()

    def update_file_viewer(self):
        state=self.file_viewer.state()
        self.view_message.set(state.get('message',''))
        busy=self.file_viewer.running
        enabled='normal' if self.view_source.get() and not busy else 'disabled'
        self.view_pc.configure(state=enabled)
        self.view_vr.configure(state=enabled)
        self.view_choose.configure(state='disabled' if busy else 'normal')

    def setup(self):
        self.current = None
        self.summary.configure(text='')
        self.page('setup', 'つくる')
        if not self.demo:
            self.button(self.body, '生成済みの世界を使う', self.existing_setup)
        # Keep create/back visible even on a small school-PC display. Only
        # the settings and prompt scroll; other screens keep their layout.
        region=ttk.Frame(self.body)
        region.pack(fill='both',expand=True)
        canvas=tk.Canvas(region,bg=BG,highlightthickness=0,height=380)
        self.setup_canvas=canvas
        scroll=ttk.Scrollbar(region,command=canvas.yview)
        canvas.configure(yscrollcommand=scroll.set)
        scroll.pack(side='right',fill='y')
        canvas.pack(side='left',fill='both',expand=True)
        content=ttk.Frame(canvas)
        item=canvas.create_window((0,0),window=content,anchor='nw')
        content.bind('<Configure>',lambda _event:canvas.configure(scrollregion=canvas.bbox('all')))
        canvas.bind('<Configure>',lambda event:canvas.itemconfigure(item,width=event.width))
        canvas.bind('<MouseWheel>',lambda event:canvas.yview_scroll(int(-event.delta/120),'units'))
        form = ttk.Frame(content)
        form.pack(fill='x')
        form.columnconfigure(1, weight=1)
        self.fields = {}
        for row, (key, label, value, secret) in enumerate([
            ('world_name', '世界の名前', '', False),
            ('sky_minutes', '準備全体の時間上限（分）', '30', False),
            ('minutes', '照明ループの時間（分）', '30', False),
            ('api_key', 'APIキー', '', True),
        ]):
            ttk.Label(form, text=label).grid(row=row, column=0, sticky='w', padx=(0, 25), pady=8)
            field = ttk.Entry(form, show='●' if secret else '')
            field.insert(0, value)
            field.grid(row=row, column=1, sticky='ew', pady=8)
            self.fields[key] = field
        self.model_options, selected = model_choices() if self.demo else ({}, '')
        ttk.Label(form, text='評価モデル').grid(row=len(self.fields), column=0, sticky='w', padx=(0, 25), pady=8)
        model_row = ttk.Frame(form)
        model_row.grid(row=len(self.fields), column=1, sticky='ew', pady=8)
        self.model = ttk.Combobox(model_row, values=list(self.model_options), state='readonly', height=15)
        self.model.set(selected)
        self.model.pack(side='left', fill='x', expand=True)
        self.model.bind('<<ComboboxSelected>>', lambda _event: self.update_model_picker())
        self.model_refresh = ttk.Button(model_row, text='一覧を更新', command=self.refresh_models)
        if not self.demo:
            self.model_refresh.pack(side='left', padx=(12, 0))
        self.model_message = tk.StringVar(self.window)
        ttk.Label(form, textvariable=self.model_message, style='Muted.TLabel', wraplength=620).grid(
            row=len(self.fields)+1, column=1, sticky='w', pady=(0, 4))
        self.input_method = tk.StringVar(value='conversation')
        choices = ttk.Frame(content)
        choices.pack(fill='x', pady=20)
        options = [('入力', 'conversation'), ('プロンプト', 'prompt')] if self.demo else [
            ('会話', 'voice'), ('入力', 'conversation'), ('プロンプト', 'prompt')]
        for title, value in options:
            ttk.Radiobutton(choices, text=title, value=value, variable=self.input_method,
                            command=self.update_input_method).pack(side='left', padx=(0, 30))
        self.prompt_frame=ttk.Frame(content)
        self.atlas_prompt_options(self.prompt_frame)
        ttk.Label(self.prompt_frame,text='Macの固定照明文付き英文、またはWindows一括JSON。受け取り後、Windows側のAIが自動的に具体化します。',wraplength=920).pack(anchor='w')
        self.prompt_input=self.text(self.prompt_frame,4)
        ttk.Button(self.prompt_frame,text='街の構造を追加',command=lambda:self.add_street_geometry(self.prompt_input)).pack(anchor='w',pady=(0,6))
        if not self.demo:
            ttk.Button(self.prompt_frame,text='AIで世界の説明を具体化',command=lambda:self.refine_street_prompt(self.prompt_input)).pack(anchor='w',pady=(0,6))
        ttk.Label(self.prompt_frame,text='一括JSONから世界名・季節・現地時刻を読み込みます。準備と照明ループの時間はこの画面で指定します。',
                  style='Muted.TLabel',wraplength=920).pack(anchor='w')
        if self.demo:
            ttk.Label(content, text='動作確認用（外部APIは呼びません）', style='Muted.TLabel').pack(anchor='w')
        self.create_button = self.button(self.body, '次へ', self.create, True)
        self.auto_create_button = self.auto_queue_button(self.body, lambda: self.create(auto=True))
        self.auto_create_button.pack_forget()
        self.button(self.body, '戻る', self.menu)
        self.fields['world_name'].focus_set()
        self.update_model_picker()
        if not self.demo:
            self.refresh_models()

    def update_input_method(self):
        prompt=self.input_method.get()=='prompt'
        if prompt:
            self.prompt_frame.pack(fill='both',expand=True,pady=(0,12))
            self.reveal_atlas_options()
            self.auto_create_button.pack(after=self.create_button, anchor='w', pady=4)
        else:
            self.prompt_frame.pack_forget()
            self.auto_create_button.pack_forget()
        self.create_button.configure(text='内容を確認する' if prompt else '次へ')

    def reveal_atlas_options(self):
        if self.screen=='setup':
            self.window.update_idletasks()
            bounds=self.setup_canvas.bbox('all')
            if bounds and bounds[3]>0:
                self.setup_canvas.yview_moveto(max(0,self.prompt_frame.winfo_y()-8)/bounds[3])
        if not self.atlas_fields['season'].get():self.atlas_fields['season'].focus_set()
        elif not self.atlas_fields['time'].get():self.atlas_fields['time'].focus_set()

    def atlas_prompt_options(self,parent,values=None):
        values=values or {}
        row=ttk.Frame(parent);row.pack(fill='x',pady=5)
        self.atlas_fields={}
        for column,(key,label,value) in enumerate([
                ('season','世界の季節',SEASONS.get(values.get('season'),'')),
                ('time','現地時刻（HH:MM）',values.get('time','')),
                ('reference_place','照明の基準地点（空欄で自動）',values.get('reference_place','')),
                ('date','日付（任意・YYYY-MM-DD）',values.get('date',''))]):
            ttk.Label(row,text=label).grid(row=0,column=column,sticky='w',padx=(0,12))
            widget=ttk.Combobox(row,values=list(SEASONS.values()),state='readonly',width=8) if key=='season' else ttk.Entry(row,width=19)
            if key=='season':widget.set(value)
            else:widget.insert(0,value)
            widget.grid(row=1,column=column,sticky='ew',padx=(0,12),pady=5)
            self.atlas_fields[key]=widget
        ttk.Label(parent,text='英文だけの場合は季節と時刻を入力してください。日付は空欄なら指定季節から選びます。\n基準地点を空欄にすると英文からGPTで選びます。JSONにプラハ以外の基準地点があれば、その地点を使います。',
                  style='Muted.TLabel',wraplength=920).pack(anchor='w')

    def atlas_prompt_conditions(self):
        from streetlab.atlas_prompt_input import conditions
        return conditions({key:widget.get() for key,widget in self.atlas_fields.items()})

    def existing_setup(self):
        if not hasattr(self, 'source_path'):
            self.source_path = tk.StringVar(self.window)
            self.test_minutes = tk.StringVar(self.window, '5')
            self.test_sky_minutes = tk.StringVar(self.window, '30')
            self.test_model = tk.StringVar(self.window, '')
        self.current = None
        self.summary.configure(text='')
        self.page('existing_setup', '生成済みの世界を使う')
        ttk.Label(self.body, text='世界を選ぶと、既存の清掃・消灯処理から照明ループまで自動で進めます。',
                  style='Muted.TLabel', wraplength=900).pack(anchor='w', pady=(0, 22))
        ttk.Label(self.body, text='世界のファイル（テクスチャ付きGLB）').pack(anchor='w')
        row = ttk.Frame(self.body)
        row.pack(fill='x', pady=(6, 20))
        ttk.Entry(row, textvariable=self.source_path, state='readonly').pack(side='left', fill='x', expand=True, padx=(0, 12))
        self.button(row, '世界を選ぶ', self.choose_source).pack(side='right')
        times = ttk.Frame(self.body)
        times.pack(fill='x', pady=(0, 18))
        for column, (label, variable) in enumerate([
                ('準備全体の時間上限（分）', self.test_sky_minutes), ('照明ループの時間（分）', self.test_minutes)]):
            ttk.Label(times, text=label).grid(row=0, column=column, sticky='w', padx=(0, 35))
            ttk.Entry(times, textvariable=variable, width=14).grid(row=1, column=column, sticky='w', pady=(6, 0), padx=(0, 35))
        ttk.Label(self.body, text='評価モデル').pack(anchor='w')
        self.choices = {}
        model_row = ttk.Frame(self.body)
        model_row.pack(fill='x', pady=(6, 4))
        self.test_model_combo = ttk.Combobox(model_row, textvariable=self.test_model, values=[],
                                            width=38, state='readonly', height=15)
        self.test_model_combo.pack(side='left')
        self.test_model_combo.bind('<<ComboboxSelected>>', lambda _event: self.update_model_picker())
        self.model_refresh = ttk.Button(model_row, text='一覧を更新', command=self.refresh_models)
        self.model_refresh.pack(side='left', padx=(12, 0))
        self.model_message = tk.StringVar(self.window)
        ttk.Label(self.body, textvariable=self.model_message, style='Muted.TLabel', wraplength=900).pack(anchor='w', pady=(0, 12))
        ttk.Label(self.body, text='AtlasのAPIキーは不要です。清掃・評価にはHPC接続を使います。\n'
                  '照明条件は世界の保存済み設定を引き継ぎ、設定がなければ既定のプラハ・日時を使います。',
                  style='Muted.TLabel', wraplength=900).pack(anchor='w', pady=(0, 15))
        ttk.Label(self.body, text='空・道と視点を共通の時間内で準備します。未完の追加確認を省略し、保存・初期撮影後に照明ループへ進みます。',
                  style='Muted.TLabel', wraplength=900).pack(anchor='w', pady=(0, 10))
        self.existing_start = self.button(self.body, '自動処理を開始', self.begin_existing, True)
        self.button(self.body, '実行一覧', self.catalogue)
        self.button(self.body, '戻る', self.setup)
        self.update_model_picker()
        self.refresh_models()

    def refresh_models(self):
        """GET only, on a background thread; never freezes the native window."""
        if self.model_loading or self.demo:
            return
        self.model_loading, self.model_error = True, ''
        self.update_model_picker()
        loader = fetch_model_choices
        def work():
            try:
                self.model_events.put((loader(), ''))
            except Exception as error:
                message = str(error) if isinstance(error, (ValueError, backend.PipelineError)) else '照明APIの登録一覧を取得できませんでした。接続設定を確認してください。'
                self.model_events.put((None, message))
        threading.Thread(target=work, daemon=True).start()

    def poll_model_choices(self):
        try:
            while True:
                value, error = self.model_events.get_nowait()
                self.model_loading = False
                self.model_error = error
                # A failed refresh must not present stale entries as currently confirmed.
                self.model_catalogue = value if not error else None
                self.update_model_picker()
        except queue.Empty:
            pass

    def update_model_picker(self):
        if self.screen == 'review' and not self.current['settings'].get('existing_source'):
            current = self.current['settings'].get('lighting_model', '')
            available = self.model_catalogue['choices'] if self.model_catalogue else {}
            options = tuple(dict.fromkeys([current, *available])) if current else tuple(available)
            model = self.review_fields['lighting_model']
            model.configure(values=options)
            if model.get() not in options:
                model.set(current)
            self.model_refresh.configure(state='disabled' if self.model_loading else 'normal')
            self.model_message.set('利用できる評価モデルを確認しています…' if self.model_loading else self.model_error)
            return
        if self.screen not in {'setup', 'existing_setup'}:
            return
        existing = self.screen == 'existing_setup'
        combo = self.test_model_combo if existing else self.model
        options = self.model_catalogue['choices'] if self.model_catalogue else (model_choices()[0] if self.demo else {})
        previous = combo.get()
        if existing:
            self.choices = dict(options)
        else:
            self.model_options = dict(options)
        combo.configure(values=list(options))
        changed = previous and previous not in options
        if not previous and options:
            combo.set(self.model_catalogue['selected'] if self.model_catalogue else next(iter(options)))
        elif changed:
            combo.set('')
        valid = combo.get() in options and not self.model_loading
        button = self.existing_start if existing else self.create_button
        button.configure(state='normal' if valid else 'disabled')
        if not existing and hasattr(self, 'auto_create_button'):
            self.auto_create_button.configure(state='normal' if valid else 'disabled')
        self.model_refresh.configure(state='disabled' if self.model_loading else 'normal')
        if self.model_loading:
            message = '利用できる評価モデルを確認しています…'
        elif self.model_error:
            message = self.model_error + ' 「一覧を更新」で再試行できます。'
        elif self.demo:
            message = ''
        elif changed:
            message = '前の指定は現在の登録一覧にありません。モデルを選び直してください。'
        elif self.model_catalogue:
            message = f'利用できる評価モデル：{len(options)}件'
        else:
            message = '「一覧を更新」でHPCの登録モデルを取得してください。'
        self.model_message.set(message)

    def choose_source(self):
        filename = filedialog.askopenfilename(parent=self.window, title='生成済みの世界を選択',
                    initialdir=str(backend.ROOT / 'outputs'), filetypes=[('テクスチャ付きGLB', '*.glb')])
        if filename:
            self.source_path.set(filename)

    def begin_existing(self):
        from streetlab.existing_world_studio import create_existing

        source, minutes = self.source_path.get(), self.test_minutes.get()
        sky_minutes = self.test_sky_minutes.get()
        model = self.choices.get(self.test_model.get(), self.test_model.get())
        if self.model_loading or not self.model_catalogue or model not in self.model_catalogue['choices']:
            self.notice.set('HPCの登録一覧を更新し、評価モデルを選んでください。')
            return
        def begin():
            state = create_existing(self.studio, source, minutes, model, sky_minutes=sky_minutes)
            return self.studio.enqueue(state['id'], 'generate', {})
        self.submit(begin, self.created)

    def review_existing(self):
        self.page('review', '処理の再開')
        settings = self.current['settings']
        ttk.Label(self.body, text=Path(settings['existing_source']).name, wraplength=900).pack(anchor='w', pady=15)
        ttk.Label(self.body, text=f"準備全体：上限 {settings.get('sky_minutes', 20):g} 分　照明：{settings['minutes']:g} 分　評価モデル：{settings['lighting_model']}").pack(anchor='w', pady=15)
        self.button(self.body, '自動処理を再開', lambda: self.start('generate'), True)
        self.button(self.body, '時間の上限を変更', self.edit_time_limits)
        self.button(self.body, '別の世界を選ぶ', self.existing_setup)

    def auto_queue_button(self, parent, command):
        text = '確認なしで待ち行列に追加'
        if not self.demo:
            text += '（Atlasクレジット使用）'
        return self.button(parent, text, command)

    def create(self, *, auto=False):
        data = {key: field.get() for key, field in self.fields.items()}
        method = self.input_method.get()
        model = self.model.get().strip()
        if not self.demo and (self.model_loading or not self.model_catalogue or model not in self.model_catalogue['choices']):
            self.notice.set('HPCの登録一覧を更新し、評価モデルを選んでください。')
            return
        data.update(mode='demo' if self.demo else 'live', input_method=method,
                    chat_mode='hpc' if method == 'conversation' and not self.demo else 'guided',
                    lighting_model=self.model_options.get(model, model))
        if method=='prompt':
            data['prompt']=self.prompt_input.get('1.0','end').strip()
            if not data['prompt'] or len(data['prompt'])>64000:
                self.notice.set('英文またはWindows一括JSONを入力してください。')
                return
            try:
                from streetlab.atlas_prompt_input import conditions,prompt_text,handoff
                if data['prompt'].lstrip('\ufeff').startswith('{'):
                    reference_place=self.atlas_fields['reference_place'].get().strip()
                    data.update(handoff(data['prompt']))
                    if reference_place:
                        data['prompt_conditions']=conditions(data['prompt_conditions']|{'reference_place':reference_place})
                    backend.validate_settings(data)
                    self.fields['world_name'].delete(0,'end')
                    self.fields['world_name'].insert(0,data['world_name'])
                    for key,widget in self.atlas_fields.items():
                        value=data['prompt_conditions'].get(key,'')
                        if key=='season':widget.set(SEASONS[value])
                        else:widget.delete(0,'end');widget.insert(0,value)
                    self.prompt_input.delete('1.0','end');self.prompt_input.insert('1.0',data['prompt'])
                else:
                    data['prompt']=prompt_text(data['prompt'])
                    data['prompt_conditions']=self.atlas_prompt_conditions()
            except ValueError as exc:
                self.notice.set(str(exc));self.reveal_atlas_options();return
        def operation():
            state=self.studio.create(data)
            if method=='prompt':
                state=self.studio.enqueue(state['id'], 'auto' if auto else 'prepare', {'confirm_paid': auto})
            return state
        self.submit(operation, self.created)

    def created(self, state):
        self.current = state
        self.render()
        try:
            backend.save(self.last_session, {'id': state['id']})
        except OSError:
            if not state.get('error'):
                self.notice.set('この世界は表示できます。最後に開いた世界の記録を保存できませんでした。')

    def resume(self):
        self.submit(lambda: self.studio.state(backend.read(self.last_session)['id']), self.created)

    def submit(self, operation, callback=None):
        if self.pending:
            self.notice.set('別の操作を処理中です。終わってからもう一度押してください。')
            return
        self.pending = True
        self.notice.set('処理しています…')
        def work():
            try:
                self.events.put((callback or self.received, operation(), None))
            except Exception as exc:
                # Provider bodies may include credentials; show only our validation errors.
                message = str(exc) if isinstance(exc, ValueError) else f'処理できませんでした（{type(exc).__name__}）。接続・設定を確認してください。'
                self.events.put((None, None, message))
        threading.Thread(target=work, daemon=True).start()

    def received(self, state):
        self.current = state
        self.render()

    def render(self):
        state = self.current
        settings = state['settings']
        self.summary.configure(text=settings.get('world_name', settings.get('name', '')))
        if state['status'] == 'queued':
            self.queued()
        elif state['status'] in backend.BUSY:
            self.progress()
        elif state.get('recovery') and state['status'] in {'prepared','error','interrupted','cancelled'}:
            self.recovery_page()
        elif state['status'] == 'prepared':
            self.review()
        elif state['status'] == 'ready':
            self.ready()
        else:
            self.conversation()
        if state.get('error'):
            self.notice.set(state['error'])
        if state['status'] in LOG_STATUSES:
            self.error_log_button.pack(side='bottom', anchor='w', padx=35, pady=4)

    def show_current_error_log(self):
        if self.current:
            self.show_error_log(self.current['id'])

    def show_error_log(self, identifier):
        from streetlab.studio_logs import LogWindow
        window = tk.Toplevel(self.window)
        window.transient(self.window)
        LogWindow(window, self.studio.directory(identifier))

    def conversation(self):
        if self.current['settings'].get('existing_source'):
            return self.review_existing()
        if self.current['settings'].get('input_method') == 'prompt':
            return self.prompt()
        if self.current['settings'].get('input_method') == 'direct':
            return self.direct()
        if self.current['settings'].get('input_method') == 'voice':
            return self.voice_page()
        self.page('conversation', '入力', 'どんな世界に行ってみたいですか？ 景色や雰囲気を自由に書いてください。')
        history = self.text(self.body, 12)
        for message in self.current['messages']:
            history.insert('end', ('あなた' if message['role'] == 'user' else 'AI') + '\n' + message['content'] + '\n\n')
        history.configure(state='disabled')
        history.see('end')
        self.input = tk.Text(self.body, height=3, bg=PANEL, fg=TEXT, insertbackground=TEXT,
                             relief='flat', font=('Yu Gothic UI', 12), padx=12, pady=10, wrap='word')
        self.input.pack(fill='x', pady=8)
        self.input.bind('<Control-Return>', lambda _event: self.send())
        row = ttk.Frame(self.body)
        row.pack(fill='x')
        self.button(row, '送信（Ctrl + Enter）', self.send, True).pack(side='left')
        self.button(row, '条件を確認する  →', lambda: self.start('prepare')).pack(side='right')
        self.auto_queue_button(self.body, self.queue_conversation)
        self.button(self.body, '一覧へ', self.catalogue)
        self.button(self.body, '文章をまとめて入力', self.direct)
        self.input.focus_set()

    def recovery_page(self):
        self.page('recovery','再開する方法')
        recovery=self.current['recovery']
        ttk.Label(self.body,text='どちらも生成済みの世界を使います。Atlasの世界生成・GLB変換は行いません。',
                  wraplength=920,style='Muted.TLabel').pack(anchor='w',pady=14)
        ttk.Label(self.body,text=recovery['resume_text'],wraplength=920).pack(anchor='w',pady=(20,8))
        self.button(self.body,'途中から再開（おすすめ）',lambda:self.start_recovery('resume'),True)
        self.button(self.body, '時間の上限を変更', self.edit_time_limits)
        ttk.Label(self.body,text=recovery['restart_text'],wraplength=920).pack(anchor='w',pady=(25,8))
        self.button(self.body,'準備・ループをやり直す',lambda:self.start_recovery('restart'))
        if self.current.get('can_skip_preparation'):
            self.button(self.body, '準備をスキップして照明へ', self.skip_preparation)
        self.button(self.body, '時刻を変えて照明ループ', self.relight_page)
        ttk.Label(self.body,text='HPCと照明APIによる処理は実行します。やり直しでは、前の結果を残して別の保存先を作ります。',
                  wraplength=920,style='Muted.TLabel').pack(anchor='w',pady=20)
        self.button(self.body,'一覧へ',self.catalogue)

    def start_recovery(self,mode):
        identifier=self.current['id']
        self.submit(lambda:self.studio.enqueue(identifier,'generate',{'recovery_mode':mode}))

    def skip_preparation(self):
        identifier = self.current['id']
        self.submit(lambda: self.studio.skip_preparation(identifier))

    def edit_time_limits(self):
        identifier = self.current['id']
        settings = self.current['settings']
        dialog = tk.Toplevel(self.window)
        dialog.title('時間の上限を変更')
        dialog.transient(self.window)
        dialog.configure(bg=BG)
        dialog.resizable(False, False)
        form = ttk.Frame(dialog, padding=20)
        form.pack(fill='both', expand=True)
        ttk.Label(form, text='合計の上限を分で入力してください。実行済みの時間は引き継ぎます。',
                  style='Muted.TLabel').grid(row=0, column=0, columnspan=2, sticky='w', pady=(0, 12))
        entries = []
        for index, (label, value) in enumerate((
                ('準備全体（分）', settings.get('preparation_minutes', settings.get('sky_minutes', 20))),
                ('照明ループ（分）', settings['minutes'])), start=1):
            ttk.Label(form, text=label).grid(row=index, column=0, sticky='w', pady=4)
            entry = ttk.Entry(form, width=12)
            entry.insert(0, f'{value:g}')
            entry.grid(row=index, column=1, sticky='w', padx=(12, 0), pady=4)
            entries.append(entry)
        error = tk.StringVar(dialog)
        ttk.Label(form, textvariable=error, wraplength=430).grid(row=3, column=0, columnspan=2, sticky='w', pady=4)

        def apply(_event=None):
            try:
                state = self.studio.set_time_limits(identifier, entries[0].get(), entries[1].get())
            except ValueError as exc:
                error.set(str(exc))
                return
            except OSError:
                error.set('時間の上限を保存できませんでした。')
                return
            dialog.destroy()
            if self.current and self.current['id'] == identifier:
                changed = self.current['status'] != state['status']
                self.current = state
                if changed or self.screen == 'review':
                    self.render()
                elif self.screen == 'progress':
                    self.update_progress()
            self.notice.set('時間の上限を更新しました。')

        ttk.Button(form, text='適用', style='Accent.TButton', command=apply).grid(row=4, column=0, sticky='w')
        ttk.Button(form, text='閉じる', command=dialog.destroy).grid(row=4, column=1, sticky='w')
        dialog.bind('<Return>', apply)
        dialog.bind('<Escape>', lambda _event: dialog.destroy())
        dialog.grab_set()
        entries[0].focus_set()
        entries[0].selection_range(0, 'end')

    def relight_page(self):
        self.page('relight', '時刻を変えて照明ループ',
                  '生成済みの世界を使い、指定した時刻の照明結果を別の世界として保存します。')
        ttk.Label(self.body, text='現地時刻（HH:MM）').pack(anchor='w')
        entry = ttk.Entry(self.body, width=12)
        entry.insert(0, '12:00')
        entry.pack(anchor='w', pady=(6, 20))
        entry.focus_set()
        entry.selection_range(0, 'end')
        identifier = self.current['id']

        def start():
            clock = entry.get()
            self.submit(lambda: self.studio.queue_relight(identifier, clock), self.created)

        self.button(self.body, '照明ループを開始', start, True)
        self.button(self.body, '戻る', self.render)

    def voice_page(self):
        from streetlab.desktop_voice import devices

        self.page('voice', '会話', 'PCのマイクでAIと話してください。世界の様子・季節・時間帯を一緒に決めます。')
        self.voice_history = self.text(self.body, 10)
        self.refresh_voice_history()
        row = ttk.Frame(self.body)
        row.pack(fill='x', pady=8)
        try:
            rows = devices()
        except ValueError as exc:
            rows = []
            self.notice.set(str(exc))
        for column, (label, kind) in enumerate([('マイク', 'input'), ('スピーカー', 'output')]):
            choices = {'Windowsの既定': None}
            choices.update({f"{device['name']} ({device['id']})": device['id'] for device in rows if device[kind]})
            ttk.Label(row, text=label).grid(row=0, column=column, sticky='w', padx=(0, 20))
            combo = ttk.Combobox(row, values=list(choices), state='readonly', width=38)
            combo.set('Windowsの既定')
            combo.grid(row=1, column=column, sticky='ew', padx=(0, 20), pady=6)
            setattr(self, 'voice_' + kind, (combo, choices))
        ttk.Label(self.body, text='音声はOpenAIへ送信します。話した内容を文字で保存します。ヘッドホンの使用をおすすめします。',
                  style='Muted.TLabel', wraplength=920).pack(anchor='w', pady=6)
        self.voice_status = ttk.Label(self.body, text='会話を開始するとマイクが有効になります。', style='Muted.TLabel')
        self.voice_status.pack(anchor='w', pady=5)
        buttons = ttk.Frame(self.body)
        buttons.pack(fill='x')
        self.voice_begin_button = self.button(buttons, '会話を開始', self.begin_voice, True)
        self.voice_begin_button.pack(side='left', padx=(0, 10))
        self.voice_stop_button = self.button(buttons, '会話を停止', self.stop_voice)
        self.voice_stop_button.pack(side='left')
        self.button(self.body, '内容を確認する', self.finish_voice)
        self.auto_queue_button(self.body, lambda: self.finish_voice('auto'))
        self.button(self.body, '一覧へ', self.catalogue)
        self.voice_buttons()

    def refresh_voice_history(self):
        self.voice_history.configure(state='normal')
        self.voice_history.delete('1.0', 'end')
        for message in self.current['messages']:
            self.voice_history.insert('end', ('あなた' if message['role'] == 'user' else 'AI') + '\n' + message['content'] + '\n\n')
        self.voice_history.configure(state='disabled')
        self.voice_history.see('end')

    def voice_buttons(self):
        if self.screen != 'voice':
            return
        active = bool(self.live_voice and self.live_voice.running)
        self.voice_begin_button.configure(state='disabled' if active else 'normal')
        self.voice_stop_button.configure(state='normal' if active else 'disabled')
        for combo, _ in (self.voice_input, self.voice_output):
            combo.configure(state='disabled' if active else 'readonly')

    def begin_voice(self):
        from streetlab.desktop_voice import LiveConversation

        if self.pending or (self.live_voice and self.live_voice.running):
            return
        self.update_voice()
        microphone = self.voice_input[1][self.voice_input[0].get()]
        speaker = self.voice_output[1][self.voice_output[0].get()]
        live = LiveConversation(self.current['messages'], microphone, speaker)
        self.voice_identifier = self.current['id']
        self.voice_error = self.voice_finish_requested = False
        try:
            live.start()
        except ValueError as exc:
            self.notice.set(str(exc))
            return
        self.live_voice = live
        self.notice.set('')
        self.voice_status.configure(text='音声APIに接続しています…')
        self.voice_buttons()

    def stop_voice(self):
        if self.live_voice and self.live_voice.running:
            self.live_voice.stop()
            if self.screen == 'voice':
                self.voice_status.configure(text='会話を停止し、最後の文字記録を受け取っています…')

    def finish_voice(self, action='prepare'):
        if self.pending:
            return
        if self.live_voice and self.live_voice.running:
            self.voice_finish_requested = action
            self.stop_voice()
        else:
            self.update_voice()
            self.prepare_voice(action)

    def prepare_voice(self, action='prepare'):
        if not any(m['role'] == 'user' and m['content'].strip() for m in self.current['messages']):
            self.notice.set('会話を開始して、どんな世界に行きたいか話してください。')
            return
        self.start(action)

    def update_voice(self):
        live = self.live_voice
        if live is None:
            return
        fragments, closed = [], None
        while True:
            try:
                event = live.events.get_nowait()
            except queue.Empty:
                break
            if event['type'] == 'transcript':
                fragments.append(event)
            elif event['type'] == 'ready' and self.screen == 'voice':
                self.voice_status.configure(text='会話中・マイク送信中です。')
            elif event['type'] == 'error':
                self.voice_error = True
                self.notice.set(event['message'])
            elif event['type'] == 'closed':
                closed = event
        if fragments:
            try:
                state = self.studio.voice_fragments(self.voice_identifier, live.run_id, fragments)
                if self.current and self.current['id'] == self.voice_identifier:
                    self.current = state
                    if self.screen == 'voice':
                        self.refresh_voice_history()
            except (OSError, ValueError):
                self.voice_error = True
                live.stop()
                self.notice.set('会話の文字記録を保存できませんでした。保存先を確認してください。')
        if closed is not None:
            self.live_voice = None
            if self.screen == 'voice':
                self.voice_status.configure(text='会話が停止しました。マイクは送信していません。')
            self.voice_buttons()
            if self.voice_close_requested:
                self.voice_close_requested = False
                self.close()
                return
            if self.voice_finish_requested:
                action = self.voice_finish_requested
                self.voice_finish_requested = False
                if not self.voice_error and closed['finalized'] and self.screen == 'voice':
                    self.prepare_voice(action)
        self.voice_buttons()

    def direct(self):
        self.page('direct', '入力', '世界の様子・季節・時間帯を入力してください。国や都市名は任意です。')
        self.input = self.text(self.body, 15)
        previous = [message['content'] for message in self.current['messages'] if message['role'] == 'user']
        if previous:
            self.input.insert('1.0', previous[-1])
        self.button(self.body, '内容を確認する', self.prepare_direct, True)
        self.auto_queue_button(self.body, lambda: self.prepare_direct(auto=True))
        self.button(self.body, '一覧へ', self.catalogue)

    def add_street_geometry(self,widget):
        from streetlab.atlas_inputs import add_street_geometry
        import json
        try:
            text=widget.get('1.0','end').strip()
            suffix=(backend.ROOT/'config/marble_lighting.txt').read_text(encoding='utf-8-sig')
            if text.lstrip().startswith('{'):
                from streetlab.atlas_prompt_input import handoff
                handoff(text)
                bundle=json.loads(text)
                bundle['atlas_prompt_en']=add_street_geometry(bundle['atlas_prompt_en'],suffix)
                text=json.dumps(bundle,ensure_ascii=False,indent=2)
            else:text=add_street_geometry(text,suffix)
            if len(text)>64000:raise ValueError('構造の追加後の入力が長すぎます。')
            if not text.startswith('{') and len(text)>12000:raise ValueError('構造の追加後の英文が12000文字を超えます。')
            widget.delete('1.0','end');widget.insert('1.0',text)
            self.notice.set('小道の前後・左右・頭上の指定を追加しました。内容確認後につくるを押してください。')
        except (ValueError,OSError,KeyError) as error:
            self.notice.set(str(error) if isinstance(error,ValueError) else '英文を読み取れません。')

    def refine_street_prompt(self,widget):
        if getattr(self,'demo',False):self.notice.set('動作確認モードでは外部APIを呼びません。');return
        import json
        from streetlab.atlas_prompt_refiner import refine
        before=widget.get('1.0','end').strip()
        bundle=None
        try:
            if before.startswith('{'):
                from streetlab.atlas_prompt_input import handoff
                handoff(before)
                bundle=json.loads(before)
            prompt=bundle['atlas_prompt_en'] if bundle is not None else before
            if not prompt:raise ValueError('先に固定照明文付きの英文を入力してください。')
        except (ValueError,KeyError) as exc:self.notice.set(str(exc));return
        def operation():
            revised=refine(prompt)
            if bundle is None:return revised
            result=dict(bundle);result['atlas_prompt_en']=revised
            return json.dumps(result,ensure_ascii=False,indent=2)
        def applied(revised):
            if widget.get('1.0','end').strip()!=before:
                self.notice.set('詳細化中に入力が編集されたため、現在の文を保持しました。詳細化の結果は制作記録に保存されています。')
                return
            widget.delete('1.0','end');widget.insert('1.0',revised)
            self.notice.set('世界の説明を具体化しました。内容を確認してから進めてください。')
        self.submit(operation,applied)

    def prompt(self):
        direct=self.current['settings'].get('prompt_mode')=='atlas_ready'
        self.page('prompt','プロンプト','③の固定照明文付き英文を貼ってください。' if direct else
                  '世界の様子・季節・時間帯を含めた文章を貼り付けてください。')
        if direct:self.atlas_prompt_options(self.body,self.current['settings']['prompt_conditions'])
        self.input=self.text(self.body,9 if direct else 15)
        previous=[message['content'] for message in self.current['messages'] if message['role']=='user']
        if previous:self.input.insert('1.0',previous[-1])
        if direct and not self.demo:self.button(self.body,'AIで世界の説明を具体化',lambda:self.refine_street_prompt(self.input))
        self.button(self.body,'内容を確認する',self.prepare_direct,True)
        self.auto_queue_button(self.body, lambda: self.prepare_direct(auto=True))
        self.button(self.body,'一覧へ',self.catalogue)

    def prepare_direct(self, *, auto=False):
        identifier, text = self.current['id'], self.input.get('1.0', 'end').strip()
        direct=self.current['settings'].get('prompt_mode')=='atlas_ready'
        try:values=self.atlas_prompt_conditions() if direct else None
        except ValueError as exc:self.notice.set(str(exc));return
        def operation():
            if direct:self.studio.input(identifier,text,values)
            else:self.studio.input(identifier, text)
            return self.studio.enqueue(identifier, 'auto' if auto else 'prepare', {'confirm_paid': auto})
        self.submit(operation)

    def send(self):
        if self.pending:
            return
        text = self.input.get('1.0', 'end').strip()
        if text:
            identifier = self.current['id']
            self.submit(lambda: self.studio.chat(identifier, text))

    def queue_conversation(self):
        identifier = self.current['id']
        text = self.input.get('1.0', 'end').strip()

        def operation():
            if text:
                self.studio.input(identifier, text)
            return self.studio.enqueue(identifier, 'auto', {'confirm_paid': True})

        self.submit(operation)

    def start(self, action):
        if self.current['settings'].get('existing_source'):
            identifier = self.current['id']
            def resume_existing():
                self.studio.reopen(identifier)
                return self.studio.enqueue(identifier, 'generate', {})
            self.submit(resume_existing)
            return
        # The explicit create click follows the review and credit-use notice.
        data = {'confirm_paid': True} if action in {'generate', 'auto'} else {}
        if action == 'generate' and self.screen == 'review':
            review = {name: field.get().strip() for name, field in self.review_fields.items()}
            edited = {name: value for name, value in review.items()
                      if value != self.current['settings'].get(name, '')}
            if edited:
                data['review_settings'] = edited
        identifier = self.current['id']
        self.submit(lambda: self.studio.enqueue(identifier, action, data))

    def review_settings_form(self, parent, settings):
        form = ttk.Frame(parent)
        form.pack(fill='x', pady=(0, 12))
        form.columnconfigure(1, weight=1)
        name = ttk.Entry(form)
        name.insert(0, settings.get('world_name', settings.get('name', '')))
        model_row = ttk.Frame(form)
        model = ttk.Combobox(model_row, state='readonly', height=15)
        model.set(settings.get('lighting_model', ''))
        model.pack(side='left', fill='x', expand=True)
        self.model_refresh = ttk.Button(model_row, text='一覧を更新', command=self.refresh_models)
        self.review_fields = {'world_name': name, 'lighting_model': model}
        rows = [('世界の名前', name), ('評価モデル', model_row)]
        if settings['mode'] != 'demo':
            self.model_refresh.pack(side='left', padx=(12, 0))
            key = ttk.Entry(form, show='●')
            self.review_fields['api_key'] = key
            rows.append(('Atlas APIキー（変更時のみ入力）', key))
        for row, (label, widget) in enumerate(rows):
            ttk.Label(form, text=label).grid(row=row, column=0, sticky='w', padx=(0, 16), pady=5)
            widget.grid(row=row, column=1, sticky='ew', pady=5)
        self.model_message = tk.StringVar(self.window)
        ttk.Label(form, textvariable=self.model_message, style='Muted.TLabel', wraplength=540).grid(
            row=len(rows), column=1, sticky='w')
        self.update_model_picker()
        if settings['mode'] != 'demo' and not self.model_catalogue and not self.model_error:
            self.refresh_models()

    def review(self):
        if self.current['settings'].get('existing_source'):
            return self.review_existing()
        self.page('review', '内容の確認')
        footer = ttk.Frame(self.body)
        footer.pack(side='bottom', fill='x')
        region = ttk.Frame(self.body)
        region.pack(fill='both', expand=True)
        canvas = tk.Canvas(region, bg=BG, highlightthickness=0, height=1, yscrollincrement=1)
        scrollbar = ttk.Scrollbar(region, orient='vertical', command=canvas.yview)
        scrollbar.pack(side='right', fill='y')
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.pack(side='left', fill='both', expand=True)
        content = ttk.Frame(canvas)
        item = canvas.create_window((0, 0), window=content, anchor='nw')
        content.bind('<Configure>', lambda _event: canvas.configure(scrollregion=canvas.bbox(item)))
        settings = self.current['settings']
        self.review_settings_form(content, settings)

        c = self.current['conditions']
        ttk.Label(content, text=('AIで具体化したAtlasへ送る英文' if c.get('prompt_refined') else 'Atlasへ送る英文（形状・奥行きの指定を追加済み）' if c.get('structure_added') else 'Atlasへ送る英文') if self.current['settings'].get('prompt_mode')=='atlas_ready' else
                  '世界の内容' if self.current['settings'].get('input_method')=='prompt' else '会話の要約',
                  style='Muted.TLabel').pack(anchor='w', pady=(8, 0))
        ttk.Label(content, text=c['world_description'], font=('Yu Gothic UI', 15)).pack(anchor='w', pady=12)
        fallback = c.get('prompt_refinement_fallback')
        if fallback:
            reason = {'response_rejected': 'AIの補足を検証できなかったため',
                      'not_configured': 'AIの接続設定が見つからなかったため'}.get(fallback, 'AIから補足を取得できなかったため')
            result = '形状・奥行きの指定を追加しました。' if c.get('structure_added') else '元の説明を表示しています。'
            ttk.Label(content, text=reason + '、' + result, style='Muted.TLabel').pack(anchor='w',pady=(0,8))
        place = ('照明の基準地点：' if c.get('location_usage') == 'lighting_reference' else '') + c.get('location', '')
        period=None if self.current['settings'].get('prompt_mode')=='atlas_ready' else TIMES.get(c.get('time_of_day'), c.get('time_of_day'))
        ttk.Label(content, text='  /  '.join(str(x) for x in [place, SEASONS.get(c.get('season'), c.get('season')),
                  period, c.get('local_datetime')] if x)).pack(anchor='w', pady=8)
        if c.get('lighting_reference_source')=='prompt_reference_gpt':
            ttk.Label(content,text='英文からGPTで照明の基準地点を選びました。',style='Muted.TLabel').pack(anchor='w')
        elif c.get('lighting_reference_source')=='prompt_reference_default':
            fallback={
                'no_regional_cue':'英文から地域を絞れなかったため',
                'gpt_not_configured':'GPTのAPIキーが未設定のため',
                'gpt_unavailable':'GPTに問い合わせできなかったため',
                'gpt_invalid_reply':'GPTの回答を確認できなかったため',
                'suggestion_unresolved':'GPTが選んだ地点の地理情報を確認できなかったため',
            }.get(c.get('lighting_reference_fallback'),'基準地点を自動で決められなかったため')
            ttk.Label(content,text=fallback+'、既定の照明基準地点を使います。',style='Muted.TLabel').pack(anchor='w')
        demo = self.current['settings']['mode'] == 'demo'
        ttk.Label(content, text=f"準備全体：上限 {settings.get('sky_minutes', 20):g} 分　照明：{settings['minutes']:g} 分",
                  style='Muted.TLabel').pack(anchor='w', pady=20)
        if demo:
            ttk.Label(content, text='動作確認用の固定の街を準備します。', style='Muted.TLabel').pack(anchor='w')
        if not demo:
            try:
                from streetlab.atlas_budget import estimate
                request=backend.read(Path(self.current['conversation_dir'])/'marble_request.json')
                plan=estimate(request)
                cfg=request['atlas']
                walks=cfg.get('walk_rounds',0)*cfg.get('views_per_walk',6)
                roofs=cfg.get('roof_view_count',0)
                count=len(request.get('source_images') or [None])+cfg['view_count']+walks+roofs
                text=(f"アプリ内の予算上限：{plan['limit_credits']:,}クレジット　見積もり：{plan['planning_credits']:,}＋予備 {plan['reserve_credits']:,}"
                      f"\n候補は最大{count}枚（歩行先{walks}枚、屋根・上空{roofs}枚）。Atlasの利用可能残高はDeveloper Platformで確認できます。")
                ttk.Label(content,text=text,style='Muted.TLabel').pack(anchor='w',pady=6)
            except (OSError,ValueError,KeyError):pass
            ttk.Label(content, text='Atlasは画像・複数視点・3D再構成・GLB変換の各工程でクレジットを使用します。', style='Muted.TLabel').pack(anchor='w', pady=6)
        self.button(footer, 'つくる', lambda: self.start('generate'), True).pack(side='left', padx=(0, 12))
        self.button(footer, '変更する', self.conversation).pack(side='left')

        labels = content.winfo_children()

        def resize(event):
            canvas.itemconfigure(item, width=event.width)
            for label in labels:
                if isinstance(label, ttk.Label):
                    label.configure(wraplength=max(1, event.width - 12))

        def scroll(event):
            canvas.yview_scroll(-event.delta // 2, 'units')
            return 'break'

        canvas.bind('<Configure>', resize)
        for widget in (canvas, scrollbar, content, *labels):
            widget.bind('<MouseWheel>', scroll)

    def queued(self):
        self.page('queued', '待機中')
        self.queue_label = ttk.Label(self.body, font=('Yu Gothic UI', 18))
        self.queue_label.pack(anchor='w', pady=30)
        self.update_queue()
        self.button(self.body, '時間の上限を変更', self.edit_time_limits)
        self.button(self.body, '一覧へ', self.catalogue)
        self.button(self.body, '待ち行列', self.queue_page)
        self.button(self.body, '続けて別の世界を登録', self.setup)
        self.button(self.body, '待機を取り消す', lambda: self.submit(lambda: self.studio.cancel(self.current['id'])))

    def update_queue(self):
        position = self.current.get('queue_position')
        self.queue_label.configure(text=f'順番：{position} 番目' if position else '開始を待っています。')

    def progress(self):
        self.page('progress', '保存済み世界の処理中' if self.current.get('recovery_mode') else
                  '生成中' if self.current['status'] == 'generating' else '内容を確認中')
        self.phase = ttk.Label(self.body, font=('Yu Gothic UI', 18))
        self.phase.pack(anchor='w', pady=15)
        self.elapsed = ttk.Label(self.body, style='Muted.TLabel')
        self.elapsed.pack(anchor='w', pady=(0, 8))
        self.timing = ttk.Label(self.body, style='Muted.TLabel', wraplength=920)
        self.timing.pack(anchor='w', pady=(0, 12))
        ttk.Label(self.body, text='処理ログ', style='Muted.TLabel').pack(anchor='w', pady=(8, 6))
        self.log_updated = ttk.Label(self.body, style='Muted.TLabel')
        self.log_updated.pack(anchor='w', pady=(0, 6))
        frame = ttk.Frame(self.body)
        frame.pack(fill='both', expand=True, pady=(0, 12))
        self.activity_log = tk.Text(frame, height=12, bg=PANEL, fg=TEXT, insertbackground=TEXT,
                                    font=('Consolas', 11), wrap='word', relief='flat', padx=12, pady=12,
                                    state='disabled')
        scrollbar = ttk.Scrollbar(frame, command=self.activity_log.yview)
        self.activity_log.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side='right', fill='y')
        self.activity_log.pack(side='left', fill='both', expand=True)
        self.last_activity = None
        buttons = ttk.Frame(self.body)
        buttons.pack(fill='x')
        self.button(buttons, '処理を停止', lambda: self.submit(lambda: self.studio.cancel(self.current['id']))).pack(side='left', padx=(0, 12))
        self.skip_button = self.button(buttons, '準備をスキップして照明へ', self.skip_preparation)
        self.skip_button.pack(side='left', padx=(0, 12))
        self.button(buttons, '時間の上限を変更', self.edit_time_limits).pack(side='left', padx=(0, 12))
        self.button(buttons, '待ち行列', self.queue_page).pack(side='left', padx=(0, 12))
        self.button(buttons, '一覧へ', self.catalogue).pack(side='left')
        self.update_progress()

    def update_progress(self):
        state = self.current
        settings = state['settings']
        preparation_minutes = settings.get('preparation_minutes', settings.get('sky_minutes', 20))
        self.skip_button.configure(state='normal' if state.get('can_skip_preparation') else 'disabled')
        # Read detailed logs directly so existing workers need no restart.
        from streetlab import studio_logs
        try:
            stamp = Path(studio_logs.__file__).stat().st_mtime_ns
            if getattr(self, '_log_reader_stamp', stamp) != stamp:
                import importlib
                studio_logs = importlib.reload(studio_logs)
            self._log_reader_stamp = stamp
        except (OSError, ImportError, SyntaxError):
            pass
        try:
            details = studio_logs.progress_details(self.studio.directory(state['id']), state)
        except (OSError, ValueError, KeyError):
            details = {'records': [], 'updated_at': None, 'cleanup_summary': ''}
        self.phase.configure(text=details.get('phase_label') or backend.LABELS.get(state.get('phase'), '準備中'))
        seconds = max(0, int(backend.now() - state.get('started_at', backend.now())))
        self.elapsed.configure(text=f'経過時間：{seconds // 60} 分 {seconds % 60} 秒')
        note = '体験用の短縮進行です。Atlas・HPCへの通信は行いません。' if state['settings']['mode'] == 'demo' else {
            'extracting': 'AIがプロンプトから世界の様子・季節・時間帯を整理しています。'
                          if state['settings'].get('input_method')=='prompt' else
                          'AIが会話から世界の様子・季節・時間帯を整理しています。',
            'lighting_check': '照明の評価モデルを確認しています。',
            'weather': '照明に使う天気データを取得しています。',
            'atmosphere': '照明に使う大気データを外部サービスから取得しています。処理待ちの間はログが増えない場合があります。',
            'world': 'Atlasで世界を生成しています。',
            'mesh': '世界の3Dデータを書き出し・取得しています。',
        }.get(state.get('phase'), '工程が進むと、下のログに記録します。')
        if state.get('phase')=='extracting' and state['settings'].get('prompt_mode')=='atlas_ready':
            note='入力した英文を保存し、季節・現地時刻と照明の基準地点を確認しています。'
        note += f"\n時間の上限　準備 {preparation_minutes:g} 分 ／ 照明 {settings['minutes']:g} 分"
        if state.get('worker_running'):
            note += '\nPC側の処理プロセスは実行中です。'
        if state.get('preparation_skip_requested'):
            note += '\n準備のスキップを受け付けました。保存できる形状を使って照明へ進みます。'
        cleanup = details['cleanup_summary'] or state.get('cleanup_detail')
        if cleanup:
            note += '\n' + cleanup
        if state.get('phase') in {'cleanup','inventory','roads','initializing'} and state.get('build_dir'):
            build = Path(state['build_dir'])
            budget_file = build / 'preparation_budget.json'
            if not budget_file.is_file():budget_file=Path(state['build_dir'])/'sky_budget.json'
            try:
                budget = backend.read(budget_file) if budget_file.is_file() else {}
                if budget.get('status') == 'active':
                    from streetlab.work_clock import remaining
                    clock_path = build / 'preparation_clock.json'
                    clock = backend.read(clock_path) if clock_path.is_file() else {}
                    left = (remaining(clock, preparation_minutes * 60, backend.now()) if clock else
                            max(0, budget['deadline_at'] - backend.now()))
                    note += ('\n準備全体の時間上限まで：' + duration(left) if left else
                             '\n準備の時間上限に達しました。完了済みの結果で保存・初期撮影へ進みます。')
                elif budget.get('status')=='time_limit':
                    note+='\n準備の追加確認を終了しました。完了済みの結果を使い、保存・初期撮影へ進みます。'
            except (OSError, ValueError, KeyError):
                pass
        if state.get('phase') == 'lighting':
            note += '\n指定した照明ループの残り：' + duration(state.get('loop_remaining_seconds'))
        self.timing.configure(text=note)
        modified = details['updated_at'] or state.get('log_updated_at')
        self.log_updated.configure(text=('処理記録の更新：' + time.strftime('%H:%M:%S', time.localtime(modified)) +
                                        f'（{max(0, int(time.time() - modified))}秒前）')
                                   if modified else '')
        lines = list(details['records'])
        if not lines:
            for event in state.get('activity', []):
                stamp = time.strftime('%H:%M:%S', time.localtime(event['time'])) if event.get('time') else '記録'
                lines.append('[' + stamp + '] ' + event['message'])
        text = '\n'.join(lines) or '処理の開始を待っています。'
        if text != self.last_activity:
            at_bottom = self.activity_log.yview()[1] >= .99
            self.activity_log.configure(state='normal')
            self.activity_log.delete('1.0', 'end')
            self.activity_log.insert('1.0', text)
            self.activity_log.configure(state='disabled')
            if at_bottom:
                self.activity_log.see('end')
            self.last_activity = text

    def ready(self):
        lighting=self.current.get('lighting_progress_counts') or {}
        missing_audit=self.current.get('sky_audit_missing')
        sky_unverified=missing_audit or self.current.get('sky_verified') is False
        self.page('ready', '保存完了（空の確認は未完了）' if sky_unverified else
                  '保存完了（照明探索は途中）' if lighting.get('initial_only') else '完成')
        if lighting:
            ttk.Label(self.body,text=f'照明：画像判定 {lighting.get("image_judgments",0)}件・完了 {lighting.get("completed_rounds",0)}周',
                      style='Muted.TLabel',wraplength=920).pack(anchor='w',pady=10)
        if lighting.get('initial_only'):
            ttk.Label(self.body,text='初期設定の世界を表示します。途中の判定・画像は保存済みで、同じ制作から再開できます。',
                      style='Muted.TLabel',wraplength=920).pack(anchor='w',pady=10)
        if missing_audit:
            ttk.Label(self.body,text='空の残骸確認が未完了です。保存済みGLBから確認を再開できます。',
                      style='Muted.TLabel',wraplength=920).pack(anchor='w',pady=10)
        if lighting.get('initial_only') or missing_audit:
            self.button(self.body,'空の確認から再開' if missing_audit else '条件確認から続きを実行',
                        lambda:self.submit(lambda:self.studio.reopen(self.current['id'])))
        if self.current.get('preparation_time_limited'):
            ttk.Label(self.body, text='準備は指定時間に応じて追加確認を省略しました。内容は制作記録に保存しています。',
                      style='Muted.TLabel', wraplength=920).pack(anchor='w', pady=10)
        if self.current.get('manual_preparation_skip'):
            ttk.Label(self.body, text='準備をスキップしたため、空や道に未確認の部分があります。',
                      style='Muted.TLabel', wraplength=920).pack(anchor='w', pady=10)
        if self.current.get('sky_time_limited') and self.current.get('sky_verified') is not True:
            ttk.Label(self.body, text='空の処理は指定時間で終了しました。細部未確認の部分があります。',
                      style='Muted.TLabel', wraplength=920).pack(anchor='w', pady=10)
        if self.current['settings']['mode'] == 'demo':
            ttk.Label(self.body, text='動作確認用の固定の街です。会話の希望は街に反映していません。', style='Muted.TLabel').pack(anchor='w', pady=12)
        if self.current.get('recovery'):
            self.button(self.body, '時刻を変えて照明ループ', self.relight_page)
        self.viewer = None
        if self.current.get('evaluation_dir'):
            folder = self.current['evaluation_dir']
            self.evaluation_default = folder
            relative = Path(folder).resolve()
            if relative.is_relative_to(backend.ROOT):
                relative = relative.relative_to(backend.ROOT)
            backend.save(self.last_session.with_name('evaluation-default.json'), {'folder': str(relative)})
        if can_open_evaluation(self.current):
            self.button(self.body, 'A/B評価へ', self.open_ready_evaluation, True)
        else:
            self.pc_button = self.button(self.body, 'PCで入る', lambda: self.enter(False), True)
            self.vr_button = self.button(self.body, 'Questで入る', lambda: self.enter(True))
            self.viewer = ttk.Label(self.body, wraplength=920)
            self.viewer.pack(anchor='w', pady=25)
        if self.current['settings']['mode']=='live' and not self.current['settings'].get('existing_source'):
            self.button(self.body,'屋根の追加補修（初回にも上空視点あり）',self.roof_page)
        self.button(self.body, '一覧へ', self.catalogue)
        self.update_viewer()
        if self.current.get('recovery'):
            self.button(self.body,'再開・やり直しを選ぶ',self.recovery_page)

    def roof_page(self):
        self.page('roofs','屋根の追加補修')
        ttk.Label(self.body,text='新しい街路の生成には、初回から上空4視点を含めています。ここは、完成後も屋根に問題がある場合の追加補修です。同じ世界の上空画像を追加し、別の3Dへ再構成します。',
                  wraplength=920,style='Muted.TLabel').pack(anchor='w',pady=12)
        ttk.Label(self.body,text='Atlas APIキー（生成時と同じプロジェクト。入力済みなら空欄でOK）').pack(anchor='w')
        self.roof_key=ttk.Entry(self.body,show='●');self.roof_key.pack(fill='x',pady=8)
        ttk.Label(self.body,text='上空画像の生成、3D再構成、GLB変換はAtlasのクレジットを使用します。元の世界は残します。',
                  wraplength=920,style='Muted.TLabel').pack(anchor='w',pady=8)
        ttk.Label(self.body,text='追加のRefined再構成とGLB変換は約5,500クレジットです。初回分と合わせて10,000を超える場合は送信前に停止します。上空画像の追加だけで完成済み3Dが変わるわけではありません。',
                  wraplength=920,style='Muted.TLabel').pack(anchor='w',pady=8)
        self.roof_preview_button=self.button(self.body,'上空4視点を生成',lambda:self.start_roof_action('preview'),True)
        self.roof_open_button=self.button(self.body,'上空画像を確認する',lambda:self.open_roof_output('preview'))
        self.roof_rebuild_button=self.button(self.body,'屋根を補って3D化',lambda:self.start_roof_action('rebuild'))
        self.roof_folder_button=self.button(self.body,'補完したGLBの保存先を開く',lambda:self.open_roof_output('glb'))
        self.roof_stop_button=self.button(self.body,'上空処理を停止',lambda:self.submit(
            lambda:self.studio.cancel_roofs(self.current['id']),self.roof_received))
        self.roof_status=ttk.Label(self.body,wraplength=920);self.roof_status.pack(anchor='w',pady=16)
        self.button(self.body,'戻る',self.ready)
        self.update_roof_controls()

    def start_roof_action(self,action):
        if self.pending:return
        identifier=self.current['id'];key=self.roof_key.get()
        self.submit(lambda:self.studio.start_roofs(identifier,action,api_key=key),self.roof_received)

    def roof_received(self,state):
        if state:
            self.current=state;self.roof_page()

    def update_roof_controls(self):
        roof=self.current.get('roof',{});busy=roof.get('status')=='running'
        preview=bool(roof.get('preview') and Path(roof['preview']).is_file())
        glb=bool(roof.get('glb') and Path(roof['glb']).is_file())
        self.roof_preview_button.configure(state='disabled' if busy else 'normal')
        self.roof_rebuild_button.configure(state='normal' if preview and not busy else 'disabled')
        self.roof_open_button.configure(state='normal' if preview else 'disabled')
        self.roof_folder_button.configure(state='normal' if glb else 'disabled')
        self.roof_stop_button.configure(state='normal' if busy else 'disabled')
        labels={'starting':'上空処理を開始しています。','connection':'Atlasへの接続を確認しています。',
                'upper_views':'元画像の取得権限を確認し、上空4視点を生成・取得しています。',
                'reconstruction':'屋根を含む3Dを再構成・GLB変換しています。',
                'complete':'上空の処理が完了しました。'}
        text=roof.get('error') or labels.get(roof.get('phase'),'上空視点を生成すると、ここに進行状況を表示します。')
        if roof.get('error_code'):text+='\nエラー番号：'+roof['error_code']
        self.roof_status.configure(text=text)

    def open_roof_output(self,kind):
        roof=self.current.get('roof',{});path=Path(roof.get(kind,''))
        if not path.is_file():return
        if kind=='preview':
            import webbrowser
            webbrowser.open(path.resolve().as_uri())
        else:os.startfile(str(path.parent))

    def open_ready_evaluation(self):
        # Export checks the current display profile; old 2K sets remain untouched.
        identifier=self.current['id']
        def opened(state):
            if self.screen == 'ready' and self.current and self.current['id'] == identifier:
                self.evaluation_setup(state['evaluation_dir'], origin=identifier)
        self.submit(lambda:self.studio.export_evaluation(identifier),opened)

    def enter(self, vr):
        identifier = self.current['id']
        self.submit(lambda: self.studio.enter(identifier, vr=vr))

    def update_viewer(self):
        if self.viewer is None:
            return
        viewer = self.current.get('viewer') or {}
        busy = viewer.get('status') in {'starting', 'running'}
        for button in (self.vr_button, self.pc_button):
            button.configure(state='disabled' if busy else 'normal')
        self.viewer.configure(text=viewer.get('message') or ('Blenderを起動しています…' if viewer.get('status') == 'starting' else
                              '表示ウィンドウを閉じました。もう一度開けます。' if viewer.get('status') == 'closed' else ''))

    def queue_page(self):
        self.catalogue(only_queue=True)

    def catalogue(self, *, only_queue=False):
        self.current = None
        self.summary.configure(text='')
        self.only_queue = only_queue
        self.page('catalogue', '待ち行列' if only_queue else '世界の一覧')
        self.world_rows = {}
        self.table = ttk.Treeview(self.body, columns=('world', 'status', 'model', 'phase'), show='headings', selectmode='browse')
        for key, label, width in [('world', '世界の名前', 250), ('status', '状態', 300),
                                  ('model', '評価モデル', 180), ('phase', '処理内容', 220)]:
            self.table.heading(key, text=label)
            self.table.column(key, width=width, minwidth=90)
        self.table.pack(fill='both', expand=True, pady=18)
        self.table.bind('<<TreeviewSelect>>', lambda _event: self.selection_changed())
        self.table.bind('<Double-1>', lambda _event: self.open_selected())
        self.table.bind('<Return>', lambda _event: self.open_or_enter_selected())
        actions = ttk.Frame(self.body)
        actions.pack(fill='x')
        self.list_enter = self.button(actions, '内容を開く', self.open_or_enter_selected, True)
        self.list_enter.pack(side='left', padx=(0, 10))
        self.list_open = self.button(actions, '内容を開く', self.open_selected)
        self.list_log = self.button(actions, 'エラーログを見る', self.show_selected_error_log)
        self.list_log.pack(side='left', padx=(0, 10))
        self.list_lighting_history = None
        if not only_queue:
            self.list_lighting_history = self.button(actions, '照明の履歴', self.show_lighting_history)
            self.list_lighting_history.pack(side='left', padx=(0, 10))
        if only_queue:
            self.list_skip = self.button(self.body, '選んだ世界の準備をスキップ', self.skip_selected_preparation)
            self.list_cancel = self.button(self.body, '選んだ待機を取り消す', self.cancel_selected_waiting)
            self.button(self.body, '別の世界を登録', self.setup)
        self.button(self.body, '世界の一覧' if only_queue else '待ち行列', self.catalogue if only_queue else self.queue_page)
        self.button(self.body, '戻る', self.menu)
        self.refresh_catalogue()

    def refresh_catalogue(self):
        rows = self.studio.catalogue()
        if getattr(self, 'only_queue', False):
            running = [row for row in rows if row['status'] in backend.BUSY]
            waiting = sorted((row for row in rows if row['status'] == 'queued'),
                             key=lambda row: row.get('queue_position') or 0)
            finished = sorted((row for row in rows if row['status'] in
                               {'ready', 'interrupted', 'cancelled', 'error', 'needs_review'}
                               and (row.get('queue_action') or row.get('queued_action')) in {'auto', 'generate'}),
                              key=lambda row: row.get('queued_at') or 0, reverse=True)
            rows = running + waiting + finished
        self.world_rows = {row['id']: row for row in rows}
        for identifier in self.table.get_children():
            if identifier not in self.world_rows:
                self.table.delete(identifier)
        labels = {'chat': '入力中', 'preparing': '内容確認中', 'prepared': '生成前（内容確認）',
                  'generating': '生成中', 'ready': '完成', 'interrupted': '中断', 'cancelled': '停止',
                  'error': 'エラー', 'needs_review': '入力の追加が必要'}
        for index, row in enumerate(rows):
            settings = row['settings']
            status = labels.get(row['status'], row['status'])
            if row['status'] == 'queued':
                status = f"待機中（{row.get('queue_position') or '—'} 番目）"
            if row['status'] == 'ready' and not Path(row.get('blend', '')).is_file():
                status = '保存データなし'
            values = (settings.get('world_name', settings.get('name', '名称未設定')), status,
                      settings.get('lighting_model', '既存設定'),
                      backend.LABELS.get(row.get('phase'), '準備中') if row['status'] in backend.BUSY else '')
            if self.table.exists(row['id']):
                self.table.item(row['id'], values=values)
                if self.only_queue:
                    self.table.move(row['id'], '', index)
            else:
                self.table.insert('', 'end', iid=row['id'], values=values)
        self.selection_changed()

    def selected(self):
        selection = self.table.selection()
        return self.world_rows.get(selection[0]) if selection else None

    def selection_changed(self):
        row = self.selected()
        status = row['status'] if row else None
        ready = status == 'ready' and Path(row.get('blend', '')).is_file()
        label = {'queued': '待機状況を開く', 'preparing': '進捗を開く', 'generating': '進捗を開く',
                 'error': '停止した内容を開く', 'interrupted': '停止した内容を開く',
                 'cancelled': '停止した内容を開く'}.get(status, '内容を開く')
        self.list_enter.configure(text='入る' if ready else label, state='normal' if row else 'disabled')
        if ready:
            self.list_open.pack(side='left', padx=(0, 10), before=self.list_log)
        else:
            self.list_open.pack_forget()
        self.list_log.configure(state='normal' if row and row['status'] in LOG_STATUSES else 'disabled')
        if self.list_lighting_history:
            self.list_lighting_history.configure(state='normal' if row and row.get('build_dir') else 'disabled')
        if self.only_queue:
            self.list_cancel.configure(state='normal' if row and row['status'] == 'queued' else 'disabled')
            self.list_skip.configure(state='normal' if row and row.get('can_skip_preparation') else 'disabled')

    def skip_selected_preparation(self):
        row = self.selected()
        if row and row.get('can_skip_preparation'):
            self.submit(lambda: self.studio.skip_preparation(row['id']), lambda _state: self.refresh_catalogue())

    def cancel_selected_waiting(self):
        row = self.selected()
        if row and row['status'] == 'queued':
            self.submit(lambda: self.studio.cancel(row['id']), lambda _state: self.refresh_catalogue())

    def show_selected_error_log(self):
        row = self.selected()
        if row and row['status'] in LOG_STATUSES:
            self.show_error_log(row['id'])

    def show_lighting_history(self):
        world = self.selected()
        if world:
            self.submit(lambda: self.studio.lighting_history(world['id']),
                        lambda rows: self.lighting_history_window(world, rows))

    def lighting_history_window(self, world, rows):
        if not rows:
            messagebox.showinfo('照明の履歴', 'この世界に保存済みの照明ループはありません。', parent=self.window)
            return
        popup = tk.Toplevel(self.window)
        popup.title('照明の履歴 — ' + world['settings'].get('world_name', '世界'))
        popup.transient(self.window)
        frame = ttk.Frame(popup, padding=14)
        frame.pack(fill='both', expand=True)
        columns = [('date', '開始日時', 150), ('status', '状態', 120), ('rounds', '完了周', 65),
                   ('judgments', '画像判定', 75), ('elapsed', '消化', 80), ('remaining', '残り', 80)]
        table = ttk.Treeview(frame, columns=[key for key, _, _ in columns], show='headings', selectmode='browse')
        for key, label, width in columns:
            table.heading(key, text=label)
            table.column(key, width=width)
        table.pack(fill='both', expand=True)
        for index, row in enumerate(rows):
            stamp = time.strftime('%m/%d %H:%M', time.localtime(row['started_at']))
            table.insert('', 'end', iid=str(index), values=(stamp, row['status'], row['completed_rounds'],
                         row['image_judgments'], duration(row['elapsed_seconds']), duration(row['remaining_seconds'])))
        detail = ttk.Label(frame, wraplength=590)
        detail.pack(anchor='w', pady=10)
        actions = ttk.Frame(frame)
        actions.pack(fill='x')

        def selected():
            items = table.selection()
            return rows[int(items[0])] if items else None

        def resume():
            row = selected()
            if row and row['resumable']:
                self.submit(lambda: self.studio.enqueue(world['id'], 'generate',
                            {'recovery_mode': 'resume', 'lighting_run': row['run']}),
                            lambda state: (popup.destroy(), self.created(state)))

        def open_folder():
            row = selected()
            if row:
                os.startfile(row['run'])

        resume_button = self.button(actions, 'この記録から再開', resume, True)
        resume_button.pack(side='left', padx=(0, 10))
        self.button(actions, '保存フォルダを開く', open_folder).pack(side='left')

        def refresh(_event=None):
            row = selected()
            busy = world['status'] in backend.BUSY | {'queued'}
            resume_button.configure(state='normal' if row and row['resumable'] and not busy else 'disabled')
            if row:
                message = '撮影画像と照明の判定、実行済み時間を引き継ぎます。' if row['resumable'] else (
                    '当時の撮影データか評価モデルを確認できないため、この記録は閲覧できます。')
                if row.get('before_lighting'):
                    message = '照明ループを始める前に停止した記録です。保存フォルダを開いて準備ログを確認できます。'
                if busy:
                    message += ' 再開する場合は現在の処理を停止してから開き直してください。'
                if row.get('error'):
                    message += ' エラー番号 ' + row['error']
                detail.configure(text=message)

        table.bind('<<TreeviewSelect>>', refresh)
        resumable = [i for i, row in enumerate(rows) if row['resumable']]
        initial = max(resumable, key=lambda i: (rows[i]['completed_rounds'], rows[i]['image_judgments'],
                                               rows[i]['elapsed_seconds']), default=0)
        table.selection_set(str(initial))
        table.see(str(initial))
        refresh()

    def open_selected(self):
        row = self.selected()
        if row:
            identifier = row['id']
            if row['status'] in backend.BUSY | {'queued', 'ready'} or (
                    row.get('recovery') and row['status'] in LOG_STATUSES | {'prepared', 'cancelled'}):
                self.created(row)
            else:
                self.submit(lambda: self.studio.reopen(identifier), self.created)

    def enter_selected(self):
        row = self.selected()
        if row and row['status'] == 'ready':
            self.current = row
            self.render()
            if can_open_evaluation(row):
                self.open_ready_evaluation()
            else:
                self.enter(False)
    def open_or_enter_selected(self):
        row = self.selected()
        if row and row['status'] == 'ready' and Path(row.get('blend', '')).is_file():
            self.enter_selected()
        elif row:
            self.open_selected()

    def export(self):
        path = filedialog.asksaveasfilename(parent=self.window, defaultextension='.json',
                                           initialfile='conversation.json', filetypes=[('JSON', '*.json')])
        if path:
            try:
                backend.save(Path(path), {'conversation_id': self.current['id'], 'messages': self.current['messages']})
            except OSError:
                self.notice.set('会話を保存できませんでした。保存先を確認してください。')

    def help(self):
        messagebox.showinfo('Questの接続ガイド', '1. QuestをUSBでPCにつなぎます。\n'
                            '2. Meta Quest Linkを起動し、ヘッドセット内でQuest Linkに入ります。\n'
                            '3. PCのMeta Quest Link設定の「一般」でOpenXRランタイムを設定します。\n'
                            '4. 世界が完成したら「Questで世界に入る」を押します。\n\n'
                            '世界の表示にはBlenderを使います。体験モードで接続を確認できます。', parent=self.window)

    def tick(self):
        if self._closed:
            return
        try:
            self.process_ui_events()
            for refresh in (self.poll_model_choices, self.update_voice, self.refresh_worker_views):
                if self._closed:
                    break
                try:
                    refresh()
                except Exception as error:
                    self.ui_update_failed(refresh.__name__, error)
        finally:
            if not self._closed:
                self.window.after(750, self.tick)

    def process_ui_events(self):
        while not self._closed:
            try:
                callback, value, error = self.events.get_nowait()
            except queue.Empty:
                return
            self.pending = False
            self.notice.set(error or '')
            if callback:
                try:
                    callback(value)
                except Exception as error:
                    self.ui_update_failed('operation', error)

    def ui_update_failed(self, operation, error):
        if self._closed:
            return
        self.notice.set('画面の更新でエラーが発生しました。操作をもう一度試せます。')
        failures = getattr(self, '_ui_update_failures', {})
        signature = (type(error), str(error))
        if failures.get(operation) != signature:
            self.window.report_callback_exception(type(error), error, error.__traceback__)
        failures[operation] = signature
        self._ui_update_failures = failures

    def refresh_worker_views(self):
        try:
            self.studio.dispatch()
            if self.screen == 'catalogue':
                self.refresh_catalogue()
            elif self.screen == 'world_view':
                self.update_file_viewer()
            elif self.screen == 'evaluation':
                self.update_evaluation()
            elif self.screen == 'evaluation_final':
                self.update_evaluation_final()
        except (OSError, ValueError):
            self.notice.set('制作記録を読み込めませんでした。')
        if self.current:
            try:
                state = self.studio.state(self.current['id'])
                changed = state['status'] != self.current['status']
                self.current = state
                if changed:
                    self.render()
                elif self.screen == 'progress':
                    self.update_progress()
                elif self.screen == 'ready':
                    self.update_viewer()
                elif self.screen == 'roofs':
                    self.update_roof_controls()
                elif self.screen == 'queued':
                    self.update_queue()
            except (OSError, ValueError):
                self.notice.set('制作記録を読み込めませんでした。保存先を確認してください。')

    def close(self):
        if self.live_voice and self.live_voice.running:
            self.voice_close_requested = True
            self.stop_voice()
            return
        running = self.studio.has_running_jobs()
        waiting = bool(self.studio.waiting)
        if running or waiting or self.pending:
            message = ['制作アプリを閉じますか？']
            if running:
                message.append('PC側で実行中の処理を停止します。保存済みの制作記録は残ります。')
                message.append('Atlasに依頼済みの処理は続く場合があります。')
            if waiting:
                message.append('待ち行列にある開始前の登録を取り消します。')
            if self.pending and not running:
                message.append('まだ完了していない画面操作があります。')
            message.append('処理を続ける場合は「キャンセル」を押してください。')
            if not messagebox.askokcancel('制作アプリを終了', '\n'.join(message), parent=self.window):
                return
        for process in (*self.studio.processes.values(),*self.studio.roof_processes.values()):
            if process.poll() is None:
                backend.stop_process(process)
        for identifier, _action, _data in list(self.studio.waiting):
            self.studio.cancel(identifier)
        self.studio.keys.clear()
        self.evaluation_viewer.close()
        self._closed = True
        self.window.destroy()


@contextmanager
def instance_lock(folder):
    """One app per project; the OS releases the lock even after a crash."""
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / 'desktop.lock').open('a+b') as handle:
        handle.seek(0, 2)
        if handle.tell() == 0:
            handle.write(b'0')
            handle.flush()
        handle.seek(0)
        if os.name == 'nt':
            import msvcrt
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError:
                raise ValueError('制作アプリはすでに開いています。タスクバーの「prague」を確認してください。') from None
        else:
            import fcntl
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                raise ValueError('制作アプリはすでに開いています。') from None
        yield


def main():
    import sys
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--demo', action='store_true', help='外部APIを使わない動作確認')
    parser.add_argument('--existing-world', action='store_true', help='生成済みGLBから清掃と照明ループを試す')
    options = parser.parse_args()
    if options.existing_world and options.demo:
        parser.error('生成済み世界のテストと固定街のデモはどちらか一方を選んでください。')
    os.chdir(backend.ROOT)
    # Workers use console Python with redirected logs, never pythonw's absent streams.
    console_python = Path(sys.executable).with_name('python.exe')
    if Path(sys.executable).name.lower() == 'pythonw.exe' and console_python.is_file():
        sys.executable = str(console_python)
    # pythonw has no standard streams. Keep diagnostics away from user dialogs.
    if sys.stdout is None:
        folder = backend.ROOT / 'outputs/studio'
        folder.mkdir(parents=True, exist_ok=True)
        sys.stdout = sys.stderr = (folder / f'desktop-{os.getpid()}.log').open('a', encoding='utf-8', buffering=1)
    try:
        with instance_lock(backend.ROOT / ('outputs/studio/existing-world' if options.existing_world else 'outputs/studio')):
            window = tk.Tk()
            if options.existing_world:
                from streetlab.existing_world_studio import ExistingDesktop
                ExistingDesktop(window)
            else:
                Desktop(window, demo=options.demo)
            window.mainloop()
    except ValueError as error:
        messagebox.showinfo('prague', str(error))
    except Exception:
        import traceback
        traceback.print_exc()
        messagebox.showerror('prague', '制作アプリを実行できませんでした。outputs/studio の desktop ログを確認してください。')
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
