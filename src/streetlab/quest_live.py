"""GPT-Live lifecycle for the PC-connected Quest UI; transcripts stay in the world session."""
import queue
import threading
import time

from streetlab import desktop_voice


def preferred(rows, kind):
    candidates = [row for row in rows if row[kind]]
    words = ('quest', 'oculus', 'steam streaming', 'virtual desktop', 'meta')
    return next((row['id'] for row in candidates if any(w in row['name'].lower() for w in words)), None)


class QuestLive:
    def __init__(self, studio):
        self.studio = studio
        self.live = None
        self.identifier = None
        self.message = '会話を開始するとマイクが有効になります。'
        self.error = ''
        self.finalized = True
        self.lock = threading.RLock()

    def start(self, identifier, microphone=None, speaker=None):
        with self.lock:
            self.poll()
            if self.live is not None:
                raise ValueError('前の音声会話の終了を待ってください。')
            state = self.studio.state(identifier)
            if state['settings'].get('input_method') != 'voice' or state['status'] not in {'chat','needs_review','error','interrupted','cancelled'}:
                raise ValueError('音声会話の画面から開始してください。')
            rows = desktop_voice.devices()
            for value, kind in ((microphone,'input'),(speaker,'output')):
                if value is not None and value not in {r['id'] for r in rows if r[kind]}:
                    raise ValueError('マイクまたはスピーカーを選び直してください。')
            live = desktop_voice.LiveConversation(state['messages'],microphone,speaker)
            live.start()
            self.live, self.identifier = live, identifier
            self.error, self.finalized = '', False
            self.message = '音声APIに接続しています…'

    def stop(self):
        with self.lock:
            if self.live:
                self.live.stop()
                self.message = '会話を停止し、最後の文字記録を受け取っています…'

    def poll(self):
        with self.lock:
            if self.live is None:
                return
            live, fragments, closed = self.live, [], None
            while True:
                try: event = live.events.get_nowait()
                except queue.Empty: break
                if event['type']=='transcript': fragments.append(event)
                elif event['type']=='ready': self.message = '会話中・マイク送信中です。'
                elif event['type']=='error': self.error = event['message']
                elif event['type']=='closed': closed = event
            if fragments:
                try: self.studio.voice_fragments(self.identifier,live.run_id,fragments)
                except (ValueError,OSError):
                    self.error = '会話の文字記録を保存できませんでした。保存先を確認してください。'
                    live.stop()
            if closed is not None:
                self.finalized = closed['finalized']
                self.live = None
                self.message = '会話が停止しました。マイクは送信していません。'

    def finish(self):
        """Drain the final transcript before the existing prepare/generation queue is allowed."""
        self.poll()
        had_live = self.live is not None
        self.stop()
        deadline = time.monotonic()+40
        while self.live is not None and time.monotonic()<deadline:
            self.poll()
            time.sleep(.03)
        if self.live is not None:
            raise ValueError('音声会話の終了を待っています。もう一度停止してから内容を確認してください。')
        if had_live and (self.error or not self.finalized):
            raise ValueError(self.error or '最後の音声応答を受け取れませんでした。会話の文字記録を確認してください。')

    def state(self):
        self.poll()
        with self.lock:
            return {'live_active':self.live is not None,'live_message':self.message,'live_error':self.error}
