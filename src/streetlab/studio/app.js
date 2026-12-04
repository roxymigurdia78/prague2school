'use strict';
const $ = id => document.getElementById(id);
const tokenFromUrl = new URLSearchParams(location.hash.slice(1)).get('token');
if (tokenFromUrl) { sessionStorage.setItem('studioToken', tokenFromUrl); history.replaceState(null, '', location.pathname); }
const token = sessionStorage.getItem('studioToken') || '';
let current = null, config = null, polling = false, sending = false, preparing = false, toastTimer;
const seasonNames = {spring:'春',summer:'夏',autumn:'秋',winter:'冬'};
const timeNames = {dawn:'明け方',early_morning:'早朝',morning:'朝',noon:'昼',afternoon:'午後',evening:'夕方',night:'夜',midnight:'深夜'};
const screens = ['welcome','setup','conversation','review','progress','ready'];
const activeStatuses = new Set(['preparing','generating']);
const progressLabels = {extracting:'会話から世界を整理',world:'Atlasで世界を生成',mesh:'3Dデータを準備',cleanup:'空と街並みを整える',inventory:'窓・街灯を見つける',roads:'道と視点を準備',initializing:'光と空の初期設定',lighting_prepare:'照明の比較を準備',lighting:'照明をくり返し調整',finalizing:'最終比較・世界を保存'};

function toast(message) { $('toast').textContent = message; $('toast').hidden = false; clearTimeout(toastTimer); toastTimer = setTimeout(() => { $('toast').hidden = true; }, 10000); }
function show(id) { screens.forEach(name => $(name).hidden = name !== id); document.title = 'PRAGUE — World Studio'; }
async function api(path, data) {
  const options = {headers:{'X-Studio-Token':token}};
  if (data !== undefined) { options.method = 'POST'; options.headers['Content-Type'] = 'application/json'; options.body = JSON.stringify(data); }
  const response = await fetch(path, options);
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || '処理できませんでした。もう一度お試しください。');
  return result;
}
function endpoint(action='') { return `/api/sessions/${current.id}${action ? '/' + action : ''}`; }
function duration(seconds) {
  if (seconds == null) return '見積りを更新中';
  if (seconds < 60) return '約 ' + Math.max(1, Math.ceil(seconds)) + ' 秒';
  if (seconds < 3600) return '約 ' + Math.ceil(seconds / 60) + ' 分';
  return '約 ' + Math.floor(seconds / 3600) + ' 時間 ' + Math.ceil(seconds % 3600 / 60) + ' 分';
}
function rows(target, entries) {
  $(target).replaceChildren(...entries.filter(([,v]) => v != null && v !== '').map(([label,value]) => {
    const row = document.createElement('div'), dt = document.createElement('dt'), dd = document.createElement('dd');
    dt.textContent = label; dd.textContent = String(value); row.append(dt,dd); return row;
  }));
}
function renderMessages() {
  const list = $('messages');
  list.replaceChildren(...current.messages.map(message => {
    const item = document.createElement('div'); item.className = 'message ' + message.role;
    const label = document.createElement('div'); label.className = 'message-label'; label.textContent = message.role === 'user' ? 'YOU' : 'WORLD GUIDE';
    const text = document.createElement('div'); text.className = 'message-text'; text.textContent = message.content;
    item.append(label,text); return item;
  }));
  list.scrollTop = list.scrollHeight;
  const users = current.messages.filter(m => m.role === 'user');
  const options = users.length === 0 ? ['チェコのプラハ風の、石畳が続く細い路地','オーストリアのウィーン風の、古い建物に囲まれた道'] :
    users.length === 1 ? ['秋がいいな','冬に訪れたい','夏の街を見てみたい'] : users.length === 2 ? ['夕方に歩きたい','朝に行きたい','夜の街を見たい'] : [];
  $('suggestions').replaceChildren(...options.map(text => {const b = document.createElement('button'); b.type='button'; b.textContent=text; b.addEventListener('click',() => { $('chat-input').value=text; $('chat-input').focus(); }); return b;}));
}
function common() {
  const s = current.settings, demo = s.mode === 'demo';
  document.querySelectorAll('.mode-badge').forEach(b => {b.textContent = demo ? 'DEMO / API不要' : 'LIVE / 本番制作';});
  $('chat-kind').textContent = s.chat_mode === 'hpc' ? 'HPC / AI会話' : '案内会話 / AIは使用しません';
  rows('session-details', [['名前',s.name],['学籍番号',s.student_id],['照明ループ',s.minutes + ' 分'],['体験環境','Meta Quest / Quest Link']]);
}
function render(force=false) {
  common();
  const status = current.status;
  if (activeStatuses.has(status)) {
    show('progress'); renderProgress(); return;
  }
  if (status === 'ready') {show('ready'); renderReady(); return;}
  if (status === 'prepared') {show('review'); renderReview(); return;}
  show('conversation'); renderMessages();
  $('prepare').disabled = sending || !current.messages.some(m => m.role === 'user');
  if (force && current.error) toast(current.error);
}
function renderReview() {
  const demo = current.settings.mode === 'demo', c = current.conditions;
  $('world-description').textContent = c.world_description;
  rows('conditions', [[c.location_usage === 'lighting_reference' ? '照明の基準地点' : '希望の場所（任意）',c.location || (demo ? '会話の内容を記録（デモでは未抽出）' : '')], ['季節',seasonNames[c.season] || c.season], ['時間帯',timeNames[c.time_of_day] || c.time_of_day],['選択された現地日時',c.local_datetime]]);
  $('review-minutes').textContent = current.settings.minutes;
  $('demo-notice').hidden = !demo; $('paid-confirmation').hidden = demo;
  $('request-preview').textContent = JSON.stringify(current.request,null,2);
  $('json-note').textContent = demo ? '形式確認用の固定サンプルです。このJSONは送信しません。本番ではHPCが会話を整理した英語の生成文を使います。' : '個人情報は含めず、世界の生成文を送ります。季節・時間帯による光はBlender側で設定します。';
  $('timing-note').textContent = demo ? '体験モードでは処理を約20秒に短縮します。入力したループ時間は制作記録に残します。' : 'この時間は照明探索に使います。世界生成・準備・最終比較と保存の時間が別途必要です。';
  $('generate').textContent = demo ? 'デモの世界を準備する →' : '世界の生成を開始する →';
  $('generate').disabled = false;
}
function renderProgress() {
  const demo = current.settings.mode === 'demo';
  $('progress-title').textContent = current.status === 'preparing' ? '会話を、世界の設計図へ。' : current.phase === 'finalizing' ? '世界を仕上げています。' : '世界を準備しています。';
  $('phase-label').textContent = (demo ? '体験モード：' : '') + (progressLabels[current.phase] || '準備中');
  $('eta').textContent = current.status === 'preparing' ? '条件を確認中…' : duration(current.eta_seconds);
  let note = demo ? '体験用の短縮進行です。Atlas・HPCへの通信は行いません。' : current.eta_source === 'history' ? 'このPCの過去の処理時間を含む推定です。通信や描画速度で前後します。' : '初回は仮の所要時間から推定しています。処理の速さにより大きく前後します。';
  if (current.phase === 'lighting') note += '\n照明ループ残り ' + duration(current.loop_remaining_seconds) + '。終了後に最終比較と保存を行います。';
  if (current.phase === 'finalizing') note += '\n時間が来ても、比較と保存が終わるまでは世界を開きません。';
  $('eta-note').textContent = note;
  $('progress-bar').style.width = (current.status === 'preparing' ? 4 : current.progress || 0) + '%';
  const names = Object.keys(progressLabels), index = names.indexOf(current.phase);
  $('phase-list').replaceChildren(...names.map((name,i) => {const li=document.createElement('li'); li.textContent=progressLabels[name]; li.className=i<index?'done':i===index?'active':''; return li;}));
  $('elapsed').textContent = '経過 ' + duration(Math.max(0,Date.now()/1000 - current.started_at)).replace('約 ','');
}
function renderReady() {
  $('ready-description').textContent = current.settings.mode === 'demo' ? '動作確認用のデモの街を保存しました。\nQuestで接続を試せます。会話の希望は街には反映していません。' : '世界の保存が完了しました。\nQuestを装着して、あなただけの街へ。';
  const v = current.viewer;
  $('enter-vr').disabled = Boolean(v && ['starting','running'].includes(v.status));
  $('enter-desktop').disabled = $('enter-vr').disabled;
  $('viewer-status').className = 'viewer-status' + (v && v.status === 'error' ? ' error' : '');
  $('viewer-status').textContent = !v ? '' : v.status === 'starting' ? 'Blenderを起動しています。VR接続の結果をお待ちください…' : v.message || (v.status === 'closed' ? '表示ウィンドウを閉じました。もう一度開けます。' : '');
}
async function poll() {
  if (polling || !current) return;
  polling = true;
  try {
    const next = await api(endpoint());
    const changed = next.status !== current.status;
    current = next;
    if (changed || activeStatuses.has(next.status) || next.status === 'ready') render(changed);
  } catch(error) {toast('制作アプリに接続できません。起動ファイルから開き直してください。');}
  finally {polling=false;}
}
async function action(name, data={}) {current=await api(endpoint(name),data); render(true);}
async function sendMessage() {
  const text=$('chat-input').value.trim(); if(!text || sending) return;
  sending=true; $('send').disabled=true; $('prepare').disabled=true; $('chat-input').disabled=true;
  const thinking=document.createElement('div');thinking.className='message thinking';thinking.textContent=current.settings.chat_mode==='hpc'?'AIが考えています…':'希望を確認しています…';$('messages').append(thinking);$('messages').scrollTop=$('messages').scrollHeight;
  try {await action('chat',{text}); $('chat-input').value='';}
  catch(error){toast(error.message);thinking.remove();}
  finally{sending=false;$('send').disabled=false;$('chat-input').disabled=false;$('prepare').disabled=!current.messages.some(m=>m.role==='user');$('chat-input').focus();}
}

$('start').addEventListener('click',()=>{show('setup');$('participant-name').focus();});
$('setup-back').addEventListener('click',()=>show('welcome'));
$('home').addEventListener('click',event=>{event.preventDefault(); if(current&&activeStatuses.has(current.status)){toast('制作中です。完了後に新しい世界をつくれます。');return;}show('welcome');$('resume').hidden=!current;});
$('resume').addEventListener('click',async()=>{try{const id=localStorage.getItem('studioSession');current=await api('/api/sessions/'+id);render(true);}catch(error){toast(error.message);}});
document.querySelectorAll('[data-minutes]').forEach(b=>b.addEventListener('click',()=>{$('minutes').value=b.dataset.minutes;document.querySelectorAll('[data-minutes]').forEach(x=>x.classList.toggle('selected',x===b));}));
$('minutes').addEventListener('input',()=>document.querySelectorAll('[data-minutes]').forEach(b=>b.classList.toggle('selected',b.dataset.minutes===$('minutes').value)));
document.querySelectorAll('[name=mode]').forEach(r=>r.addEventListener('change',()=>{$('live-settings').hidden=document.querySelector('[name=mode]:checked').value!=='live';}));
$('settings-form').addEventListener('submit',async event=>{event.preventDefault();const submit=event.submitter;submit.disabled=true;try{
  const mode=document.querySelector('[name=mode]:checked').value;
  current=await api('/api/sessions',{name:$('participant-name').value,student_id:$('student-id').value,minutes:$('minutes').value,mode,chat_mode:mode==='demo'?'guided':$('chat-mode').value,api_key:mode==='live'?$('api-key').value:''});
  $('api-key').value='';localStorage.setItem('studioSession',current.id);render();$('chat-input').focus();
}catch(error){toast(error.message);}finally{submit.disabled=false;}});
$('chat-form').addEventListener('submit',event=>{event.preventDefault();sendMessage();});
$('chat-input').addEventListener('keydown',event=>{if(event.key==='Enter'&&!event.shiftKey&&!event.isComposing){event.preventDefault();sendMessage();}});
$('prepare').addEventListener('click',async()=>{if(preparing)return;preparing=true;$('prepare').disabled=true;try{await action('prepare');}catch(error){toast(error.message);}finally{preparing=false;$('prepare').disabled=false;}});
$('edit-conversation').addEventListener('click',()=>{show('conversation');renderMessages();});
$('generate').addEventListener('click',async()=>{const button=$('generate');button.disabled=true;try{
  if($('retry-key').value){await api(endpoint('key'),{api_key:$('retry-key').value});$('retry-key').value='';}
  await action('generate',{confirm_paid:true});
}catch(error){toast(error.message);}finally{button.disabled=false;}});
$('cancel').addEventListener('click',async()=>{try{await action('cancel');}catch(error){toast(error.message);}});
$('enter-vr').addEventListener('click',async()=>{try{await action('enter',{vr:true});}catch(error){toast(error.message);}});
$('enter-desktop').addEventListener('click',async()=>{try{await action('enter',{vr:false});}catch(error){toast(error.message);}});
$('new-session').addEventListener('click',()=>{current=null;show('setup');$('paid-check').checked=false;$('chat-input').value='';});
$('download-chat').addEventListener('click',async()=>{try{const data=await api(endpoint('conversation'));const blob=new Blob([JSON.stringify(data,null,2)],{type:'application/json;charset=utf-8'});const url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download='conversation_'+current.id+'.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}catch(error){toast(error.message);}});
['help-open'].forEach(id=>$(id).addEventListener('click',()=>$('help').showModal()));
['help-close','help-done'].forEach(id=>$(id).addEventListener('click',()=>$('help').close()));
async function init(){
  $('resume').hidden=!localStorage.getItem('studioSession');
  try{config=await api('/api/config');$('environment').textContent=(config.blender?'Blender 検出済み':'Blender 未検出')+' / '+(config.openxr_runtime?config.openxr_runtime+' 設定済み':'OpenXR設定を確認してください');if(config.has_api_key)$('api-key').placeholder='既存のAPIキー設定を使用できます';}
  catch(error){toast(error.message);$('environment').textContent='起動ファイルから画面を開いてください。';}
}
show('welcome');init();setInterval(poll,1000);
