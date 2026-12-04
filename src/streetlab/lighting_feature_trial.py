"""A short shared-candidate comparison of the existing VLM and brightness model."""
import argparse
import base64
from copy import deepcopy
from datetime import datetime,timezone
from html import escape
from hashlib import sha256
import json
import math
from pathlib import Path
import random

from PIL import Image

from streetlab.brightness_model import BrightnessModel,image_features
from streetlab.build_world import read,save,run_lock
from streetlab.lighting_api_client import LightingAPI,settings as api_settings
from streetlab.lighting_runs import allocate_run
from streetlab.lighting_search import capture_context,baseline_knobs,fingerprint,render_candidate,Search,link
from streetlab.paths import ROOT
from streetlab.roads.walk_panorama import perspective

CONTROLS={'exposure_delta':(-2.,2.),'sun_multiplier':(.5,2.),'world_multiplier':(.5,2.)}
VERSION='brightness-shared-candidates-v1'
DEFAULT_MODEL=ROOT/'config/brightness_feature_model.json'


def select_views(groups,heldout):
    if len(groups)<2 or len(heldout)<2:raise ValueError('探索用2区間と確認用2地点が必要です。')
    exploration=[groups[0][0],groups[-1][0]]
    validation=[heldout[0],heldout[-1]]
    if len(set(exploration+validation))!=4:raise ValueError('探索と最終確認の視点が重複しています。')
    return exploration,validation


def trial_context(build):
    context=capture_context(build,placement='off')
    spec,baseline,groups,heldout,condition,signature=context
    if spec.get('night') or spec['sun']['solar_position']['elevation_deg']<=0:
        raise ValueError('この明るさモデルの最初の試運転は、太陽が地平線より上の昼の街で行います。')
    if any(v.get('panorama_type')!='EQUIRECTANGULAR' for v in spec['views']):
        raise ValueError('この試運転には道路パノラマの本撮影済みの街が必要です。4方向だけの代替撮影は未対応です。')
    exploration,validation=select_views(groups,heldout)
    spec=deepcopy(spec)
    # One controlled render setup, including a new baseline render. Never compare
    # old high-sample baseline images against newly lowered-quality candidates.
    spec['capture'].update(width=3072,height=1536,samples=48)
    return spec,baseline,exploration,validation,condition,signature


def latest_ready_build():
    parent=ROOT/'outputs/builds'
    folders=sorted((p for p in parent.iterdir() if p.is_dir()),key=lambda p:p.stat().st_mtime_ns,reverse=True)
    for folder in folders:
        if not (folder/'result.json').is_file():continue
        try:trial_context(folder)
        except (OSError,ValueError,KeyError,TypeError):continue
        return folder
    raise ValueError('昼の道路パノラマ撮影済みの街が見つかりません。対象のbuild_dirを指定してください。')


def encode_knobs(knobs):
    encoded=[]
    for name,(low,high) in CONTROLS.items():
        value=knobs[name]
        encoded.append(math.log(value/low)/math.log(high/low) if name.endswith('_multiplier') else (value-low)/(high-low))
    return encoded


def decode_knobs(values,initial):
    result=initial.copy()
    for (name,(low,high)),value in zip(CONTROLS.items(),values):
        value=min(1.,max(0.,value))
        result[name]=round(low*(high/low)**value if name.endswith('_multiplier') else low+(high-low)*value,8)
    return result


def proposals(state,index,seed):
    rng=random.Random(f'{VERSION}:{seed}:{index}')
    initial=state['knobs']['initial']
    parents=[state['best_feature'],state['best_vlm']]
    a,b=[encode_knobs(state['knobs'][key]) for key in parents]
    sigma=max(.04,.15*.8**index)
    vectors=[[v+rng.gauss(0,sigma) for v in parent] for parent in (a,b)]
    vectors.append([(x+y)/2+rng.gauss(0,sigma) for x,y in zip(a,b)])
    vectors.append([rng.random() for _ in CONTROLS])
    return [{'id':f'r{index+1:02d}_{i+1:02d}','kind':kind,'parents':parents,
             'knobs':decode_knobs(values,initial)} for i,(values,kind) in enumerate(zip(vectors,('near_feature','near_vlm','blend','broad')))]


class Trial:
    def __init__(self,folder,context,model,vlm):
        self.folder=folder
        self.spec,_,self.exploration,self.heldout,self.condition,_=context
        self.views={v['image']:v for v in self.spec['views']}
        self.model=model;self.vlm=vlm

    def progress(self,phase,**details):
        save(self.folder/'progress.json',{'phase':phase,'updated_utc':datetime.now(timezone.utc).isoformat(),**details})

    def frames(self,candidate,knobs,names):
        folder=self.folder/'candidates'/candidate
        folder.mkdir(parents=True,exist_ok=True)
        missing=[name for name in names if not (folder/name).is_file()]
        if missing:
            print(f'撮影: {candidate} / {len(missing)}地点',flush=True)
            self.progress('rendering',candidate=candidate,views=missing)
            render_candidate(self.spec|{'knobs':knobs,'views':[self.views[name] for name in missing],
                             'save_blend':False,'original_lighting':candidate=='initial'},folder)
        result=[]
        for name in names:
            if not (folder/name).is_file():raise RuntimeError('撮影画像が不足しています。')
            for yaw in (0,180):
                target=folder/f'{Path(name).stem}-yaw{yaw:03d}.png'
                if not target.exists():
                    with Image.open(folder/name) as panorama:
                        image=perspective(panorama,yaw,width=768,height=576)
                        image.save(target)
                result.append((name,yaw,target))
        return result

    def score(self,candidate,knobs,names):
        path=self.folder/'feature_scores'/f'{candidate}-{fingerprint(names)[:10]}.json'
        frames=self.frames(candidate,knobs,names)
        versions=[sha256(p.read_bytes()).hexdigest() for _,_,p in frames]
        identity={'model':self.model.revision,'images':versions,'names':names}
        if path.exists():
            cached=read(path)
            if cached['identity']!=identity:raise ValueError('採点画像またはモデルが変更されています。')
            return cached
        rows=[]
        for name,yaw,image in frames:
            values=image_features(image)
            rows.append({'view':name,'yaw':yaw,'image':str(image),'features':values,**self.model.score(values)})
        result={'identity':identity,'candidate':candidate,'mean_score':sum(r['score'] for r in rows)/len(rows),'views':rows}
        save(path,result)
        return result

    def compare(self,a,b,knobs,names):
        if a==b:return {'a':a,'b':b,'margin':0,'votes':[]}
        left=self.frames(a,knobs[a],names);right=self.frames(b,knobs[b],names)
        votes=[]
        for (name,yaw,one),(_,_,two) in zip(left,right):
            versions=[sha256(p.read_bytes()).hexdigest() for p in (one,two)]
            identity={'model':self.vlm.model,'revision':self.vlm.revision,'a':a,'b':b,'view':name,'yaw':yaw,'images':versions}
            path=self.folder/'vlm_votes'/(fingerprint(identity)+'.json')
            if path.exists():
                vote=read(path)
                if vote['identity']!=identity:raise ValueError('保存済みVLM判定が一致しません。')
            else:
                payload=[base64.b64encode(p.read_bytes()).decode('ascii') for p in (one,two)]
                print(f'VLM比較: {a} / {b} · {name} · {yaw}度',flush=True)
                self.progress('vlm_comparison',a=a,b=b,view=name,yaw=yaw,order='normal')
                normal=self.vlm.compare(payload,self.condition)['winner']
                self.progress('vlm_comparison',a=a,b=b,view=name,yaw=yaw,order='swapped')
                swapped=self.vlm.compare(payload[::-1],self.condition)['winner']
                swapped={'A':'B','B':'A','tie':'tie'}[swapped]
                vote={'identity':identity,'normal':normal,'swapped_back':swapped,
                      'vote':1 if normal==swapped=='A' else -1 if normal==swapped=='B' else 0}
                save(path,vote)
            votes.append({'view':name,'yaw':yaw,**{k:vote[k] for k in ('normal','swapped_back','vote')}})
        # Give each road viewpoint one vote; opposite directions may cancel.
        margin=0
        for name in names:
            total=sum(v['vote'] for v in votes if v['view']==name)
            margin+=(total>0)-(total<0)
        return {'a':a,'b':b,'margin':margin,'votes':votes}

    def explore(self,state,rounds,seed,min_gain):
        self.score('initial',state['knobs']['initial'],self.exploration)
        while len(state['history'])<rounds:
            index=len(state['history'])
            pending=self.folder/f'round-{index+1:03d}.json'
            rows=read(pending) if pending.exists() else proposals(state,index,seed)
            if not pending.exists():save(pending,rows)
            state['knobs'].update({r['id']:r['knobs'] for r in rows})
            feature=state['best_feature'];vlm=state['best_vlm']
            current=self.score(feature,state['knobs'][feature],self.exploration)['mean_score']
            records=[]
            for row in rows:
                candidate=row['id']
                score=self.score(candidate,row['knobs'],self.exploration)
                match=self.compare(candidate,vlm,state['knobs'],self.exploration)
                if score['mean_score']>current+min_gain:feature,current=candidate,score['mean_score']
                if match['margin']>0:vlm=candidate
                records.append({'candidate':candidate,'feature_score':score['mean_score'],'vlm_match':match})
            state.update(best_feature=feature,best_vlm=vlm)
            state['history'].append({'round':index+1,'feature_best':feature,'vlm_best':vlm,'trials':records})
            save(self.folder/'state.json',state)
            self.progress('round_completed',round=index+1,total_rounds=rounds,feature_best=feature,vlm_best=vlm)
            print(f'{index+1}/{rounds}周完了: 特徴量 {feature} / VLM {vlm}',flush=True)

    def finish(self,state):
        selected=list(dict.fromkeys(['initial',state['best_feature'],state['best_vlm']]))
        final_scores={c:self.score(c,state['knobs'][c],self.heldout) for c in selected}
        # Final views audit the selection; they never rerank candidates or steer proposals.
        checks=[self.compare(c,'initial',state['knobs'],self.heldout) for c in selected if c!='initial']
        context=(self.spec,self.folder,self.exploration,self.heldout,self.condition,'trial')
        export=Search(self.folder,context,None,{'name':self.folder.name})
        blends={c:str(export.export(c,state['knobs'][c])) for c in selected}
        summary={'protocol':VERSION,'feature_best':state['best_feature'],'vlm_best':state['best_vlm'],
                 'rounds':len(state['history']),'heldout_feature_scores':final_scores,'heldout_vlm_checks':checks,'blends':blends}
        save(self.folder/'summary.json',summary)
        roles=[('初期','initial'),('特徴量モデル',state['best_feature']),('VLM',state['best_vlm'])]
        random.Random(47).shuffle(roles)
        cards=[];mapping=[]
        for letter,(role,candidate) in zip('ABC',roles):
            images=self.frames(candidate,state['knobs'][candidate],self.heldout)
            photos=''.join(f'<a href="{link(self.folder,p)}"><img src="{link(self.folder,p)}" alt="案{letter} 同じ視点"></a>' for _,_,p in images)
            cards.append(f'<section><h2>案{letter}</h2>{photos}</section>')
            mapping.append(f'<li>案{letter}：{role}（{escape(candidate)}） · <a href="{link(self.folder,Path(blends[candidate]))}">Blender</a></li>')
        html='''<!doctype html><html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>光の試運転を見比べる</title><style>body{font:16px system-ui;margin:24px;background:#111820;color:#e5edf5}main{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px}img{width:100%;display:block;margin:12px 0}a{color:#a6d5ff}details{margin-top:24px}p{line-height:1.7}</style>
<h1>同じ視点の案A・B・Cを見比べる</h1><p>まず設定名を見ずに、明るさが自然に感じる案を見てください。画像を押すと拡大できます。<br>上から同じ地点・同じ方向です。候補選びに使わなかった最終確認の視点を表示しています。</p>'''
        html+='<main>'+''.join(cards)+'</main><details><summary>選び終わったら、初期・特徴量モデル・VLMの対応を見る</summary><ul>'+''.join(mapping)+'</ul><p>特徴量モデルは明るさだけを評価します。VLMも同じ共有候補から選んでおり、独立した2探索の性能比較ではありません。好みが一致したことだけで一般化や因果効果は確定しません。</p></details>'
        (self.folder/'index.html').write_text(html,encoding='utf-8')
        self.progress('completed',rounds=len(state['history']))
        print('比較画面:',self.folder/'index.html',flush=True)


def run(build=None,*,output=None,resume=None,rounds=5,seed=42,model_path=DEFAULT_MODEL,vlm_model=None,env_file=None,min_gain=.02,dry_run=False):
    if type(rounds) is not int or not 1<=rounds<=5:raise ValueError('最初の試運転は1〜5周で指定してください。')
    if not math.isfinite(min_gain) or min_gain<0:raise ValueError('点差の指定が不正です。')
    if resume and build is None:build=read(Path(resume)/'run.json')['build_dir']
    build=Path(build).resolve(strict=True) if build else latest_ready_build()
    context=trial_context(build)
    numeric=BrightnessModel(model_path)
    config=api_settings(env_file or ROOT/'.env')
    name=vlm_model or config.get('LIGHTING_MODEL')
    if not name:raise ValueError('.envのLIGHTING_MODELか--vlm-modelに既存VLMの名前を指定してください。')
    spec,_,exploration,heldout,condition,signature=context
    details={'build_dir':str(build),'rounds':rounds,'new_candidates':4*rounds,'feature_model':numeric.id,
             'feature_revision':numeric.revision,'vlm_model':name,'varying_controls':list(CONTROLS),
             'exploration_views':exploration,'heldout_views':heldout,'condition':condition,
             'capture':{'panorama':[3072,1536],'samples':48,'comparison_png':[768,576]},
             'input_modified':False,'render_or_api_started':False}
    if dry_run:print(json.dumps(details,ensure_ascii=False,indent=2));return details
    api=LightingAPI(config,name)
    identity={'protocol':VERSION,'input':signature,'model':numeric.revision,'vlm':api.model,'vlm_revision':api.revision,
              'seed':seed,'min_gain':min_gain,'views':exploration,'heldout':heldout,'capture':spec['capture'],
              'implementation':{p.name:sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),
                 Path(__file__).with_name('brightness_model.py'),Path(__file__).with_name('lighting_search_blender.py'))}}
    if resume:
        folder=Path(resume).resolve(strict=True)
        state=read(folder/'state.json')
        if state['identity']!=identity:raise ValueError('再開元の街・モデル・撮影・乱数条件が一致しません。')
        if rounds<len(state['history']):raise ValueError('--roundsは完了済みの累計周回数以上を指定してください。')
    else:
        parent=Path(output).resolve() if output else build/'lighting_feature_trials'
        folder=allocate_run(parent,'brightness4_vs_'+api.model)
        initial=baseline_knobs(spec['capture'])
        state={'identity':identity,'knobs':{'initial':initial},'best_feature':'initial','best_vlm':'initial','history':[]}
    with run_lock(folder):
        for sub in ('feature_scores','vlm_votes'):(folder/sub).mkdir(exist_ok=True)
        save(folder/'state.json',state)
        run_info=details|{'vlm_revision':api.revision,'seed':seed,'min_gain':min_gain,'render_or_api_started':True,'phase':'running'}
        save(folder/'run.json',run_info)
        print('対象の街:',build,'\n今回の保存先:',folder,flush=True)
        trial=Trial(folder,context,numeric,api)
        try:
            trial.explore(state,rounds,seed,min_gain)
            trial.finish(state)
        except BaseException as error:
            save(folder/'run.json',run_info|{'phase':'interrupted','error_type':type(error).__name__})
            raise
        save(folder/'run.json',run_info|{'phase':'completed'})
    return folder


def main(argv=None):
    parser=argparse.ArgumentParser(description='既存の道路撮影につなぐ、明るさモデルとVLMの共有候補5周試運転')
    parser.add_argument('build_dir',nargs='?',type=Path,help='省略時は昼の道路パノラマ撮影済みの最新の街')
    parser.add_argument('--rounds',type=int,default=5)
    parser.add_argument('--feature-model',type=Path,default=DEFAULT_MODEL)
    parser.add_argument('--vlm-model')
    parser.add_argument('--env-file',type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--resume',type=Path)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--min-score-gain',type=float,default=.02)
    parser.add_argument('--dry-run',action='store_true')
    args=parser.parse_args(argv)
    try:return run(args.build_dir,output=args.output,resume=args.resume,rounds=args.rounds,seed=args.seed,
                   model_path=args.feature_model,vlm_model=args.vlm_model,env_file=args.env_file,
                   min_gain=args.min_score_gain,dry_run=args.dry_run)
    except (OSError,RuntimeError,ValueError,KeyError) as error:parser.exit(1,f'停止: {error}\n')


if __name__=='__main__':main()
