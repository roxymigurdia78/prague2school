"""Per-world planning reservations, shared by capture, mesh and roof follow-ups.

These are conservative configurable allowances, not provider billing telemetry.
Persisted requests and reservations survive a lost response; never count a retry
with the same request path twice or assume an uncertain submission was free.
"""
import copy
from pathlib import Path

from streetlab.atlas_client import failure,read,save
from streetlab.paths import ROOT


def policy():
    value=read(ROOT/'config/atlas_budget.json')
    if any(type(value.get(k)) is not int or value[k]<0 for k in ('limit_credits','reserve_credits')):
        raise failure('budget_config','クレジット予算の設定が不正です。')
    if not 0<value['limit_credits']<=10000 or value['reserve_credits']>=value['limit_credits']:
        raise failure('budget_config','生成予算は10,000以下で、予備枠より大きくしてください。')
    keys=('text_per_image','text_rgbd_per_image','pose_per_image','generate_rgb_first','generate_rgb_additional',
          'generate_rgbd_first','generate_rgbd_additional','refined_run','draft_run','mesh_run')
    if any(type(value.get('allowances',{}).get(k)) is not int or value['allowances'][k]<=0 for k in keys):
        raise failure('budget_config','工程ごとのクレジット仮枠が不正です。')
    return value


def cost(task,body,rates):
    if task=='atlasTextToImage':return rates['text_rgbd_per_image' if body.get('returnDepth',False) else 'text_per_image']*body.get('numSamples',1)
    if task=='images2PosedRGBD':return rates['pose_per_image']*len(body['frames'])
    if task in ('atlasGenerate','atlasChisel'):
        count=len(body.get('targetCameras',body.get('targetFrames',[])))
        if count<1:raise failure('budget_task','生成する視点がありません。')
        mode='rgbd' if body.get('returnDepth',False) else 'rgb'
        return rates['generate_'+mode+'_first']+(count-1)*rates['generate_'+mode+'_additional']
    if task=='posedImages2Splats':return rates['refined_run' if body.get('refine',True) else 'draft_run']
    if task=='splats2Mesh':return rates['mesh_run']
    raise failure('budget_task','このAtlas工程の予算を計算できないため、送信前に停止しました。')


def generation_tasks(payload):
    cfg=payload['atlas'];sources=len(payload.get('source_images') or [None])
    tasks=[]
    if not payload.get('source_images'):tasks.append(('text','atlasTextToImage',{'numSamples':1}))
    tasks.extend([('pose','images2PosedRGBD',{'frames':[None]*sources}),
                  ('views','atlasGenerate',{'targetCameras':[None]*cfg['view_count'],'returnDepth':True})])
    if cfg.get('scene_strategy')=='translated-walk-v1':
        tasks.extend((f'walk_{i+1:02d}','atlasGenerate',{'targetCameras':[None]*cfg.get('views_per_walk',6),
                                                       'returnDepth':True}) for i in range(cfg['walk_rounds']))
        if cfg.get('roof_view_count',0):tasks.append(('roofs','atlasGenerate',{'targetCameras':[None]*cfg['roof_view_count'],'returnDepth':True}))
    tasks.extend([('splats','posedImages2Splats',{'refine':payload['model']=='atlas-refined'}),
                  ('mesh','splats2Mesh',{})])
    return tasks


def estimate(payload,limits=None):
    limits=limits or policy();rates=limits['allowances']
    items=[{'stage':stage,'task':task,'allowance':cost(task,body,rates)}
           for stage,task,body in generation_tasks(payload)]
    total=sum(item['allowance'] for item in items)
    return {'limit_credits':limits['limit_credits'],'reserve_credits':limits['reserve_credits'],
            'planning_credits':total,'remaining_credits':limits['limit_credits']-total,
            'within_plan':total+limits['reserve_credits']<=limits['limit_credits'],
            'actual_price_verified':False,'rate_card_revision':limits.get('rate_card_revision'),
            'roofs_in_first_reconstruction':payload['atlas'].get('roof_view_count',0)>0,'tasks':items}


def fit(payload):
    """Keep roofs, Refined and texture detail; shorten the captured route first."""
    result=copy.deepcopy(payload);cfg=result['atlas'];limits=policy()
    rounds=cfg.get('walk_rounds',0);views=cfg['view_count']
    while not estimate(result,limits)['within_plan']:
        if cfg.get('scene_strategy')=='translated-walk-v1' and cfg['walk_rounds']>0:
            cfg['walk_rounds']-=1
        elif cfg['view_count']>6:cfg['view_count']-=1
        else:raise failure('budget_limit','上空視点と3D再構成を含む計画が10,000クレジットの仮枠に収まりません。送信前に停止しました。')
    if cfg.get('walk_rounds',0)!=rounds:cfg.setdefault('requested_walk_rounds',rounds)
    if cfg['view_count']!=views:cfg['requested_view_count']=views
    result['credit_plan']=estimate(result,limits)
    return result


def scope(directory):
    directory=Path(directory).resolve()
    # A rebuild has its own world.json but belongs to the original world's budget.
    for parent in (directory,*directory.parents):
        file=parent/'generate_request.json'
        if file.is_file() and read(file).get('provider')=='atlas':return parent
    for parent in (directory,*directory.parents):
        file=parent/'world.json'
        if file.is_file() and read(file).get('provider')=='atlas':return parent
    return None


def ledger(root):
    file=root/'credit_budget.json';current=policy()
    value=read(file) if file.exists() else {'schema':'prague/atlas-credit-plan/v1',
        'policy':current,'entries':{},'actual_billing_known':False}
    value['policy']['limit_credits']=min(value['policy']['limit_credits'],current['limit_credits'])
    value['policy']['reserve_credits']=max(value['policy']['reserve_credits'],current['reserve_credits'])
    # Reprice saved request bodies using the current, dated rate card, while
    # retaining the original world cap. This remains a reservation, not a bill.
    value['policy']['allowances']=copy.deepcopy(current['allowances'])
    value['policy']['rate_card_revision']=current.get('rate_card_revision')
    # Import historical/uncertain requests as reservations, including separate exports.
    for request in root.rglob('*_request.json'):
        record=read(request)
        if record.get('task') and isinstance(record.get('payload'),dict):
            key=request.relative_to(root).as_posix()
            value['entries'][key]={'task':record['task'],
                'allowance':cost(record['task'],record['payload'],value['policy']['allowances'])}
    return value


def summary(root):
    value=ledger(Path(root));limit=value['policy']['limit_credits']
    total=sum(item['allowance'] for item in value['entries'].values())
    return {'limit_credits':limit,'reserved_credits':total,'remaining_credits':max(0,limit-total),
            'actual_billing_known':False}


def reserve_tasks(directory,tasks):
    root=scope(directory)
    if root is None:return
    value=ledger(root);rates=value['policy']['allowances']
    for stage,task,body in tasks:
        key=(Path(directory).resolve()/(stage+'_request.json')).relative_to(root).as_posix()
        value['entries'][key]={'task':task,'allowance':cost(task,body,rates)}
    total=sum(item['allowance'] for item in value['entries'].values())
    limit=value['policy']['limit_credits'];reserve=value['policy']['reserve_credits']
    if total+reserve>limit:
        raise failure('budget_limit',f'この世界の計画額 {total:,}＋予備枠 {reserve:,} が上限 {limit:,}クレジットを超えるため、追加の送信を停止しました。保存済みの世界と処理記録は残っています。実請求額ではなく仮枠による制限です。')
    value.update(reserved_credits=total,remaining_credits=limit-total)
    save(root/'credit_budget.json',value)


def prepare_generation(directory,payload):
    reserve_tasks(directory,generation_tasks(payload))


def prepare_roof_rebuild(directory):
    reserve_tasks(directory,[('splats','posedImages2Splats',{'refine':True}),('mesh','splats2Mesh',{})])
