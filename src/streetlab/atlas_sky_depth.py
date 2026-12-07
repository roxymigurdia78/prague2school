"""Clear sky pixels from accepted RGBD frames before Atlas reconstructs surfaces."""
import base64
import copy
import hashlib
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
from PIL import Image
from scipy import ndimage

from streetlab.atlas_client import failure,read,save
from streetlab.paths import CODE_DIR
from streetlab.pipeline_errors import PipelineError
from streetlab.sky_semantics import ensure,load_foreground,load_sky


def sky_only(sky, foreground):
    """Keep a foreground margin and abstain unless the sky touches the top edge."""
    labels,_=ndimage.label(sky)
    top_labels=np.unique(labels[0])
    region=np.isin(labels,top_labels[top_labels>0])
    if foreground is not None:
        region &= ~ndimage.binary_dilation(foreground,iterations=4)
    return ndimage.binary_erosion(region,iterations=3,border_value=1)


def prepare(directory,frames,sources,client,*,context_stage=None):
    """Return the exact saved input on resume, including an explicit fallback."""
    directory=Path(directory)
    folder=directory/'sky_context'/context_stage if context_stage else directory/'sky_depth'
    folder.mkdir(parents=True,exist_ok=True)
    record=folder/'capture.json'
    if record.is_file():
        previous=read(record)
        if previous['sources']!=[list(src) for src in sources] or previous['original_frames']!=frames:
            raise failure('request_changed','空の深度を確認した画像と再開時の画像が一致しません。')
        return previous['frames']

    manifest=[]
    rows=[]
    for index,(stage,frame_index) in enumerate(sources):
        assets=directory/(stage+'_assets')
        source_rgb=assets/f'frames_{frame_index}_imageAsset.png'
        source_depth=assets/f'frames_{frame_index}_depth_depthAsset.exr'
        if not source_rgb.is_file() or not source_depth.is_file():
            continue
        intr=frames[index]['camera']['intrinsics']
        size=[intr['width'],intr['height']]
        view_id=f'depth_{index:03d}'
        with Image.open(source_rgb) as rgb:
            if list(rgb.size)!=size:
                continue
            rgb.convert('RGB').save(folder/(view_id+'.png'))
        manifest.append({'id':view_id})
        rows.append({'id':view_id,'index':index,'depth':str(source_depth.resolve()),'size':size,
                     'mask':str((folder/(view_id+'_cut.png')).resolve()),
                     'output':str((folder/(view_id+'.exr')).resolve())})

    filtered=copy.deepcopy(frames)
    summary={'original_frames':frames,'sources':sources,'frames':filtered,
             'status':'no_aligned_depth','masked_frames':0}
    if not rows:
        save(record,summary)
        return filtered
    save(folder/'views.json',{'views':manifest})
    label = f'{context_stage} の参照画像' if context_stage else '3D再構成に使う画像'
    print(f'Atlas：{label}の空の深度を確認しています。',flush=True)
    try:
        ensure(folder,positive_only=True)
    except (PipelineError,OSError):
        summary['status']='segmentation_unavailable'
        save(record,summary)
        print(f'Atlas：{label}の空を識別できませんでした。後続の空確認へ進みます。',flush=True)
        return filtered

    selected=[]
    for row in rows:
        shape=tuple(reversed(row['size']))
        sky=load_sky(folder,row['id'],shape)
        if sky is None:
            continue
        foreground=load_foreground(folder,row['id'],shape)
        mask=sky_only(sky,foreground)
        if mask.any() and mask.mean()<.85:
            Image.fromarray(mask.astype(np.uint8)*255).save(row['mask'])
            selected.append(row)
    _write_depths(folder,selected)
    for row in selected:
        output=Path(row['output'])
        if not output.is_file():
            continue  # The provider already reported no finite depth there.
        asset=_upload_depth(output,client)
        # Atlas can use either confidence or log depth from the original bundle.
        # Supply only the corrected linear depth so invalidated pixels stay empty.
        filtered[row['index']]['depth']={'depthAsset':asset}
        summary['masked_frames']+=1
    summary['status']='masked' if summary['masked_frames'] else 'no_finite_sky_depth'
    save(record,summary)
    print(f'Atlas：空に有限の深度があった {summary["masked_frames"]} 枚を補正しました。',flush=True)
    return filtered


def gather_context_masks(directory, frames, sources):
    """Archive the exact accepted RGBD inputs and their already-calculated sky masks."""
    directory = Path(directory)
    output = directory / 'sky_depth'
    masks = Path('semantic_guard/masks/output')
    at_stage = {}
    original = []
    available = 0
    for index, (frame, (stage, number)) in enumerate(zip(frames, sources, strict=True)):
        folder = directory / 'sky_context' / stage
        if stage not in at_stage:
            record = read(folder / 'capture.json')
            at_stage[stage] = {tuple(source): (i, raw, saved)
                               for i, (source, raw, saved) in enumerate(zip(
                                   record['sources'], record['original_frames'], record['frames'], strict=True))}
        i, raw, saved = at_stage[stage][stage, number]
        if frame != saved:
            raise failure('request_changed','参照画像と3D再構成の深度記録が一致しません。')
        original.append(raw)
        prior = folder / masks / f'depth_{i:03d}'
        if not (prior / 'sky_mask.png').is_file():
            continue
        target = output / masks / f'depth_{index:03d}'
        target.mkdir(parents=True, exist_ok=True)
        for name in ('sky_mask.png', 'building_mask.png', 'mask.png', 'surface_mask.png'):
            if (prior / name).is_file():
                shutil.copy2(prior / name, target / name)
        available += 1
    corrected = sum(a['depth'] != b['depth'] for a, b in zip(original, frames, strict=True))
    status = ('incomplete_masks' if available != len(frames) else
              'masked' if corrected else 'no_finite_sky_depth')
    summary = {'status': status, 'masked_frames': corrected, 'checked_frames': available,
               'sources': sources, 'original_frames': original, 'frames': frames}
    save(output / 'capture.json', summary)
    return summary


def without_sky_samples(directory, grid, stage, index):
    """Keep camera placement and depth-overlap checks off the same sky pixels."""
    path = Path(directory) / 'sky_context' / stage / f'depth_{index:03d}_cut.png'
    if not path.is_file():
        return grid
    with Image.open(path) as image:
        if image.size != (grid['width'], grid['height']):
            raise failure('sky_depth', '空のマスクと視点配置用の深度のサイズが一致しません。')
        sky = np.asarray(image.convert('L')) > 127
    return {**grid, 'samples': [sample for sample in grid['samples'] if not sky[int(sample[1]), int(sample[0])]]}


def _write_depths(folder,rows):
    if not rows:
        return
    from streetlab.sky_cleanup import find_blender
    from streetlab.quest_runtime import blender_environment
    job=folder/'mask_depth_job.json'
    save(job,rows)
    with (folder/'mask_depth.log').open('w',encoding='utf-8') as log:
        result=subprocess.run([str(find_blender()),'--background','--factory-startup','--disable-autoexec',
            '--python-exit-code','1','--python',str(CODE_DIR/'atlas_depth_blender.py'),'--','mask-sky',str(job)],
            stdout=log,stderr=subprocess.STDOUT,timeout=240,env=blender_environment(os.environ),
            creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
    if result.returncode:
        raise failure('sky_depth','空の深度を補正できませんでした。sky_depth/mask_depth.log を確認してください。')


def _upload_depth(path,client):
    record=path.with_suffix('.asset.json')
    content=path.read_bytes()
    if not content.startswith(bytes.fromhex('762f3101')) or len(content)>=10*1024*1024:
        raise failure('sky_depth','補正した深度EXRの形式またはサイズが不正です。')
    digest=hashlib.sha256(content).hexdigest()
    if record.is_file() and (previous:=read(record))['sha256']==digest:
        return previous['asset']
    response=client.api('assets',{'asset':{'displayName':path.name,
                'base64':base64.b64encode(content).decode('ascii')}})
    if response.get('state')!='READY' or not response.get('id'):
        raise failure('sky_depth','空を除いた深度をAtlasに保存できませんでした。')
    asset={'assetId':response['id']}
    save(record,{'sha256':digest,'asset':asset})
    return asset
