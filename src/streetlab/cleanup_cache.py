"""Reuse verified raw captures/analysis for byte-identical imported worlds."""
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
import shutil
import uuid

from streetlab.cleanup_convergence import save
from streetlab.sky_checkpoint import source_hash


def reuse_analysis(source, root, model, *, survey_revision=None):
    """Clone a cache, never change another build's preparation or status files."""
    source,root=Path(source).resolve(),Path(root).resolve()
    digest=source_hash(source)
    from streetlab.atlas_sky_geometry import atlas_street_evidence
    atlas = atlas_street_evidence(source)
    needs_roof_views = atlas is not None and (atlas/'roofs_cameras.json').is_file()
    choices=[]
    for job_file in root.glob('*/job.json'):
        try:
            job=json.loads(job_file.read_text(encoding='utf-8'))
            if job.get('sha256')!=digest or job.get('source_up','gltf')!='gltf':continue
            folder=job_file.parent
            manifest=json.loads((folder/'views.json').read_text(encoding='utf-8'))
            if survey_revision is not None and manifest.get('survey_revision') != survey_revision:continue
            views=manifest['views']
            if needs_roof_views and not any(v.get('purpose')=='roof_protection' for v in views):continue
            ids=[v['id'] for v in views]
            if not ids or any(not re.fullmatch(r'[A-Za-z0-9_-]+',name) for name in ids):continue
            required=['prepared.blend','views.json','analysis.json']+[name+'.png' for name in ids]
            if not all((folder/name).is_file() and (folder/name).stat().st_size for name in required):continue
            analysis=json.loads((folder/'analysis.json').read_text(encoding='utf-8'))
            if analysis.get('method')=='dense_semantic_sky':
                masks=folder/'semantic_guard/masks/output'
                if not all((masks/name/'sky_mask.png').is_file() for name in ids):continue
                if (folder/'backend.json').is_file():required.append('backend.json')
            else:
                backend=json.loads((folder/'backend.json').read_text(encoding='utf-8'))
                if backend.get('model')!=model:continue
                required.append('backend.json')
            from streetlab.sky_cleanup import parse_analysis
            parse_analysis(json.dumps(analysis),ids)
            choices.append((folder,job,required))
        except (OSError,ValueError,KeyError,TypeError):
            continue
    if not choices:return None
    previous,job,required=max(choices,key=lambda row:row[0].name)
    root.mkdir(parents=True,exist_ok=True)
    stamp=datetime.now(timezone(timedelta(hours=9))).strftime('%Y%m%d_%H%M%S_%f')
    target=root/(stamp+'_cached_'+uuid.uuid4().hex[:8]);target.mkdir()
    # Final-scene pointers and completion flags belong to the original build.
    # Copy the review counter so importing the same GLB does not reset its bound.
    for name in required:shutil.copy2(previous/name,target/name)
    for name in ('analysis_session.json','sky_protection_review.json','cleanup_progress.json'):
        if (previous/name).is_file():shutil.copy2(previous/name,target/name)
    if (previous/'semantic_guard/masks/output').is_dir():
        shutil.copytree(previous/'semantic_guard/masks/output',target/'semantic_guard/masks/output')
    job.update(source=str(source))
    save(target/'cache_reuse.json',{'source_sha256':digest,'from':str(previous),
                                  'model':model,'world_generation_requested':False})
    # Publish last: a partial copy is never a resumable cache.
    save(target/'job.json',job)
    print('同じGLBの保存済み撮影・分析をコピーして再利用します。',flush=True)
    return target


def refresh_atlas_checkpoint(source, checkpoint, model):
    """Fork archived input masks when the available Atlas cleanup code changed."""
    if checkpoint is None or not (checkpoint/'report.json').is_file():
        return checkpoint
    from streetlab.atlas_sky_geometry import atlas_street_evidence
    from streetlab.sky_cleanup import CLEANUP_ALGORITHM
    report=json.loads((checkpoint/'report.json').read_text(encoding='utf-8'))
    if report.get('cleanup_algorithm')==CLEANUP_ALGORITHM or atlas_street_evidence(source) is None:
        return checkpoint
    return reuse_analysis(source, checkpoint.parent, model)
