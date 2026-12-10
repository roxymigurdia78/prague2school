"""Describe partial lighting work and locate resumable runs without inference."""
import json
from pathlib import Path


def read(path, default=None):
    fallback={} if default is None else default
    try:
        value=json.loads(Path(path).read_text(encoding='utf-8-sig'))
        return value if isinstance(value,type(fallback)) else fallback
    except (OSError, ValueError):
        return fallback


def counts(folder):
    folder=Path(folder)
    state=read(folder/'state.json')
    history=state.get('history',[])
    history=history if isinstance(history,list) else []
    comparisons=0
    candidates=set()
    for path in (folder/'comparisons').glob('*.json'):
        row=read(path)
        order=row.get('order')
        if (row.get('winner') not in ('A','B','tie') or not isinstance(row.get('image'),str)
                or not isinstance(order,list) or len(order)!=2
                or any(not isinstance(value,str) for value in order)):
            continue
        expected={'A':order[0],'B':order[1],'tie':None}[row['winner']]
        if 'chosen' not in row or row['chosen']!=expected:
            continue
        comparisons+=1
        candidates.update(value for value in order if value!='initial')
    pending=read(folder/f'round-{len(history)+1:03}.json',[])
    return {'completed_rounds':len(history),'image_judgments':comparisons,
            'compared_candidates':len(candidates),
            'pending_candidates':len(pending) if isinstance(pending,list) else 0,
            'initial_only':not history}


def owned_runs(build):
    build=Path(build).resolve()
    result=[]
    for path in build.glob('lighting_search*/*/run.json'):
        folder=path.parent.resolve()
        if not folder.is_relative_to(build) or not (folder/'state.json').is_file():
            continue
        metadata=read(path)
        source=metadata.get('build_dir')
        if not isinstance(source,str) or Path(source).resolve()!=build:
            continue
        result.append((folder,metadata,path.stat().st_mtime))
    return sorted(result,key=lambda row:row[2],reverse=True)


# Prior versions use the same proposals and judging for unchanged inputs.
# Accept both line endings and keep checking the input fingerprint separately.
COMPATIBLE_IMPLEMENTATIONS = {
    '3938db75abafcd83936147e49ab308da544ebf9953f8a7d818c0573f5e97bc66',
    '5eddb81c4948ae64b5698ffd95fb20920134fe00ea63bad2ff594551e36918bd',
    '0c982c94d105bb40cc220cd9a7c85f9b5eed52d54ac422d01330fee44414b6dd',
    '858979635f75f25c4ef7f8e984b5fb909ee8e44ef0a091acdcabe8cdbbde1343',
    '777586cdbdb9e0bd495c8c039a9635f0281a484ca2dd4d025146fc5e7dbcce27',
    'e853a6af1a79dc4bfa43aa18184da5148fce3494402a5a3aa29b5d88398c601c',
    'f3e684027da3074eb0ac12099b44a803ea8c27f04210fbf3eb4d0b0bfdd75554',
    'c027a1dc89aca16952297b856b78a87ec104d66e3942dce1cce36c2befcda67d',
}


def resume_identity(identity, implementation):
    guidance = identity.get('feature_guidance') or {}
    if isinstance(guidance, dict) and guidance.get('search_implementation') in COMPATIBLE_IMPLEMENTATIONS:
        return {**identity, 'feature_guidance': {**guidance, 'search_implementation': implementation}}
    return identity


def resume_priority(folder, timing):
    progress = counts(folder)
    elapsed, finished = lighting_time(folder, timing)
    return progress['completed_rounds'], progress['image_judgments'], finished, elapsed


def compatible_captures(build, model=None, *, placement='auto'):
    """Find the exact saved scene and baseline photos for each owned lighting run."""
    from hashlib import sha256
    from streetlab import lighting_search
    from streetlab.lighting_checkpoint import captures, checkpoint_path, load_checkpoint

    build = Path(build).resolve()
    runs = owned_runs(build)
    if not runs:
        return {}
    available = {}
    for context, result in captures(build, placement):
        available.setdefault(context[5], (context, result))
    checked = set()
    implementation = sha256(Path(lighting_search.__file__).read_bytes()).hexdigest()
    compatible = {}
    for folder, metadata, _ in runs:
        if model is not None and metadata.get('model') != model:
            continue
        identity = read(folder/'state.json').get('identity')
        if not isinstance(identity, dict):
            continue
        identity = resume_identity(identity, implementation)
        guidance = identity.get('feature_guidance') or {}
        if not isinstance(guidance, dict) or guidance.get('search_implementation', implementation) != implementation:
            continue
        signature = identity.get('input')
        if not isinstance(signature, str):
            continue
        checkpoint = checkpoint_path(build, signature)
        if signature not in checked and checkpoint is not None and checkpoint.is_dir():
            available[signature] = load_checkpoint(build, signature, placement)
            checked.add(signature)
        if available.get(signature) is not None:
            compatible[folder] = available[signature]
    return compatible


def resume_source(build, model=None, *, placement='auto', strict=False, timing=None, requested=None):
    """Honor an explicit history choice, or choose the furthest compatible run."""
    runs = [(folder, modified) for folder, metadata, modified in owned_runs(build)
            if model is None or metadata.get('model') == model]
    if not runs and requested is None:
        return None
    available = compatible_captures(build, model, placement=placement)
    if requested is not None:
        selected = Path(requested).resolve()
        if selected in available:
            return selected
    else:
        ranked = sorted(((resume_priority(folder, timing or {}), modified, folder)
                         for folder, modified in runs), reverse=True)
        if ranked and (not strict or ranked[0][2] in available or not any(ranked[0][0])):
            return next((folder for _, _, folder in ranked if folder in available), None)
    from streetlab.pipeline_errors import PipelineError
    raise PipelineError('lighting_resume_mismatch', 'local',
        '選んだ照明ループの撮影データを確認できません。世界の一覧の「照明の履歴」で記録を確認してください。'
        '保存済みの判定や実行時間は残っています。')


def lighting_time(source, timing):
    """Recover cumulative time, using previously written artifacts for old runs."""
    from streetlab.work_clock import seconds

    used, finished = 0, False
    if source is None:
        return used, finished
    parent = source.parent
    seen = set()
    while source and source not in seen and source.parent == parent:
        seen.add(source)
        clock = read(source / 'lighting_clock.json')
        if clock:
            return used + seconds(clock.get('elapsed_seconds')), finished or clock.get('status') == 'complete'
        measured = read(source / 'studio_timing.json').get('loop_seconds')
        summary = read(source / 'summary.json')
        same_run = timing.get('search_dir') == str(source)
        phase = timing.get('phase') if same_run else None
        finished |= bool(summary.get('stop_reason')) or phase in {'finalizing', 'evaluation_export'}
        metadata_file = source / 'run.json'
        metadata = read(metadata_file)
        if not metadata or not metadata_file.is_file():
            break
        if measured is not None:
            used += seconds(measured)
        else:
            start = seconds(timing.get('phase_started_at')) if phase == 'lighting' else 0
            start = start or metadata_file.stat().st_mtime
            artifacts = [source / 'state.json', *source.glob('round-*.json'),
                         *source.glob('comparisons/*.json'), *source.glob('candidates/*/blender.log')]
            end = max([start, *(p.stat().st_mtime for p in artifacts if p.is_file())])
            if phase == 'lighting':
                end = max(end, seconds(timing.get('stopped_at')))
            used += min(seconds(metadata.get('minutes')) * 60, max(0, end - start))
        previous = metadata.get('resume_from')
        source = Path(previous).resolve() if isinstance(previous, str) and previous else None
    return used, finished


def active_run(build, started_at):
    for folder,_,modified in owned_runs(build):
        if modified>=started_at-1:
            return folder
    return None


def annotate(folder):
    from streetlab.cleanup_convergence import save
    folder=Path(folder)
    data=counts(folder)
    summary=read(folder/'summary.json')
    summary['progress_counts']=data
    summary['selection_status']='initial_only_pending_round' if data['initial_only'] else 'completed_rounds'
    save(folder/'summary.json',summary)
    return data
