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


def resume_source(build, model=None, *, placement='auto'):
    """Same build/model/input only. run_search still verifies full judge identity."""
    from hashlib import sha256
    from streetlab import lighting_search
    runs=[row for row in owned_runs(build) if model is None or row[1].get('model')==model]
    if not runs:return None
    signature=lighting_search.capture_context(Path(build), placement=placement)[5]
    implementation=sha256(Path(lighting_search.__file__).read_bytes()).hexdigest()
    for folder,_,_ in runs:
        state=read(folder/'state.json')
        identity=state.get('identity',{})
        guidance=identity.get('feature_guidance') or {}
        if (identity.get('input') == signature and isinstance(guidance, dict)
                and guidance.get('search_implementation', implementation) == implementation):
            return folder
    return None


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
