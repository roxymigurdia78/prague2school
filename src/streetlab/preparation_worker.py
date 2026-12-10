"""Owned preparation child: publish only completed artifacts; no automatic retry."""
import json
from pathlib import Path
import sys
import time
import traceback

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from streetlab.cleanup_convergence import save,read
from streetlab.pipeline_errors import error_details,PipelineError


def main(request_file):
    request=json.loads(Path(request_file).read_text(encoding='utf-8'))
    response=Path(request['response'])
    try:
        step=request['step']
        if step=='cleanup':
            from streetlab import prepare_world,sky_budget
            from streetlab.build_world import cleanup_state,cleanup_complete,base_cleanup_complete
            from streetlab.sky_completion import sky_verified
            source=Path(request['source'])
            from streetlab.sky_checkpoint import source_hash
            original_digest=source_hash(source)
            checkpoint,prepared=cleanup_state(source)
            from streetlab.cleanup_cache import refresh_atlas_checkpoint
            from streetlab.sky_cleanup import DEFAULT_MODEL, SKY_SURVEY_REVISION
            refreshed=refresh_atlas_checkpoint(source,checkpoint,DEFAULT_MODEL)
            if refreshed!=checkpoint:
                checkpoint,prepared=refreshed,None
            if checkpoint is None and not request.get('fresh_preparation'):
                from streetlab.cleanup_cache import reuse_analysis
                from streetlab.sky_cleanup import ROOT,DEFAULT_MODEL
                checkpoint = reuse_analysis(source, ROOT / 'outputs/sky_cleanup', DEFAULT_MODEL,
                                            survey_revision=SKY_SURVEY_REVISION)
            if not cleanup_complete(checkpoint,prepared):
                args=[str(source),'--snapshot-root',request['snapshot_root']]
                if checkpoint:args+=['--continue-dir',str(checkpoint)]
                seconds=request['seconds']
                # Leave time to persist the current checkpoint before the parent
                # stops the worker. Long runs do not need a percentage-sized gap.
                soft_seconds = seconds - min(90, seconds * .05)
                deadline = None
                if request.get('deadline_file'):
                    from streetlab.work_clock import watched_number
                    deadline = watched_number(Path(request['deadline_file']), 'deadline', time.monotonic() + soft_seconds)
                with sky_budget.limit(soft_seconds / 60, deadline=deadline):
                    if base_cleanup_complete(checkpoint,prepared):
                        from streetlab import sky_residual_loop
                        print('蓋の除去結果を再利用し、未完了の空の線・面の確認から再開します。',flush=True)
                        prepared=sky_residual_loop.run(prepared)
                        state=read(checkpoint/'preparation.json')
                        state.update(polished=str(prepared),residual_cleanup=sky_residual_loop.summary(prepared))
                        save(checkpoint/'preparation.json',state)
                    else:
                        prepared=prepare_world.main(args)
            if source_hash(source)!=original_digest:
                raise PipelineError('sky_source_changed','local','清掃中に元GLBが変わりました。別の形状を混ぜず停止しました。')
            checkpoint,_=cleanup_state(source)
            state=read(checkpoint/'preparation.json') if checkpoint else {}
            review_incomplete=state.get('termination_reason')=='time_limit' or not sky_verified(state)
            residual=state.get('residual_cleanup') or {}
            save(response,{'status':'complete','prepared':str(prepared),'source_sha256':original_digest,
                           'sky_review_incomplete':review_incomplete,
                           'sky_unconfirmed_views':residual.get('unconfirmed_views',[])})
        elif step=='inventory':
            from streetlab.build_world import run_inventory
            result=run_inventory(Path(request['build']),Path(request['prepared']),request['config'])
            save(response,{'status':'complete','inventory':result})
        elif step=='roads':
            from streetlab.roads.explore_world import main as explore
            resume=any((Path(request['output'])/name).is_file() for name in ('run.json','geometry_request.json'))
            args=[request['source'],'--resume' if resume else '--output',
                  request['output'],'--plan-only']
            for key in ('eye','step','spacing','rounds','stations','panoramas'):
                args+=['--'+key,str(request['config'][key])]
            explore(args)
            save(response,{'status':'complete','plan':str(Path(request['output'])/'panoramas/capture_plan.json')})
        else:
            raise ValueError('Unknown preparation step')
        return 0
    except (Exception,SystemExit) as exc:
        frames=[{'file':Path(frame.filename).name,'line':frame.lineno,'function':frame.name}
                for frame in traceback.extract_tb(exc.__traceback__)[-6:]]
        original_type=type(exc).__name__
        if isinstance(exc,SystemExit):
            exc=PipelineError('preparation_arguments_invalid','local',
                '準備処理の入力設定または再開元の設定が一致しません。処理ログと今回のbuild/preparation内の記録を確認してください。')
        save(response,{'status':'error','error_type':original_type,'error_frames':frames,
                       **error_details(exc,request['step'])})
        return 1


if __name__=='__main__':
    raise SystemExit(main(sys.argv[1]))
