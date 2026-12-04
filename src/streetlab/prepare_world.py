"""One entry point: GLB -> open sky -> residual cleanup -> non-emissive dark scene."""
import argparse
from datetime import datetime
from pathlib import Path

from streetlab import sky_cleanup
from streetlab import sky_cleanup_polish
from streetlab import sky_residual_loop
from streetlab import sky_budget
from streetlab.cleanup_convergence import Progress,load_policy,geometry,read,save,REASONS,legacy_reviews


def prepare_base(args):
    policy=load_policy()
    print(f'清掃の終了条件: 追加修復なし／小さい変化が{policy["stable_rounds"]}回連続／形状不変／確認上限{policy["max_reviews"]}回',flush=True)
    if args.continue_dir:
        progress_file=args.continue_dir/'cleanup_progress.json'
        count=read(progress_file)['reviews_completed'] if progress_file.exists() else legacy_reviews(args.input)
        if count>=policy['max_reviews']:
            print(f'既に{count}回確認済みです。新しいHPC確認は行わず、最後の保護を反映して保存します。',flush=True)
    options=[str(args.input),'--quality','thorough','--source-up',args.source_up,'--model',args.model]
    if args.env_file:options+=['--env-file',str(args.env_file)]
    if args.continue_dir:options+=['--continue-dir',str(args.continue_dir)]
    if args.snapshot_root:options+=['--snapshot-root',str(args.snapshot_root)]
    cleaned=sky_cleanup.main(options)
    from streetlab.sky_cleanup_review import review
    state=cleaned/'preparation.json'
    progress=Progress(cleaned,args.input,policy)
    def publish_base():
        if args.snapshot_root:
            from streetlab.preparation import snapshot
            sky_cleanup_polish.save_clean_scene(cleaned)
            from streetlab.sky_checkpoint import source_hash
            snapshot(cleaned,args.snapshot_root,source_sha256=source_hash(args.input),
                     comparison_images_complete=read(cleaned/'report.json').get('comparison_images_complete',False))
    # Keep a complete immutable base before expensive review starts.
    publish_base()

    def complete(output,reason,mode):
        digest=geometry(cleaned)['sha256']
        last=progress.data['history'][-1] if progress.data['history'] else {}
        save(state,{'polished':str(output),'cleanup_sha256':digest,'status':'complete',
            'output_mode':mode,'termination_reason':reason,'reviews_completed':progress.count,
            'policy':progress.policy,'last_review_added_regions':last.get('added_regions'),
            'final_review_added_regions':0 if reason=='no_new_protection' else None,
            'final_review_skipped':reason!='no_new_protection'})
        progress.finish(reason)
        print('清掃終了:',REASONS[reason],f'（確認 {progress.count}回）',flush=True)
        return output

    def finish_base(reason):
        # Publish the rebuilt, protected base; do not perform another
        # destructive polish pass after the feedback budget is exhausted.
        print('現在の保護を反映した形を残し、清掃済みファイルを保存します。',flush=True)
        sky_cleanup_polish.save_clean_scene(cleaned)
        return complete(cleaned,reason,'bounded_base')

    def inspect(phase,after):
        sky_budget.checkpoint()
        print(f'清掃確認 {progress.count+1}/{progress.policy["max_reviews"]}: {phase}',flush=True)
        added=review(cleaned,after_folder=after,env_file=args.env_file,model=args.model)
        progress.record_review(phase,added,after)
        return added

    def rebuild():
        before=geometry(cleaned)
        options=[str(args.input),'--continue-dir',str(cleaned),'--model',args.model]
        if args.snapshot_root:options+=['--snapshot-root',str(args.snapshot_root)]
        if args.env_file:options+=['--env-file',str(args.env_file)]
        sky_cleanup.main(options)
        publish_base()
        return progress.record_rebuild(before,geometry(cleaned))

    if progress.data.get('legacy_rounds'):
        print('以前の処理から引き継いだ確認回数:',progress.data['legacy_rounds'],flush=True)
    try:
        if (cleaned/'report.json').is_file() and read(cleaned/'report.json').get('semantic_sky_positive_masks'):
            # Dense segmentation already supplies the deletion mask. Check its
            # architectural losses once, apply repairs, then spend the remaining
            # time on the VLM sky-remnant audit rather than repeated protection.
            sky_budget.checkpoint()
            if not progress.exhausted:
                added=inspect('建物・屋根の保護確認',cleaned)
                if added:rebuild()
            output=finish_base('semantic_base')
            return output,state
        while True:
            sky_budget.checkpoint()
            if progress.exhausted:
                output=finish_base('max_reviews');break
            added=inspect('蓋除去後',cleaned)
            if not added:
                if progress.exhausted:
                    output=finish_base('max_reviews');break
                digest=geometry(cleaned)['sha256']
                saved=read(state) if state.exists() else {}
                if saved.get('cleanup_sha256')==digest and Path(saved['polished'])!=cleaned:
                    polished=Path(saved['polished'])
                else:
                    polished=cleaned.parent/(datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_polished')
                    save(state,{'polished':str(polished),'cleanup_sha256':digest})
                sky_budget.checkpoint()
                options=[str(cleaned),'--continue-dir',str(polished),'--model',args.model]
                if args.env_file:options+=['--env-file',str(args.env_file)]
                output=sky_cleanup_polish.main(options)
                added=inspect('仕上げ後',output)
                if not added:
                    output=complete(output,'no_new_protection','polished');break
            # Always apply the last accepted repairs before a bounded exit.
            reason=rebuild()
            if reason or progress.exhausted:
                output=finish_base(reason or 'max_reviews');break
    except sky_budget.SkyTimeLimit:
        output=finish_base('time_limit')
    return output,state


def main(argv=None):
    parser=argparse.ArgumentParser(description='GLBの蓋を除き、照明をゼロから置ける状態にします。')
    parser.add_argument('input',nargs='?',type=Path,help='元の見た目付きGLB')
    parser.add_argument('--cleaned-dir',type=Path,help='蓋の除去済みフォルダーを使う（APIなし）')
    parser.add_argument('--source-up',choices=('marble','gltf'),default='gltf')
    parser.add_argument('--model',default=sky_cleanup.DEFAULT_MODEL)
    parser.add_argument('--env-file',type=Path)
    parser.add_argument('--continue-dir',type=Path,help='最初の空除去処理を再開')
    parser.add_argument('--snapshot-root',type=Path)
    args=parser.parse_args(argv)
    if args.cleaned_dir:
        if args.input or args.continue_dir:parser.error('--cleaned-dirは単独で使ってください。')
        output=args.cleaned_dir.resolve()
        if not (output/'sky_review.blend').is_file():parser.error('除去済みのsky_review.blendがありません。')
        sky_cleanup_polish.save_clean_scene(output)
    else:
        if not args.input:parser.error('GLBを指定してください。')
        with sky_budget.reserve_tail():
            output,state=prepare_base(args)
    if not args.cleaned_dir:
        output=sky_residual_loop.run(output,model=args.model,env_file=args.env_file)
        prepared_state=read(state)
        prepared_state.update(polished=str(output),residual_cleanup=sky_residual_loop.summary(output))
        save(state,prepared_state)
    print('完了。照明を置くファイル: '+str(output/'street_relight.blend'),flush=True)
    print('GLB: '+str(output/'street_relight.glb'),flush=True)
    return output


if __name__=='__main__':main()
