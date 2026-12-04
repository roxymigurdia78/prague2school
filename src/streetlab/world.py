"""Atlas adapter retaining Prague's generate/mesh/local-GLB pipeline contract."""
import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path

from streetlab import atlas_world
from streetlab.atlas_client import Client, read as read_json, save as save_json, failure, world_lock
from streetlab.paths import ROOT
from streetlab.world_api import load_api_key

OUT = ROOT / 'outputs/prague'
JST = timezone(timedelta(hours=9))
# Legacy callers use these keys as argparse choices, NOT as cost estimates.
GENERATION_CREDITS = {name: (0, 0) for name in atlas_world.PROFILES}


def generation_payload(model, name, prompt_file=None, *, images=None):
    if images and prompt_file is None:
        text=('The same static environment shown in the reference images. '
              'Preserve its layout, architecture, materials, proportions and appearance.')
    else:text = Path(prompt_file or ROOT/'config/world_prompt.txt').read_text(encoding='utf-8-sig').strip()
    if not images:
        from streetlab.atlas_inputs import town_prompt
        suffix_file=ROOT/'config/marble_lighting.txt'
        suffix=suffix_file.read_text(encoding='utf-8-sig') if suffix_file.exists() else ''
        text=town_prompt(text,atlas_world.settings(),suffix)
    return atlas_world.request(text, model, images=images)


def latest_output():
    candidates = [p for p in (ROOT/'outputs/worlds').glob('*') if p.is_dir()]
    return max(candidates, key=lambda p:p.name) if candidates else None


def unfinished_generation(path):
    return (path/'generate_request.json').exists() and not (path/'world.json').exists()


def select_output(action, run_dir=None, resume=False):
    if run_dir:
        directory = Path(run_dir)
        if not directory.is_absolute():
            directory = ROOT/directory
    else:
        latest = latest_output()
        if action != 'generate' or resume or latest and unfinished_generation(latest):
            if latest is None:
                raise failure('resume', '再開できる世界がありません。')
            return latest
        directory = ROOT/'outputs/worlds'/datetime.now(JST).strftime('%Y%m%d_%H%M%S_%f')
    if action != 'generate' and not directory.is_dir():
        raise failure('directory', '世界の保存フォルダがありません。')
    directory.mkdir(parents=True, exist_ok=True)
    return directory.resolve()


def read(name):
    return read_json(OUT/name)


def save(name, data):
    save_json(OUT/name, data)


def main(argv=None):
    global OUT
    parser = argparse.ArgumentParser(description='Atlasで生成し、研究用のテクスチャ付きGLBを保存')
    parser.add_argument('action', choices=['generate','mesh'])
    parser.add_argument('--run-dir', type=Path)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--prompt-file', type=Path)
    parser.add_argument('--model', choices=atlas_world.PROFILES)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--image-file',type=Path,action='append',help='同じ空間のPNG/JPEGを1〜8枚')
    parser.add_argument('--preview-only',action='store_true',help='視点画像の確認で止める')
    parser.add_argument('--mesh-upgrade',action='store_true',help='保存済みSPZのGLB変換を新設定で別途試す')
    args = parser.parse_args(argv)
    if args.action!='generate' and (args.image_file or args.preview_only):
        parser.error('--image-file / --preview-only は generate 用です。')
    if args.action!='mesh' and args.mesh_upgrade:
        parser.error('--mesh-upgrade は mesh 用です。')
    if args.dry_run:
        if args.action != 'generate' or args.resume:
            parser.error('--dry-run は新規 generate の内容確認用です。')
        import json
        print(json.dumps(generation_payload(args.model or 'atlas-refined', '', args.prompt_file,images=args.image_file), ensure_ascii=False, indent=2))
        print('内容確認のみ。Atlas通信・生成・ファイル保存はしていません。')
        return
    OUT = select_output(args.action, args.run_dir, args.resume)
    print('Atlasの保存先:', OUT, flush=True)
    client = Client(load_api_key())
    with world_lock(OUT):
        if args.action == 'generate':
            if (OUT/'generate_request.json').exists():
                payload = read('generate_request.json')
                if args.model and payload['model'] != args.model:
                    raise failure('request_changed', '同じ世界の生成設定は変更できません。')
                if args.image_file:
                    from streetlab.atlas_inputs import image_sources
                    if image_sources(args.image_file)!=payload.get('source_images'):
                        raise failure('request_changed','再開する世界の入力画像が変わっています。')
                if args.prompt_file and payload['world_prompt']['text_prompt'] != args.prompt_file.read_text(encoding='utf-8-sig').strip():
                    raise failure('request_changed', '再開時の世界の説明が変更されています。')
            else:
                if args.resume:
                    raise failure('resume', '再開する生成記録がありません。')
                handoff=OUT.parent/'marble_request.json'
                if args.image_file and OUT.name=='world' and handoff.is_file():
                    raise failure('request_changed','確認済みの文章の世界に画像を追加できません。別の保存先を指定してください。')
                if OUT.name=='world' and handoff.is_file():
                    payload=read_json(handoff)
                    if payload.get('provider')!='atlas' or args.model and payload.get('model')!=args.model:
                        raise failure('request_changed','内容確認時のAtlas設定と生成モデルが一致しません。')
                    if args.prompt_file and payload['world_prompt']['text_prompt']!=args.prompt_file.read_text(encoding='utf-8-sig').strip():
                        raise failure('request_changed','内容確認後に英文が変わりました。再度内容を確認してください。')
                else:
                    payload = generation_payload(args.model or 'atlas-refined', OUT.name, args.prompt_file,images=args.image_file)
            atlas_world.generate(OUT, payload, client,preview_only=args.preview_only)
        else:
            atlas_world.mesh(OUT, client,upgrade=args.mesh_upgrade)


if __name__ == '__main__':
    main()
