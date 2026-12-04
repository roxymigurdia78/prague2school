"""A render-free, zero-light baseline retained before optional preparation starts."""
import json
from pathlib import Path
import shutil
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from streetlab.sky_cleanup_blender import prepare
from streetlab.finalize_world_blender import main as finalize


def main(request_file):
    request=json.loads(Path(request_file).read_text(encoding='utf-8'))
    output=Path(request['output'])
    output.mkdir(parents=True,exist_ok=True)
    prepare(output,{'source':request['source'],'source_up':'gltf','camera':None,
                    'quality':'quick','baseline_only':True})
    shutil.copy2(output/'prepared.blend',output/'sky_review.blend')
    finalize(output)


if __name__=='__main__':main(sys.argv[sys.argv.index('--')+1])
