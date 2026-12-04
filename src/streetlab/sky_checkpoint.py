"""Publish completed sky geometry before optional comparison rendering."""
import hashlib
from pathlib import Path
import shutil


def publish_geometry(output, snapshot_root=None):
    """Called in Blender; reload the inspection scene after this returns.

    Finalization touches only generated deliverables, never sky_review.blend.
    The checkpoint is explicitly NOT a completed semantic review.
    """
    from streetlab.finalize_world_blender import main as finalize
    from streetlab.preparation import snapshot, read
    output=Path(output)
    root=Path(snapshot_root) if snapshot_root else None
    if root and not (output/'north.json').exists() and (root/'base/north.json').is_file():
        shutil.copy2(root/'base/north.json',output/'north.json')
    finalize(output)
    job=read(output/'job.json',{})
    if root:
        snapshot(output,root,source_sha256=job.get('sha256'),comparison_images_complete=False)
    print('空の形状を保存しました。比較画像が途中でも、この形状から再開できます。',flush=True)


def source_hash(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()
