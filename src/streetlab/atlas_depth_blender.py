"""Read linear EXR with Blender, avoiding a separate OpenEXR installation."""
import json
import math
from pathlib import Path
import sys
import bpy


def sample(depth_file, output, confidence_file=None):
    image = bpy.data.images.load(str(depth_file), check_existing=False)
    image.colorspace_settings.name = 'Non-Color'
    width, height = image.size
    channels = image.channels
    import array
    pixels = array.array('f', [0]) * (width*height*channels)
    image.pixels.foreach_get(pixels)
    confidence = None
    if confidence_file:
        conf = bpy.data.images.load(str(confidence_file), check_existing=False)
        conf.colorspace_settings.name = 'Non-Color'
        if tuple(conf.size) != (width, height):
            raise ValueError('Confidence/depth size mismatch')
        confidence = array.array('f', [0]) * (width*height*conf.channels)
        conf.pixels.foreach_get(confidence)
    samples = []
    for row in range(31):
        v = round((row+.5)*height/31)
        for col in range(51):
            u = round((col+.5)*width/51)
            # API image coordinates are top-left; Blender pixels are bottom-left.
            offset = (height-1-v)*width+u
            value = pixels[offset*channels]
            if math.isfinite(value) and value > 0 and (confidence is None or confidence[offset*conf.channels] > 0):
                samples.append([u, v, value])
    Path(output).write_text(json.dumps({'width': width, 'height': height, 'samples': samples}, allow_nan=False), encoding='utf-8')


def mask_depth(rows):
    import numpy as np
    scene=bpy.context.scene
    scene.view_settings.view_transform='Raw'
    scene.render.image_settings.file_format='OPEN_EXR'
    scene.render.image_settings.color_mode='RGB'
    scene.render.image_settings.color_depth='32'
    scene.render.image_settings.exr_codec='ZIP'
    for row in rows:
        depth=bpy.data.images.load(row['depth'],check_existing=False)
        mask=bpy.data.images.load(row['mask'],check_existing=False)
        width,height=depth.size
        if (width,height)!=tuple(mask.size) or [width,height]!=row['size']:
            raise ValueError('Sky mask and depth must use the camera pixel grid')
        depth.colorspace_settings.name='Non-Color'
        mask.colorspace_settings.name='Non-Color'
        values=np.empty(width*height*depth.channels,dtype=np.float32)
        pixels=np.empty(width*height*mask.channels,dtype=np.float32)
        depth.pixels.foreach_get(values)
        mask.pixels.foreach_get(pixels)
        z=values[::depth.channels].copy()
        invalid=~np.isfinite(z)|(z<=0)
        cut=(pixels[::mask.channels]>.5)&~invalid
        z[invalid|cut]=0
        result=bpy.data.images.new('Atlas linear depth',width=width,height=height,alpha=False,float_buffer=True)
        result.colorspace_settings.name='Non-Color'
        rgba=np.ones((len(z),4),dtype=np.float32)
        rgba[:,:3]=z[:,None]
        result.pixels.foreach_set(rgba.ravel())
        output=Path(row['output'])
        if cut.any():
            result.save_render(str(output),scene=scene)
        for picture in (depth,mask,result):
            bpy.data.images.remove(picture)


if __name__ == '__main__':
    arguments = sys.argv[sys.argv.index('--')+1:]
    if arguments[0]=='mask-sky':
        mask_depth(json.loads(Path(arguments[1]).read_text(encoding='utf-8')))
    else:
        sample(*arguments)
