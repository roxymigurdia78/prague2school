"""Auditable scene constraints and optional photographs for Atlas reconstruction."""
import base64
import hashlib
import re
from pathlib import Path

from streetlab.atlas_client import failure, read, save
from streetlab.world_reference import scene_environment


def add_street_geometry(text, suffix):
    """Explicit editor action; leave the fixed research lighting suffix last."""
    text=text.strip().replace('\r\n','\n');suffix=suffix.strip().replace('\r\n','\n')
    if not text or not text.endswith(suffix):
        raise ValueError('固定照明文付きの英文、またはWindows一括JSONを先に貼り付けてください。')
    return town_prompt(text,{'prompt_structure':'town-block','prompt_layout_revision':'street-capture-v6'},
                       suffix,force=True)


def write_preview(directory,prompt,stages,count):
    from html import escape
    figures=[]
    quality=directory/'rgbd_quality.json'
    statuses={(row['stage'],row['index']):row['accepted'] for row in read(quality)['views']} if quality.is_file() else {}
    for stage in stages:
        data=read(directory/(stage+'_operation.json')).get('response',{})
        for i in range(len(data.get('frames',[]))):
            src=f'{stage}_assets/frames_{i}_imageAsset.png'
            status=statuses.get((stage,i))
            label=' ・ 採用' if status is True else ' ・ 奥行きの一致が不足' if status is False else ''
            figures.append(f'<figure><img src="{src}"><figcaption>{stage} {i+1}{label}</figcaption></figure>')
    page=('<!doctype html><meta charset="utf-8"><title>Atlas 視点確認</title>'
          '<style>body{background:#171717;color:#eee;font:16px sans-serif}'
          'main{display:grid;grid-template-columns:repeat(3,1fr)}figure{margin:8px}img{width:100%}'
          'pre{white-space:pre-wrap}</style><h1>Atlas 視点確認</h1>'
          '<p>道の連続性・床・建物の一致・頭上の空を確認してください。見えない場所は生成による補完です。</p>'
          '<main>'+''.join(figures)+'</main><pre>'+escape(prompt)+'</pre>')
    (directory/'views_preview.html').write_text(page,encoding='utf-8')
    save(directory/'views_preview.json',{'frame_count':count,'stages':stages,'semantic_layout_verified':False})

STREET = re.compile(r'\b(?:street(?!\s+(?:lanterns?|lights?|lamps?))|lane|alley|alleyway|cobblestone)\b|路地|小道|石畳|街路', re.I)
STREET_LAYOUT = '''Street geometry: one continuous outdoor pedestrian lane, approximately 3-4 metres wide,
with two separate rows of buildings along its left and right sides. The lane continues ahead
and behind the starting point, with a clear vanishing point and visible pavement into the distance.
Keep the first stretch straight and unobstructed; any gentle bend or side alley is farther away.
Facades run along the lane, rather than closing across it. The passage is open overhead to real sky.
No enclosed hall, indoor room, circular courtyard, enclosing ring of houses, dead-end wall,
roof across the lane, panoramic wallpaper, fisheye projection, miniature or isolated building.
Human-scale proportions, continuous ground, distinct building depth, doors and windows on the side walls.
Starting view: a rectilinear perspective at pedestrian eye height, about 1.6 metres,
looking lengthwise down the lane, with both pavement edges visible in the foreground.'''

TOWN_LAYOUT_V2 = '''Town layout [town-v2]: a connected, full-scale outdoor neighborhood block.
The main pedestrian street is about 4-6 metres wide, with distinct rows of houses on its left
and right sides. It continues in front of and behind the starting point. Show a visible open
route into the distance, several successive building fronts, and a side-street junction farther
along the main route. Keep the first street segment straight, with bends beyond the junction.
Any small widening remains connected to at least two open street exits. Buildings follow the
street edges; they do not form a closed ring across the route or an enclosed courtyard.
The first view is a wide rectilinear environmental perspective from pedestrian eye height,
with a level horizon, both pavement edges and the continuous ground covering the lower third.
Keep nearby facades far enough from the starting point to show complete ground-floor entrances
and the street beyond them. Roofs are separate, with open sky overhead and between rooflines.
Individual cobbles, mortar joints, window frames, door recesses and roof tiles have real depth
and varied fine-scale detail. Preserve consistent building positions and proportions along the
connected route. No miniature, isolated facade set, panorama painted on enclosing walls,
indoor hall, sealed end wall, overhead lid, or circular enclosure around the starting point.'''

TOWN_LAYOUT_V3 = '''Town layout [town-v3-compact]: one compact, coherent outdoor neighborhood street segment,
at full human scale. The pedestrian lane is about 3-4 metres wide, with separate rows of
buildings along the left and right sides. It continues ahead and behind the starting point,
with a clearly visible open passage and a modest side-street junction near the far end.
Concentrate detailed architecture on this connected street segment rather than a whole city.
Keep the first stretch straight and unobstructed, with bends beyond the junction. Buildings
follow the street edges rather than forming an enclosing ring or a wall across the route.
The first image is a level rectilinear view from pedestrian eye height, showing both pavement
edges, continuous ground in the lower third, full entrances and legible rooflines on both sides.
Show the actual roofs as continuous surfaces with consistent ridges and eaves. They belong to
the same buildings across viewpoints, with open sky above and between separate rooflines.
Preserve the same building positions, heights, windows, doors and roof shapes across views.
Individual cobbles, mortar joints, window frames, door recesses and roof surfaces have varied
fine-scale detail. No miniature, isolated facade set, panorama painted on enclosing walls,
indoor hall, sealed end wall, overhead lid, floating roof fragments or circular enclosure.'''


TOWN_LAYOUT = '''Town layout [lane-v4-narrow]: one continuous, full-scale old-town passage,
about 1.8-2.4 metres from facade to facade, with the same narrow width ahead and behind.
The cobbled walking surface reaches the building thresholds, with only shallow drainage
channels at the edges. The passage itself is the whole street, rather than a thin path
inside a wider road. Two close, separate rows of attached townhouses define its sides.
A door is about 0.85-1.0 metres wide; typical frontages are 3-5 metres across and the two
or three storeys rise about 6-10 metres. These are visual scale anchors, not a measured map.
Concentrate on one connected 20-30 metre stretch. The first 6-8 metres remain open for
walking; a gentle bend farther on limits the view naturally. Add intersections, plazas
or side alleys only when the user's scene description specifically requests them.
Nearby facades occupy the sides of the frame; upper storeys can naturally extend beyond
its top edge. Keep the passage narrow rather than spreading houses apart to fit every roof.
Continuous roofs have coherent clay tiles, ridges, eaves, gutters and plausible thickness.
Door recesses, window reveals, stone thresholds and projecting cornices have real depth.
Materials have restrained, irregular wear: individual cobbles, varied mortar joints,
small plaster repairs and aged timber. Preserve the same doors, windows, facade offsets
and roof geometry across views, with full-size structures rather than decorative panels.
Open space separates the rooflines above the walking route. The scene is a real outdoor
street with ordinary proportions, rather than a stage set, circular display or enclosing
panorama. Use natural material variation rather than repeated identical facades.

Initial photograph: a level rectilinear perspective along the lane from pedestrian eye
height, about 1.6 metres, with a natural 60-70 degree horizontal field of view. The near
pavement and close building edges establish scale. A distant bend provides depth; the
nearest roofs can be cropped instead of widening the street to show them in full.'''

PRAGUE = re.compile(r'\b(?:Prague|Praha)\b|プラハ', re.I)
PRAGUE_LAYOUT = '''Town layout [prague-passage-v5]: a compact, full-scale passage with the proportions of Prague's Old Town.
The main lane is about 2.2-2.8 metres from facade to facade. Worn stone setts run from
threshold to threshold, with a shallow edge gutter. Both rows of attached houses continue
past the foreground. The modeled stretch is about 12-18 metres, centered on this corner.
Set the starting position inside the lane, between two close facades and before the junction.
About 5-7 metres ahead, a side passage about 1.2-1.6 metres wide opens on the right between real building
corners. Its continuous paving meets the main lane at the same level. Show the mouth, a near
jamb and an opposite wall extending several metres past it, so the entrance reads as a path
with depth. It bends out of sight. The main lane continues separately, bending gently left
beyond the entrance. Buildings meet the corners closely and the junction keeps the width of
the lane. The foreground is the same narrow lane, with two nearby walls and visible thresholds.

Use the physical details of historic Prague townhouses: deep window reveals in thick masonry,
recessed timber doors set into worn sandstone surrounds, uneven lime plaster over stone bases,
small repairs and chips at thresholds, and muted cream, dusty rose or ochre where appropriate.
Use authentic, irregular joints between small matte stone setts. Use a few iron brackets fixed
into the walls. Keep plausible story heights, facades with side returns, and continuous tile
roofs with ridges, eaves and gutters. Retain the same materials and building positions between
views. Show ordinary facades with few ornaments and a narrow opening above the actual rooflines.

Initial photograph: a level perspective from about 1.6 metres high, looking along the passage
at a 55-65 degree horizontal field of view. Close parallel facades crop naturally at the frame
edges, and the nearest roofs usually fall outside the top edge. Strong occlusion at the corner,
vertical window jambs and small paving stones give scale. The first view shows the main lane
and the entrance to the side passage from within the lane.'''


STREET_CAPTURE_GUIDANCE = """Street capture: preserve the described layout and scale as one connected place.
Show physical wall returns, recesses, continuous paving and plausible depth at corners.
Keep doors, facades, pavement edges and rooflines in the same positions across viewpoints.
Concentrate detail on the described area that can be explored on foot.

Initial photograph: an ordinary rectilinear photograph from pedestrian eye height inside
the described place. Let nearby walls and upper storeys be cropped by the frame. Visible
surfaces continue beyond the image edges; framing does not define the boundaries of the scene."""

OPEN_SKY_GUIDANCE = """Open air above the street: a pale neutral-gray overcast sky visible only in the
gaps between actual rooflines. Roofs belong to individual buildings. The street stays open
above the paving, with no continuous surface spanning the gap between buildings."""

CANAL_CAPTURE_GUIDANCE = """Canal-side capture: concentrate detail near the starting walkway. If the
modeled length is unspecified, focus on about 15-20 metres of shoreline. Keep the requested
canal width, the houses on the banks, and the walkway at the edge of the water. Preserve the
same roof ridges, eaves, posts and railing joints across viewpoints. Keep the gap between
the rooflines open to the sky and show a continuous water surface below the walkway."""

CANAL_INITIAL_VIEW = """Initial photograph: a level perspective from pedestrian eye height above
the deck of one bank's walkway, looking along the walkway with the deck visible in the
foreground, building entrances on one side and the canal on the other."""

BRIDGE_CAPTURE_GUIDANCE = """Bridge capture: show where the near platform's walking surface meets
the bridge deck, how the deck crosses the open gap, and where the far landing joins the next
platform's walking surface. Preserve the separate platforms, existing railings and open space
around the bridge. Keep the same landings, support connections and rooflines across viewpoints.

Initial photograph: a level view from the near platform looking along the bridge, with the
near landing in the foreground and the far landing visible beyond the deck."""

GENERAL_SCENE_GUIDANCE = """Spatial detail: keep the arrangement, scale, materials and boundaries
described above. Show distinct near, middle and far surfaces where the setting allows.
Give existing edges, seams and junctions physical depth. Preserve the position of each object
and leave the described gaps open as the viewpoint moves. Focus detail on the described area."""

INDOOR_CAPTURE_GUIDANCE = """Indoor capture: retain the described ceiling, overhead structure,
walls, floor and existing openings as part of the same interior. Keep their shape, materials
and positions consistent between views. Show the scene from inside the space."""

UNDERWATER_CAPTURE_GUIDANCE = """Underwater capture: keep the viewpoint below the water surface.
Preserve the described seabed, water surface and any overhead structures across viewpoints.
Show the surface from below wherever it is visible."""

SCENE_DEPTH_GUIDANCE = """Spatial detail: build one continuous place with clearly separated foreground,
middle distance and background. Nearby corners partly hide the surfaces farther along the route.
Recesses, projecting edges and joins have physical depth. Keep the same outlines, gaps and
surface details on the same objects as the viewpoint changes. Give the visible foreground
materials crisp, readable edges and repeat material patterns on the correct surfaces."""

PRAGUE_MATERIAL_GUIDANCE = """Prague material reference for details left unspecified: muted cream,
dusty rose, pale ochre and faded sage lime-plaster facades, with unglazed red clay roof tiles,
weathered sandstone at entrances and matte gray stone paving. Use the materials and colors
specified in the scene wherever given."""


def is_prague_street(description):
    if not PRAGUE.search(description):
        return False
    if re.search(r'\b(?:interior|indoors|inside (?:a|the) (?:room|museum|church|house))\b|室内|屋内', description, re.I):
        return False
    return bool(STREET.search(description) or re.search(
        r'\b(?:old town|historic (?:district|city|quarter)|neighbou?rhood)\b|旧市街|街並み', description, re.I)
        or re.fullmatch(r'\s*(?:Prague|Praha|プラハ)[.!。\s]*', description, re.I))


def is_canal_walk(description):
    return bool(re.search(r'\b(?:canals?|canalside)\b|運河|水路', description, re.I)
                and re.search(r'\b(?:boardwalks?|walkways?|towpaths?|footpaths?|(?:pedestrian|wooden|plank) paths?)\b'
                              r'|遊歩道|木道|板張りの小道', description, re.I)
                and not re.search(r'\b(?:interiors?|indoors)\b|室内|屋内', description, re.I))


def street_scene_kind(description):
    """Classify the physical scene for both prompt finishing and capture."""
    if scene_environment(description) in {'indoor', 'underwater'}:
        return None
    if is_canal_walk(description):
        return 'canal'
    if is_prague_street(description):
        return 'prague'
    if (re.search(r'\b(?:suspended|floating) platforms?\b', description, re.I)
            and re.search(r'\b(?:foot)?bridges?\b', description, re.I)
            and re.search(r'\b(?:passages?|walkways?|pedestrian|paving|landings?)\b', description, re.I)
            and not re.search(r'\b(?:interiors?|indoors|miniatures?)\b', description, re.I)):
        return 'bridge'
    if STREET.search(description):
        return 'street'
    return None


def remove_layout(description):
    """Strip known generated layouts, including customized facade widths."""
    for layout, width in ((PRAGUE_LAYOUT, '2.2-2.8 metres'), (TOWN_LAYOUT, '1.8-2.4 metres')):
        prefix, tail=layout.split(width, 1)
        tail_pattern=re.escape(tail).replace(re.escape('1.2-1.6 metres'),r'[^\n]+')
        pattern=re.escape(prefix)+r'[^\n]+'+tail_pattern
        description=re.sub(pattern,'',description)
    for layout in (TOWN_LAYOUT_V3,TOWN_LAYOUT_V2,STREET_LAYOUT,STREET_CAPTURE_GUIDANCE,
                   OPEN_SKY_GUIDANCE,CANAL_CAPTURE_GUIDANCE,CANAL_INITIAL_VIEW,SCENE_DEPTH_GUIDANCE,
                   PRAGUE_MATERIAL_GUIDANCE,BRIDGE_CAPTURE_GUIDANCE,GENERAL_SCENE_GUIDANCE,
                   INDOOR_CAPTURE_GUIDANCE,UNDERWATER_CAPTURE_GUIDANCE):
        description=description.replace(layout,'')
    return description.strip()


def shared_scene_prompt(text):
    """Upper cameras must not inherit the initial photograph's eye-level view."""
    text=re.sub(r'\n\nInitial photograph:.*?(?=\n\n|$)','',text,flags=re.S)
    return text.replace('Photorealistic eye-level view, immersive, as if standing in the street.','Photorealistic, full-scale physical environment.').strip()


def street_width(text):
    number=r'\d+(?:\.\d+)?(?:\s*[-–]\s*\d+(?:\.\d+)?)?\s*(?:metres?|meters?|m)'
    match=re.search(r'\b(?:street|lane|alley|passage)\b[^\n.]{0,60}?('+number+r')\s+(?:wide|from facade|between)',text,re.I)
    if match and re.search(r'\b(?:doors?|windows?|frontages?)\b',match.group(0)[:match.start(1)-match.start()],re.I):match=None
    if not match:match=re.search(r'('+number+r')\s+wide\s+(?:street|lane|alley|passage)\b',text,re.I)
    return match.group(1) if match else None


def prague_widths(text):
    """Keep explicit dimensions for each route with the route they describe."""
    side_pattern=r'\b(?:side|branch(?:ing)?)\s+(?:alley|lane|passage|street)\b'
    side_parts=[];main_parts=[]
    for clause in re.split(r'(?<=[.!?])\s+|[;\n]|,\s+|\s+and\s+',text):
        (side_parts if re.search(side_pattern,clause,re.I) else main_parts).append(clause)
    return street_width('\n'.join(main_parts)),street_width('\n'.join(side_parts))


SUPPLEMENTARY_DETAIL_PREFIX = '\n\nAdditional physical details: '


def town_prompt(text, config, suffix='', *, force=False, fallback_detail=False):
    """Make structural additions visible in the reviewed prompt before generation."""
    if config.get('prompt_structure','verbatim')!='town-block':return text
    text=text.replace('\r\n','\n');suffix=suffix.strip().replace('\r\n','\n')
    has_suffix=bool(suffix and text.rstrip().endswith(suffix))
    description=text.rstrip()[:-len(suffix)].rstrip() if has_suffix else text.strip()
    description=remove_layout(description)
    original=description.partition(SUPPLEMENTARY_DETAIL_PREFIX)[0]
    environment=scene_environment(original)
    if environment in {'indoor','underwater'}:
        guidance=UNDERWATER_CAPTURE_GUIDANCE if environment=='underwater' else INDOOR_CAPTURE_GUIDANCE
        result = '\n\n'.join((description, guidance))
        return result+'\n\n'+suffix if has_suffix else result
    kind = street_scene_kind(original)
    if kind == 'canal':
        if config.get('prompt_layout_revision') != 'street-capture-v6' or config.get('capture_layout') == 'surround':
            return text
        result = '\n\n'.join((description, CANAL_CAPTURE_GUIDANCE, SCENE_DEPTH_GUIDANCE, CANAL_INITIAL_VIEW))
        return result+'\n\n'+suffix if has_suffix else result
    if kind == 'bridge':
        result = '\n\n'.join((description, BRIDGE_CAPTURE_GUIDANCE))
        return result+'\n\n'+suffix if has_suffix else result
    prague = kind == 'prague'
    if not force and kind is None:
        if not fallback_detail:
            return text
        result = '\n\n'.join((description, GENERAL_SCENE_GUIDANCE))
        return result+'\n\n'+suffix if has_suffix else result
    # Respect an explicit width in the user's description rather than silently
    # replacing it with the narrow-lane default.
    if config.get('prompt_layout_revision')=='street-capture-v6':
        if prague and not STREET.search(original):
            description+=' A compact outdoor stretch of the old town, with stone paving and historic facades.'
        blocks=[description]
        if prague:
            blocks.append(PRAGUE_MATERIAL_GUIDANCE)
        blocks.extend([OPEN_SKY_GUIDANCE,SCENE_DEPTH_GUIDANCE,STREET_CAPTURE_GUIDANCE])
        result='\n\n'.join(blocks)
        return result+'\n\n'+suffix if has_suffix else result
    description=re.sub(r'Continuous buildings surround the viewer,?\s*','',description,flags=re.I)
    if prague:
        main_width, side_width=prague_widths(original)
        layout=PRAGUE_LAYOUT.replace('2.2-2.8 metres',main_width or '2.2-2.8 metres')
        layout=layout.replace('1.2-1.6 metres',side_width or '1.2-1.6 metres')
    else:
        width=street_width(original)
        layout=TOWN_LAYOUT.replace('1.8-2.4 metres',width) if width else TOWN_LAYOUT
    result=layout+'\n\n'+description
    return result+'\n\n'+suffix if has_suffix else result


def scene_prompt(prompt, layout='auto'):
    if layout not in {'auto', 'street', 'surround'}:
        raise failure('config', 'capture_layout は auto / street / surround にしてください。')
    # The research lighting suffix mentions "standing in the street" even for
    # indoor worlds. Detect the user's physical scene, not that fixed suffix.
    description = prompt.split('Photorealistic eye-level view, immersive, as if standing in the street.')[0]
    if scene_environment(remove_layout(description)) in {'indoor','underwater'}:
        return prompt, 'surround'
    kind = street_scene_kind(description.partition(SUPPLEMENTARY_DETAIL_PREFIX)[0])
    if layout != 'surround' and kind in {'canal', 'bridge'}:
        return prompt, 'street'
    street = layout == 'street' or layout == 'auto' and kind is not None
    if street and 'Street geometry:' not in prompt:
        # Older generic wording encouraged an enclosing courtyard.
        prompt = re.sub(r'Continuous buildings surround the viewer,?\s*', '', prompt, flags=re.I)
        prompt = prompt.rstrip() + '\n\n' + STREET_LAYOUT
    return prompt, 'street' if street else 'surround'


def image_sources(paths):
    from PIL import Image
    if not 1 <= len(paths) <= 8:
        raise failure('images', '同じ場所の画像を1〜8枚指定してください。')
    sources = []
    for path in paths:
        path = Path(path).resolve()
        if not path.is_file() or not 0 < path.stat().st_size <= 20 * 1024 * 1024:
            raise failure('images', '入力画像は1枚20MB以下のPNGまたはJPEGにしてください。')
        try:
            with Image.open(path) as image:
                fmt = image.format
                image.verify()
        except (OSError, ValueError):
            raise failure('images', '入力画像を読み取れません。') from None
        if fmt not in {'PNG', 'JPEG'}:
            raise failure('images', '入力画像はPNGまたはJPEGにしてください。')
        sources.append({'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                        'mime_type': 'image/png' if fmt == 'PNG' else 'image/jpeg'})
    if len({s['sha256'] for s in sources}) != len(sources):
        raise failure('images', '同じ画像が重複しています。異なる位置から撮った画像を指定してください。')
    return sources


def upload_images(directory, sources, client):
    """Snapshot once; later stages and resumes reuse the same uploaded references."""
    refs = []
    for i, source in enumerate(sources):
        folder = directory / 'source_images'
        folder.mkdir(exist_ok=True)
        cached = folder / f'{i:02d}_asset.json'
        if cached.exists():
            entry = read(cached)
            if entry['sha256'] != source['sha256']:
                raise failure('request_changed', '再開時に入力画像が変わっています。')
            refs.append({'imageAsset': entry['asset']})
            continue
        snapshot = folder / (f'{i:02d}.png' if source['mime_type'] == 'image/png' else f'{i:02d}.jpg')
        data = snapshot.read_bytes() if snapshot.exists() else Path(source['path']).read_bytes()
        if hashlib.sha256(data).hexdigest() != source['sha256']:
            raise failure('request_changed', '指定後に入力画像が変更されました。新しい生成として開始してください。')
        if not snapshot.exists():
            snapshot.write_bytes(data)
        encoded = 'data:' + source['mime_type'] + ';base64,' + base64.b64encode(data).decode('ascii')
        result = client.api('assets', {'asset': {'displayName': snapshot.name, 'base64': encoded}})
        if not result.get('id') or result.get('state') != 'READY':
            raise failure('image_upload', 'Atlasへの画像保存が完了しませんでした。assets.create 権限を確認してください。')
        asset = {'assetId': result['id']}
        save(cached, {'sha256': source['sha256'], 'asset': asset})
        refs.append({'imageAsset': asset})
    return refs
