"""Keep printed label sizes consistent across the leaderboard panels."""
from pathlib import Path
import json
import re
import pymupdf as pdf

def leaderboard_tags():
    data = json.loads((Path(__file__).parents[1] / 'data/d1-imagenet.json').read_text())
    tags = {r['tag'] for r in data['rows'] if r['published_b'] is not None and r['published_xl'] is not None}
    assert len(tags) == 20
    return tags

def standardize(file):
    doc = pdf.open(file)
    page = doc[0]
    groups = {}
    for span in page.get_texttrace():
        groups.setdefault(span['seqno'], []).append(span)
    data = page.read_contents()
    matrices = list(re.finditer(rb'(?<![-0-9.])((?:-?[0-9.]+\s+){5}-?[0-9.]+)\s+cm\nBT\n', data))
    assert len(groups) == len(matrices)
    for m, rows in reversed(list(zip(matrices, groups.values()))):
        size = max(s['size'] for s in rows)
        target = min((7, 8, 9, 10), key=lambda t: abs(t-size)) if size >= 5.6 else 4.9
        if file.stem.startswith(('path_stretch', 'cfg2_range', 'noise_selection')) and size > 8.35:
            target = 9 if size >= 9.6 else 8
        if file.stem.startswith('noise_heuristics') and size >= 5.6:
            target = 8
        label = ''.join(chr(c[0]) for s in rows for c in s['chars'])
        box = pdf.Rect()
        for span in rows:
            box |= pdf.Rect(span['bbox'])
        cx, cy = box.x0 + box.width/2, page.rect.height - box.y0 - box.height/2
        a,b,c,d,x,y = map(float,m[1].split())
        k = target/size
        y = cy + k*(y-cy)
        if 'Bold' in rows[0]['font'] and (file.stem.startswith('d1_path_je') or re.fullmatch(r'(?:\([a-z]\) )?SiT-(?:B|XL)',label)):
            k = 8/size
        mat = [a*k,b*k,c*k,d*k,cx+k*(x-cx),y]
        data = data[:m.start(1)] + ' '.join(f'{v:.8f}' for v in mat).encode() + data[m.end(1):]
    doc.update_stream(page.get_contents()[0],data)
    result = doc.tobytes(deflate=True, no_new_id=True)
    doc.close()
    file.write_bytes(result)
