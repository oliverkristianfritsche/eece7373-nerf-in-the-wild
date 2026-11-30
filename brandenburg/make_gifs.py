"""Animated views of the Brandenburg Gate mesh extracted from NeRF-W (see make_gifs.sbatch).

  arc       write camera paths: a side-to-side arc in front of the gate (anim_tmp/bg_arc.json)
            and the single frontal camera used for the threshold sweep (anim_tmp/bg_front.json)
  compose   build the GIFs in figures/ from frames rendered by mesh_eval/render_mesh.py:
              brandenburg_wipe.gif        photograph <-> mesh from the same camera, with a moving edge
              brandenburg_arc.gif         camera swinging left and right in front of the gate
              brandenburg_viewpoints.gif  the mesh from one real camera after another, photo inset
              brandenburg_cameras.gif     top view: where the training photographs were taken
              brandenburg_thresholds.gif  the surface as the density threshold goes up and down

All coordinates are in the NeRF-W repository's frame (COLMAP / scale_factor; world y points down).
"""
import argparse
import io
import json
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

RED = (181, 18, 27)


def font(size):
    try:
        return ImageFont.truetype('DejaVuSans.ttf', size)
    except OSError:
        return ImageFont.load_default()


def fit(im, size, bg='white'):
    """Resize to fit inside size, centred on a canvas."""
    im = im.convert('RGB')
    s = min(size[0] / im.width, size[1] / im.height)
    im = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.LANCZOS)
    canvas = Image.new('RGB', size, bg)
    canvas.paste(im, ((size[0] - im.width) // 2, (size[1] - im.height) // 2))
    return canvas


def labelled(im, text, label_h=34):
    canvas = Image.new('RGB', (im.width, im.height + label_h), 'white')
    ImageDraw.Draw(canvas).text((8, 7), text, fill=(60, 60, 60), font=font(18))
    canvas.paste(im, (0, label_h))
    return canvas


def save_gif(path, frames, duration):
    q = [f.quantize(colors=128, method=getattr(Image, 'Quantize', Image).MEDIANCUT,
                    dither=getattr(Image, 'Dither', Image).NONE) for f in frames]
    q[0].save(path, save_all=True, append_images=q[1:], duration=duration, loop=0)
    print(f'wrote {path}: {len(q)} frames, {q[0].size}, {os.path.getsize(path) / 1e6:.1f} MB')


def look_at(pos, target, up):
    f = target - pos
    f /= np.linalg.norm(f)
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    return np.stack([r, u, -f, pos], 1)            # 3x4, axes "right, up, back"


def write_paths(a):
    import trimesh
    R = a.root
    cams = json.load(open(os.path.join(R, 'brandenburg_out/cameras.json')))
    base = next(c for c in cams if c['name'] == a.camera)
    centers = json.load(open(os.path.join(R, 'brandenburg_out/camera_centers.json')))
    up = np.array(centers['mean_up'], dtype=float)
    up /= np.linalg.norm(up)
    mesh = trimesh.load(os.path.join(R, a.mesh), force='mesh', process=False)
    center = mesh.bounds.mean(0)
    pos0 = np.array(base['c2w'], dtype=float)[:, 3]
    # step back a little from the base camera so the whole gate stays in view while swinging
    pos0 = center + (pos0 - center) * 1.25
    w, h = 480, 320
    focal = base['fx'] * w / base['w']
    path, n = [], 48
    for k in range(n):
        ang = np.deg2rad(a.arc_degrees) * np.sin(2 * np.pi * k / n)
        v = pos0 - center                       # rotate about the up axis through the gate centre
        v = (v * np.cos(ang) + np.cross(up, v) * np.sin(ang) + up * np.dot(up, v) * (1 - np.cos(ang)))
        c2w = look_at(center + v, center, up)
        path.append({'name': 'frame%03d' % k, 'c2w': c2w.tolist(), 'fx': focal, 'fy': focal,
                     'cx': w / 2, 'cy': h / 2, 'w': w, 'h': h})
    os.makedirs(os.path.join(R, 'anim_tmp'), exist_ok=True)
    json.dump(path, open(os.path.join(R, 'anim_tmp/bg_arc.json'), 'w'))
    json.dump([dict(base, name='front')], open(os.path.join(R, 'anim_tmp/bg_front.json'), 'w'))
    print(f'arc: {n} cameras, +-{a.arc_degrees} degrees about {center.round(3).tolist()}, up {up.round(3).tolist()}')


def compose(a):
    R, out = a.root, os.path.join(a.root, 'figures')
    os.makedirs(out, exist_ok=True)
    cams = json.load(open(os.path.join(R, 'brandenburg_out/cameras.json')))
    views, photos = os.path.join(R, 'anim_tmp/bg_views'), os.path.join(R, 'brandenburg_out/photos')
    cell = (480, 320)
    pairs = [(fit(Image.open(os.path.join(photos, c['file'])), cell),
              fit(Image.open(os.path.join(views, f"mesh_{c['name']}.png")), cell))
             for c in cams if os.path.exists(os.path.join(views, f"mesh_{c['name']}.png"))]

    # 1) wipe: photograph -> mesh -> photograph, for the first few cameras
    frames = []
    for photo, mesh in pairs[:5]:
        xs = list(np.linspace(0, cell[0], 11).astype(int))
        seq = xs + [cell[0]] * 5 + xs[::-1] + [0] * 3
        for x in seq:
            f = photo.copy()
            if x > 0:
                f.paste(mesh.crop((0, 0, x, cell[1])), (0, 0))
            if 0 < x < cell[0]:
                ImageDraw.Draw(f).line([(x, 0), (x, cell[1])], fill=RED, width=3)
            frames.append(labelled(f, 'Photograph and NeRF-W mesh, same camera'))
    save_gif(os.path.join(out, 'brandenburg_wipe.gif'), frames, 80)

    # 2) arc
    arc = os.path.join(R, 'anim_tmp/bg_arc')
    files = sorted(f for f in os.listdir(arc) if f.startswith('arc_frame'))
    save_gif(os.path.join(out, 'brandenburg_arc.gif'),
             [labelled(fit(Image.open(os.path.join(arc, f)), cell), 'NeRF-W mesh of the gate') for f in files], 70)

    # 3) real viewpoints, photograph inset
    frames = []
    for photo, mesh in pairs:
        f = mesh.copy()
        inset = photo.resize((168, 112), Image.LANCZOS)
        ImageDraw.Draw(f).rectangle([6, cell[1] - 122, 6 + 172, cell[1] - 6], fill='white', outline=RED, width=2)
        f.paste(inset, (8, cell[1] - 120))
        frames.append(labelled(f, 'NeRF-W mesh from the cameras of real photos'))
    save_gif(os.path.join(out, 'brandenburg_viewpoints.gif'), frames, 1100)

    # 4) where the photographs were taken (top view, y is vertical): depth z runs left to
    #    right so the plot fills a landscape frame; the cameras are on the left, the gate on the right
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import trimesh
    centers = json.load(open(os.path.join(R, 'brandenburg_out/camera_centers.json')))
    tr, te = np.array(centers['train']), np.array(centers['test'])
    v = np.asarray(trimesh.load(os.path.join(R, a.mesh), force='mesh', process=False).vertices)
    v = v[np.random.default_rng(0).choice(len(v), min(len(v), 40000), replace=False)]
    order = np.random.default_rng(0).permutation(len(tr))
    lo = np.minimum(tr.min(0), v.min(0)) - 0.05
    hi = np.maximum(tr.max(0), v.max(0)) + 0.05
    frames, steps = [], list(range(0, len(tr) + 1, 40)) + [len(tr)] * 8
    for n in steps:
        fig = plt.figure(figsize=(6, 4.4), dpi=80)
        ax = fig.add_axes([0.02, 0.02, 0.96, 0.86])
        ax.scatter(v[:, 2], v[:, 0], s=0.3, c='#8a8a8a', linewidths=0)
        sel = tr[order[:n]]
        ax.scatter(sel[:, 2], sel[:, 0], s=7, c='#b5121b', linewidths=0)
        if n == len(tr):
            ax.scatter(te[:, 2], te[:, 0], s=26, c='#1f4e9c', marker='^', linewidths=0)
        ax.set_xlim(lo[2], hi[2]); ax.set_ylim(lo[0], hi[0])
        ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
        fig.text(0.02, 0.93, f'Top view: gate (gray), {n} of {len(tr)} training cameras (red), held-out (blue)',
                 fontsize=10.5, color='#3c3c3c')
        buf = io.BytesIO(); fig.savefig(buf, format='png'); plt.close(fig)
        buf.seek(0); frames.append(Image.open(buf).convert('RGB'))
    save_gif(os.path.join(out, 'brandenburg_cameras.gif'), frames, 160)

    # 5) density threshold sweep
    thr_dir = os.path.join(R, 'anim_tmp/bg_thr')
    thr = sorted({float(f.split('_')[0][3:]) for f in os.listdir(thr_dir) if f.startswith('thr')})
    seq = thr + thr[-2:0:-1]
    frames = [labelled(fit(Image.open(os.path.join(thr_dir, f'thr{t:g}_front.png')), cell),
                       f'Density threshold {t:g}') for t in seq]
    save_gif(os.path.join(out, 'brandenburg_thresholds.gif'), frames, 550)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=['arc', 'compose'])
    p.add_argument('--root', default='.')
    p.add_argument('--mesh', default='brandenburg_out/nerfw_scale2_N512_s20_largest.ply')
    p.add_argument('--camera', default='84113133_8624314215', help='base camera for the arc')
    p.add_argument('--arc_degrees', type=float, default=28)
    a = p.parse_args()
    (write_paths if a.stage == 'arc' else compose)(a)
