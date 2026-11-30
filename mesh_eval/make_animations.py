"""Animated figures for the slides (GIFs) and the loss equation as an image.

  path      write the camera path for the Brandenburg fly-in (brandenburg_out/cameras.json ->
            anim_tmp/brandenburg_path.json), the same forward move the nerf_pl demo uses
  compose   tile already rendered frames into GIFs under figures/:
              lego_renders.gif   test-view images: ground truth and the three trained models
              lego_meshes.gif    the meshes along the same test-camera path
              brandenburg_mesh.gif  the NeRF-W mesh of the gate, camera moving in
              nerfw_loss.png     the NeRF-W loss (equation 13 of the paper)

The frames come from eval.py (runs/results/blender/<run>/NNN.png) and from
mesh_eval/render_mesh.py; see mesh_eval/make_animations.sbatch.
"""
import argparse
import json
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def font(size):
    try:
        return ImageFont.truetype('DejaVuSans.ttf', size)
    except OSError:
        return ImageFont.load_default()


def on_white(path, size):
    im = Image.open(path)
    if im.mode == 'RGBA':
        bg = Image.new('RGB', im.size, 'white')
        bg.paste(im, mask=im.split()[3])
        im = bg
    im = im.convert('RGB')
    if im.size != size:
        im = im.resize(size, Image.LANCZOS)
    return im


def tile_gif(out, columns, n_frames, frame_path, cell, duration=90, label_h=34):
    """columns: list of (key, label); frame_path(key, k) -> file of frame k."""
    w, h = cell
    frames = []
    for k in range(n_frames):
        canvas = Image.new('RGB', (w * len(columns), h + label_h), 'white')
        draw = ImageDraw.Draw(canvas)
        for c, (key, label) in enumerate(columns):
            draw.text((c * w + 8, 7), label, fill=(60, 60, 60), font=font(18))
            canvas.paste(on_white(frame_path(key, k), cell), (c * w, label_h))
        frames.append(canvas.quantize(colors=128,
                                      method=getattr(Image, 'Quantize', Image).MEDIANCUT,
                                      dither=getattr(Image, 'Dither', Image).NONE))
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=duration, loop=0,
                   optimize=False)
    print(f'wrote {out}: {len(frames)} frames, {canvas.size}, {os.path.getsize(out) / 1e6:.1f} MB')


def write_path(a):
    cams = json.load(open(os.path.join(a.root, 'brandenburg_out/cameras.json')))
    base = next(c for c in cams if c.get('image_id') == 1123)   # the nerf_pl demo's start view
    n, w, h = 60, 480, 320
    focal = w / 2 / np.tan(np.pi / 6)                             # 60 degree field of view
    path = []
    for k in range(n):
        t = k / (n - 1)
        c2w = np.array(base['c2w'], dtype=float)
        c2w[:, 3] += np.array([0.03, -0.1, 0.5]) * t              # same move as nerf_pl eval.py
        path.append({'name': 'frame%03d' % k, 'c2w': c2w.tolist(), 'fx': focal, 'fy': focal,
                     'cx': w / 2, 'cy': h / 2, 'w': w, 'h': h})
    out = os.path.join(a.root, 'anim_tmp/brandenburg_path.json')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(path, open(out, 'w'))
    print('wrote', out, len(path), 'cameras')


def compose(a):
    R, out = a.root, os.path.join(a.root, 'figures')
    os.makedirs(out, exist_ok=True)
    ks = list(range(0, 200, a.step))

    lego = os.path.join(R, 'data/nerf_synthetic/lego/test')
    runs = os.path.join(R, 'runs/results/blender')
    tile_gif(os.path.join(out, 'lego_renders.gif'),
             [('gt', 'Test image'), ('nerf_orig', 'NeRF, clean'),
              ('nerf_all', 'NeRF, corrupted'), ('nerfw_all', 'NeRF-W, corrupted')],
             len(ks),
             lambda key, i: os.path.join(lego, f'r_{ks[i]}.png') if key == 'gt'
             else os.path.join(runs, key, f'{ks[i]:03d}.png'),
             cell=(220, 220))

    tmp = os.path.join(R, 'anim_tmp/lego')
    tile_gif(os.path.join(out, 'lego_meshes.gif'),
             [('gt', 'Ground truth'), ('nerf_orig', 'NeRF, clean'),
              ('nerf_all', 'NeRF, corrupted'), ('nerfw_all', 'NeRF-W, corrupted')],
             len(ks), lambda key, i: os.path.join(tmp, f'{key}_frame{ks[i]:03d}.png'),
             cell=(260, 260))

    bg = os.path.join(R, 'anim_tmp/brandenburg')
    n = len([f for f in os.listdir(bg) if f.startswith('nerfw_frame')])
    order = list(range(n)) + list(range(n - 2, 0, -1))            # forward, then back: a clean loop
    tile_gif(os.path.join(out, 'brandenburg_mesh.gif'), [('nerfw', 'NeRF-W mesh of the gate')],
             len(order), lambda key, i: os.path.join(bg, f'nerfw_frame{order[i]:03d}.png'),
             cell=(480, 320), duration=70)

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['mathtext.fontset'] = 'cm'
    eq = (r'$L_i(\mathbf{r}) \;=\; \frac{\Vert\, \mathbf{C}_i(\mathbf{r}) - \hat{\mathbf{C}}_i(\mathbf{r}) '
          r'\,\Vert_2^2}{2\,\beta_i(\mathbf{r})^2} \;+\; \frac{\log \beta_i(\mathbf{r})^2}{2} \;+\; '
          r'\frac{\lambda_u}{K} \sum_{k=1}^{K} \sigma_i^{(\tau)}(t_k)$')
    fig = plt.figure(figsize=(8, 1.2))
    fig.text(0.5, 0.5, eq, ha='center', va='center', fontsize=26)
    p = os.path.join(out, 'nerfw_loss.png')
    fig.savefig(p, dpi=300, transparent=True, bbox_inches='tight', pad_inches=0.08)
    print('wrote', p, Image.open(p).size)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=['path', 'compose'])
    p.add_argument('--root', default='.')
    p.add_argument('--step', type=int, default=3, help='use every N-th of the 200 lego test views')
    a = p.parse_args()
    (write_path if a.stage == 'path' else compose)(a)
