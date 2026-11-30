"""Appearance sweep: one fixed camera, the NeRF-W appearance embedding interpolated between the
embeddings of a few training photographs (the paper's signature demonstration), with the mesh of
the static geometry beside it, which does not change.

The photographs are picked automatically by brightness (a dark one, a median one, a bright one),
starting and ending at the repository demo's image. Output: figures/brandenburg_appearance.gif.

Usage:
  python nerfw_appearance_sweep.py --repo external/nerf_pl --root_dir data/phototourism/brandenburg_gate \
      --ckpt pretrained/nerfw_branden/scale2_epoch.29.ckpt --cameras brandenburg_out/cameras.json \
      --camera 84113133_8624314215 --photos nerf2mesh_runs/brandenburg_data/images \
      --mesh_render anim_tmp/bg_views/mesh_84113133_8624314215.png --out figures/brandenburg_appearance.gif
"""
import argparse
import json
import os

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from nerfw_render_clean import load_models, pixel_rays, render_static


def font(size):
    try:
        return ImageFont.truetype('DejaVuSans.ttf', size)
    except OSError:
        return ImageFont.load_default()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--repo', required=True)
    p.add_argument('--root_dir', required=True)
    p.add_argument('--ckpt', required=True)
    p.add_argument('--cameras', required=True)
    p.add_argument('--camera', required=True, help='name of the camera in cameras.json')
    p.add_argument('--photos', required=True, help='folder of small training images, to rank by brightness')
    p.add_argument('--mesh_render', default=None)
    p.add_argument('--out', required=True)
    p.add_argument('--width', type=int, default=480)
    p.add_argument('--steps', type=int, default=10, help='frames between two appearances')
    p.add_argument('--start_id', type=int, default=1123)
    a = p.parse_args()

    models, emb = load_models(a.repo, a.ckpt)
    from datasets.phototourism import PhototourismDataset
    ds = PhototourismDataset(a.root_dir, split='val', img_downscale=8, use_cache=False)
    id_of = {os.path.splitext(name)[0]: id_ for id_, name in ds.image_paths.items()}

    # appearances: rank the training photographs by mean brightness
    names = sorted(f for f in os.listdir(a.photos) if os.path.splitext(f)[0] in id_of)
    lum = np.array([np.asarray(Image.open(os.path.join(a.photos, f)).convert('L').resize((48, 32))).mean()
                    for f in names])
    rank = np.argsort(lum)
    picks = [names[rank[int(q * (len(names) - 1))]] for q in (0.02, 0.5, 0.97)]
    ids = [a.start_id] + [id_of[os.path.splitext(f)[0]] for f in picks] + [a.start_id]
    print('appearance sequence (image ids):', ids, '| picked photos:', picks,
          '| brightness:', [round(float(lum[names.index(f)]), 1) for f in picks])

    cam = next(c for c in json.load(open(a.cameras)) if c['name'] == a.camera)
    s = a.width / cam['w']
    W, H = a.width, int(round(cam['h'] * s))
    id_ = cam['image_id']
    rays = pixel_rays(cam['c2w'], cam['fx'] * s, cam['fy'] * s, cam['cx'] * s, cam['cy'] * s, W, H,
                      ds.nears[id_], ds.fars[id_])

    vecs = emb['a'].weight.detach()[torch.tensor(ids)]            # (len(ids), n_a)
    mesh = None
    if a.mesh_render and os.path.exists(a.mesh_render):
        mesh = Image.open(a.mesh_render).convert('RGB').resize((W, H), Image.LANCZOS)

    label_h, frames = 34, []
    for seg in range(len(ids) - 1):
        for k in range(a.steps):
            t = k / a.steps
            v = ((1 - t) * vecs[seg] + t * vecs[seg + 1]).unsqueeze(0)
            img = Image.fromarray(render_static(models, emb, rays, H, W, a_vector=v))
            canvas = Image.new('RGB', (W * (2 if mesh else 1), H + label_h), 'white')
            d = ImageDraw.Draw(canvas)
            d.text((8, 7), 'NeRF-W rendering, appearance changing', fill=(60, 60, 60), font=font(18))
            canvas.paste(img, (0, label_h))
            if mesh:
                d.text((W + 8, 7), 'Mesh of the same model, unchanged', fill=(60, 60, 60), font=font(18))
                canvas.paste(mesh, (W, label_h))
            frames.append(canvas.quantize(colors=160))
            print(f'frame {len(frames)}', flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    frames[0].save(a.out, save_all=True, append_images=frames[1:], duration=140, loop=0)
    print(f'wrote {a.out}: {len(frames)} frames, {frames[0].size}, {os.path.getsize(a.out) / 1e6:.1f} MB')


if __name__ == '__main__':
    main()
