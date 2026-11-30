"""Figure: what the perturbed lego training images look like.

Applies the repository's own perturbation code (external/nerf_pl/datasets/blender.py,
add_perturbation) to a few training images, exactly as the dataset does when training with
--data_perturb: the seed is the image's index in transforms_train.json, and image 0 is left
untouched. Rows are training images, columns are: original, color, occluders, both.

Usage: python show_perturbations.py --repo external/nerf_pl --root_dir data/nerf_synthetic/lego \
           --out perturbation_examples.png [--frames 1 2 3]
"""
import argparse
import json
import os
import sys

from PIL import Image, ImageDraw, ImageFont


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--repo', required=True)
    p.add_argument('--root_dir', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--frames', nargs='+', type=int, default=[1, 2, 3])
    p.add_argument('--cell', type=int, default=400)
    a = p.parse_args()

    sys.path.insert(0, os.path.abspath(a.repo))
    from datasets.blender import add_perturbation

    meta = json.load(open(os.path.join(a.root_dir, 'transforms_train.json')))
    cols = [('Original', []), ('Color shift', ['color']), ('Occluders', ['occ']),
            ('Both (NeRF-W training set)', ['color', 'occ'])]
    c, head = a.cell, 44
    try:
        font = ImageFont.truetype('DejaVuSans.ttf', 22)
    except OSError:
        font = ImageFont.load_default()
    fig = Image.new('RGB', (c * len(cols), head + c * len(a.frames)), 'white')
    draw = ImageDraw.Draw(fig)
    for j, (label, _) in enumerate(cols):
        draw.text((j * c + 10, 10), label, fill='black', font=font)
    for i, t in enumerate(a.frames):
        path = os.path.join(a.root_dir, meta['frames'][t]['file_path'] + '.png')
        for j, (_, perturb) in enumerate(cols):
            img = Image.open(path)                       # RGBA, 800x800
            if perturb:
                img = add_perturbation(img, perturb, t)  # same call and seed as the dataset
            img = img.convert('RGBA')
            flat = Image.new('RGB', img.size, 'white')   # the dataset blends onto white too
            flat.paste(img, mask=img.split()[3])
            fig.paste(flat.resize((c, c), Image.LANCZOS), (j * c, head + i * c))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    fig.save(a.out)
    print('wrote', a.out, fig.size)


if __name__ == '__main__':
    main()
