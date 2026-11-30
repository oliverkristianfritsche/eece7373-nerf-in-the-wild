"""PSNR and SSIM of the lego test renders that eval.py already saved (no new rendering).

The NeRF-W paper reports PSNR, MS-SSIM and LPIPS; the repository's eval.py prints PSNR only.
This adds SSIM (standard single-scale SSIM, scikit-image defaults: 7x7 uniform window, on RGB)
from the saved 8-bit renders runs/results/blender/<run>/NNN.png against the ground-truth test
images, resized to the render size with the same Lanczos filter the repository uses.

The PSNR printed here is computed from the 8-bit PNGs, so it can differ from eval.py's (which
uses the unquantised prediction) in the second decimal; it is a consistency check.

Usage: python image_metrics.py --root . --runs nerf_orig nerf_all nerfw_all --out results_cd/lego_image_metrics.txt
"""
import argparse
import os

import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', default='.')
    p.add_argument('--runs', nargs='+', required=True)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    lego = os.path.join(a.root, 'data/nerf_synthetic/lego/test')
    lines = ['run images psnr_from_png ssim']
    for run in a.runs:
        d = os.path.join(a.root, 'runs/results/blender', run)
        if not os.path.isdir(d):
            print('skip', run)
            continue
        ps, ss = [], []
        for k in range(200):
            f = os.path.join(d, f'{k:03d}.png')
            if not os.path.exists(f):
                break
            pred = np.asarray(Image.open(f).convert('RGB'), dtype=np.float64)
            gt = Image.open(os.path.join(lego, f'r_{k}.png'))                    # RGBA, 800x800
            gt = np.asarray(gt.resize(pred.shape[1::-1], Image.LANCZOS), dtype=np.float64) / 255
            gt = (gt[..., :3] * gt[..., 3:] + (1 - gt[..., 3:])) * 255           # blend onto white
            ps.append(-10 * np.log10(np.mean((pred / 255 - gt / 255) ** 2)))
            ss.append(structural_similarity(pred, gt, channel_axis=2, data_range=255))
        lines.append(f'{run} {len(ps)} {np.mean(ps):.2f} {np.mean(ss):.4f}')
        print(lines[-1], flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    open(a.out, 'w').write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
