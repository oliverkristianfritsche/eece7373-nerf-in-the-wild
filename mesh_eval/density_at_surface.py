"""How dense is each model at the true surface?  (Explains the density-threshold sweep.)

Marching cubes at threshold T only produces a surface where the model's density reaches T. This
script samples points on the ground-truth lego surface, takes for each the largest static density
the model predicts in a small neighbourhood (the point and six neighbours 0.01 away), and reports

  * percentiles of that density over the surface, and
  * the fraction of the surface where it reaches each threshold ("coverage").

A model whose coverage falls off early cannot give a complete mesh at a high threshold.

Usage:
  python density_at_surface.py --repo external/nerf_pl --gt gt/lego_gt.ply \
      --models nerf_orig=runs/ckpts/nerf_orig/epoch=19.ckpt nerfw_all=runs/ckpts/nerfw_all/epoch=19.ckpt \
      --out results_cd/lego_density_at_surface.txt
"""
import argparse
import os
import sys

import numpy as np
import torch

THRESHOLDS = [5, 10, 15, 20, 30, 40, 60, 80, 120]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--repo', required=True)
    p.add_argument('--gt', required=True)
    p.add_argument('--models', nargs='+', required=True, help='name=checkpoint')
    p.add_argument('--out', required=True)
    p.add_argument('--n', type=int, default=200000)
    p.add_argument('--radius', type=float, default=0.01)
    p.add_argument('--points', default=None,
                   help='.npy of surface points to use instead of sampling the whole mesh, e.g. the '
                        'camera-visible points (the lego ground truth has faces inside the model)')
    a = p.parse_args()

    sys.path.insert(0, os.path.abspath(a.repo))
    from models.nerf import NeRF, PosEmbedding
    from utils import load_ckpt
    import trimesh

    np.random.seed(0)
    if a.points:
        pts = np.load(a.points).astype(np.float32)
        a.n = len(pts)
    else:
        gt = trimesh.load(a.gt, force='mesh', process=False)
        pts, _ = trimesh.sample.sample_surface(gt, a.n)
        pts = np.asarray(pts, dtype=np.float32)
    offs = np.concatenate([np.zeros((1, 3)), np.eye(3), -np.eye(3)]).astype(np.float32) * a.radius

    lines = ['# largest static density within %g of points sampled on the ground-truth surface (%d points)'
             % (a.radius, a.n),
             'model p10 p25 p50 p75 p90 | fraction of surface reaching threshold ' + ' '.join(map(str, THRESHOLDS))]
    for spec in a.models:
        name, ckpt = spec.split('=', 1)
        if not os.path.exists(ckpt):
            print('skip', name)
            continue
        sd = torch.load(ckpt, map_location='cpu')['state_dict']
        n_xyz = (sd['nerf_fine.xyz_encoding_1.0.weight'].shape[1] - 3) // 6
        has_a, has_t = 'embedding_a.weight' in sd, 'embedding_t.weight' in sd
        model = NeRF('fine', in_channels_xyz=6 * n_xyz + 3, in_channels_dir=27,
                     encode_appearance=has_a, in_channels_a=sd['embedding_a.weight'].shape[1] if has_a else 48,
                     encode_transient=has_t, in_channels_t=sd['embedding_t.weight'].shape[1] if has_t else 16)
        load_ckpt(model, ckpt, model_name='nerf_fine')
        model.eval()
        emb = PosEmbedding(n_xyz - 1, n_xyz)
        best = np.zeros(len(pts), dtype=np.float32)
        with torch.no_grad():
            for o in offs:
                for k in range(0, len(pts), 262144):
                    x = torch.from_numpy(pts[k:k + 262144] + o)
                    s = model(emb(x), sigma_only=True).squeeze(-1).numpy()
                    best[k:k + 262144] = np.maximum(best[k:k + 262144], s)
        pct = np.percentile(best, [10, 25, 50, 75, 90])
        cov = [(best >= t).mean() for t in THRESHOLDS]
        lines.append(f'{name} ' + ' '.join(f'{v:.1f}' for v in pct) + ' | ' + ' '.join(f'{c:.3f}' for c in cov))
        print(lines[-1], flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    open(a.out, 'w').write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
