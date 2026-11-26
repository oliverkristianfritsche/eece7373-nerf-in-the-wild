"""Extract a geometry-only mesh from a kwea123/nerf_pl (nerfw branch) checkpoint.

The nerfw branch ships no mesh script, so this follows the recipe of the master branch's
extract_color_mesh.py (dense grid -> density threshold -> marching cubes -> keep the largest
connected component) but queries only the STATIC density of the fine model. The transient
head and the appearance embedding do not affect static density, so they are ignored.

Vertices are written in the dataset's world coordinates (same frame as transforms_*.json).

Example:
  python code/nerfw/extract_mesh.py --repo nerf_pl --ckpt_path pretrained/nerfw_all/epoch.19.ckpt \
      --encode_a --encode_t --N_grid 256 --sigma_threshold 10 20 50 --out_prefix meshes/nerfw_all
"""
import argparse
import os
import sys
import time

import numpy as np
import torch


def get_opts():
    p = argparse.ArgumentParser()
    p.add_argument('--repo', required=True, help='path to the cloned nerf_pl repo (nerfw branch)')
    p.add_argument('--ckpt_path', required=True)
    p.add_argument('--out_prefix', required=True, help='output path prefix (no extension)')
    p.add_argument('--N_grid', type=int, default=256)
    p.add_argument('--x_range', nargs=2, type=float, default=[-1.2, 1.2])
    p.add_argument('--y_range', nargs=2, type=float, default=[-1.2, 1.2])
    p.add_argument('--z_range', nargs=2, type=float, default=[-1.2, 1.2])
    p.add_argument('--sigma_threshold', nargs='+', type=float, default=[20.0])
    p.add_argument('--chunk', type=int, default=1024 * 1024)
    # must match how the checkpoint was trained, so the state dict shapes line up
    p.add_argument('--N_emb_xyz', type=int, default=10)
    p.add_argument('--N_emb_dir', type=int, default=4)
    p.add_argument('--encode_a', action='store_true')
    p.add_argument('--N_a', type=int, default=48)
    p.add_argument('--encode_t', action='store_true')
    p.add_argument('--N_tau', type=int, default=16)
    return p.parse_args()


@torch.no_grad()
def query_sigma(model, embedding_xyz, args, device):
    N = args.N_grid
    xs = torch.linspace(args.x_range[0], args.x_range[1], N)
    ys = torch.linspace(args.y_range[0], args.y_range[1], N)
    zs = torch.linspace(args.z_range[0], args.z_range[1], N)
    sigma = np.empty((N, N, N), dtype=np.float32)
    # one x-slab at a time keeps memory flat for large grids
    yy, zz = torch.meshgrid(ys, zs)  # (N, N), 'ij' ordering in torch 1.7
    yz = torch.stack([yy.reshape(-1), zz.reshape(-1)], 1)  # (N*N, 2)
    for i in range(N):
        pts = torch.cat([xs[i].expand(len(yz), 1), yz], 1).to(device)  # (N*N, 3)
        out = []
        for j in range(0, len(pts), args.chunk):
            emb = embedding_xyz(pts[j:j + args.chunk])
            out.append(model(emb, sigma_only=True).squeeze(-1).cpu())
        sigma[i] = torch.cat(out).view(N, N).numpy()
        if i % max(1, N // 8) == 0:
            print(f'  slab {i}/{N}', flush=True)
    return sigma


def main():
    args = get_opts()
    sys.path.insert(0, os.path.abspath(args.repo))
    from models.nerf import NeRF, PosEmbedding
    from utils import load_ckpt
    import mcubes
    import trimesh

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('device', device, 'threads', torch.get_num_threads())

    embedding_xyz = PosEmbedding(args.N_emb_xyz - 1, args.N_emb_xyz)
    nerf_fine = NeRF('fine',
                     in_channels_xyz=6 * args.N_emb_xyz + 3,
                     in_channels_dir=6 * args.N_emb_dir + 3,
                     encode_appearance=args.encode_a, in_channels_a=args.N_a,
                     encode_transient=args.encode_t, in_channels_t=args.N_tau)
    load_ckpt(nerf_fine, args.ckpt_path, model_name='nerf_fine')
    nerf_fine.to(device).eval()

    t0 = time.time()
    sigma = query_sigma(nerf_fine, embedding_xyz, args, device)
    print(f'sigma grid {sigma.shape} in {time.time() - t0:.0f}s; '
          f'min {sigma.min():.3f} max {sigma.max():.3f} mean {sigma.mean():.3f}')
    for thr in args.sigma_threshold:
        print(f'  occupied fraction at sigma>{thr:g}: {(sigma > thr).mean():.4f}')

    lo = np.array([args.x_range[0], args.y_range[0], args.z_range[0]], dtype=np.float64)
    hi = np.array([args.x_range[1], args.y_range[1], args.z_range[1]], dtype=np.float64)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_prefix)), exist_ok=True)

    for thr in args.sigma_threshold:
        verts, faces = mcubes.marching_cubes(sigma, thr)
        verts = verts / (args.N_grid - 1) * (hi - lo) + lo  # grid index -> world coords
        mesh = trimesh.Trimesh(verts, faces, process=False)
        tag = f'{args.out_prefix}_N{args.N_grid}_s{thr:g}'
        mesh.export(tag + '_raw.ply')

        # keep only the largest connected component (drops floaters), as the repo does
        parts = mesh.split(only_watertight=False)
        largest = max(parts, key=lambda m: len(m.faces))
        largest.export(tag + '_largest.ply')
        print(f'thr {thr:g}: raw V={len(mesh.vertices)} F={len(mesh.faces)} '
              f'components={len(parts)} | largest V={len(largest.vertices)} F={len(largest.faces)} '
              f'bounds={np.round(largest.bounds, 3).tolist()} -> {tag}_largest.ply', flush=True)


if __name__ == '__main__':
    main()
