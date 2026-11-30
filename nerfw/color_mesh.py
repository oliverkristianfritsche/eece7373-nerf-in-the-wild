"""Colour an extracted mesh with the radiance field it came from.

Each vertex is given the STATIC colour the fine model predicts at that point, viewed along the
surface normal (averaged over both normal directions, since marching cubes does not guarantee an
orientation). The geometry is not changed, so a coloured mesh is the mesh that was evaluated.

For NeRF-A / NeRF-W models the colour also depends on an appearance embedding:
  --appearance_id N            one appearance; writes a coloured .ply to --out
  --sweep_ids A B C --steps K  interpolate between several appearances; writes the per-vertex
                               colours of every step to --npy_dir (colors_000.npy, ...), for
                               mesh_eval/render_mesh.py --vertex_colors. One mesh, many appearances.

Usage:
  python color_mesh.py --repo external/nerf_pl --ckpt runs/ckpts/nerfw_all/epoch=19.ckpt \
      --mesh meshes/trained_nerfw_all_N512_s20_largest.ply --appearance_id 0 \
      --out meshes/colored/trained_nerfw_all.ply
"""
import argparse
import os
import sys

import numpy as np
import torch


@torch.no_grad()
def vertex_colors(model, emb_xyz, emb_dir, verts, normals, a_vec, chunk=512 * 1024):
    """(V, 3) uint8. a_vec: (1, n_a) appearance vector or None."""
    out = np.zeros((len(verts), 3), dtype=np.float32)
    for k in range(0, len(verts), chunk):
        x = torch.from_numpy(verts[k:k + chunk]).float()
        n = torch.from_numpy(normals[k:k + chunk]).float()
        acc = 0
        for d in (-n, n):
            inp = [emb_xyz(x), emb_dir(d)]
            if a_vec is not None:
                inp.append(a_vec.expand(len(x), -1))
            acc = acc + model(torch.cat(inp, 1), output_transient=False)[:, :3]
        out[k:k + chunk] = (acc / 2).numpy()
    return (np.clip(out, 0, 1) * 255).astype(np.uint8)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--repo', required=True)
    p.add_argument('--ckpt', required=True)
    p.add_argument('--mesh', required=True)
    p.add_argument('--out', default=None)
    p.add_argument('--appearance_id', type=int, default=0,
                   help='lego: 0 is the one training image left unperturbed')
    p.add_argument('--sweep_ids', nargs='+', type=int, default=None)
    p.add_argument('--steps', type=int, default=8)
    p.add_argument('--npy_dir', default=None)
    a = p.parse_args()

    sys.path.insert(0, os.path.abspath(a.repo))
    from models.nerf import NeRF, PosEmbedding
    from utils import load_ckpt
    import trimesh

    sd = torch.load(a.ckpt, map_location='cpu')['state_dict']
    n_xyz = (sd['nerf_fine.xyz_encoding_1.0.weight'].shape[1] - 3) // 6
    n_dir = 4
    has_a = 'embedding_a.weight' in sd
    has_t = 'embedding_t.weight' in sd
    n_a = sd['embedding_a.weight'].shape[1] if has_a else 48
    n_tau = sd['embedding_t.weight'].shape[1] if has_t else 16
    model = NeRF('fine', in_channels_xyz=6 * n_xyz + 3, in_channels_dir=6 * n_dir + 3,
                 encode_appearance=has_a, in_channels_a=n_a,
                 encode_transient=has_t, in_channels_t=n_tau)
    load_ckpt(model, a.ckpt, model_name='nerf_fine')
    model.eval()
    emb_xyz, emb_dir = PosEmbedding(n_xyz - 1, n_xyz), PosEmbedding(n_dir - 1, n_dir)
    A = sd['embedding_a.weight'] if has_a else None
    print(f'{a.ckpt}: appearance embedding {"yes" if has_a else "no"}, transient head {"yes" if has_t else "no"}')

    mesh = trimesh.load(a.mesh, force='mesh', process=False)
    verts = np.asarray(mesh.vertices, dtype=np.float32)
    normals = np.asarray(mesh.vertex_normals, dtype=np.float32)
    print(f'{a.mesh}: {len(verts)} vertices')

    if a.sweep_ids:
        os.makedirs(a.npy_dir, exist_ok=True)
        k = 0
        for s in range(len(a.sweep_ids) - 1):
            for i in range(a.steps):
                t = i / a.steps
                vec = ((1 - t) * A[a.sweep_ids[s]] + t * A[a.sweep_ids[s + 1]]).unsqueeze(0)
                np.save(os.path.join(a.npy_dir, f'colors_{k:03d}.npy'),
                        vertex_colors(model, emb_xyz, emb_dir, verts, normals, vec))
                k += 1
                print(f'appearance step {k}', flush=True)
        print(f'wrote {k} colour sets to {a.npy_dir}')
        return

    vec = A[a.appearance_id].unsqueeze(0) if has_a else None
    colors = vertex_colors(model, emb_xyz, emb_dir, verts, normals, vec)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    trimesh.Trimesh(mesh.vertices, mesh.faces, vertex_colors=colors, process=False).export(a.out)
    print(f'wrote {a.out}; mean colour {colors.mean(0).round(1).tolist()}')


if __name__ == '__main__':
    main()
