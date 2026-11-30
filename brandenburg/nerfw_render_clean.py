"""Re-render the training views of a Phototourism scene from a NeRF-W checkpoint, "cleaned":
one fixed appearance for every view and the transient head switched off.

Purpose: a dataset on which a method without appearance or transient modelling (nerf2mesh) can
be trained. NeRF-W does the cleaning; the other method does the meshing.

The cameras are those of a dataset already prepared for nerf2mesh (brandenburg/n2m_prepare_data.py:
COLMAP model in <data>/sparse/0, one PINHOLE camera per image, all images one size), so the
renders drop in as replacement images. Written to <out>/images under the same file names;
<out>/sparse and <out>/n2m_frame.json are copied from <data>.

Conventions:
  * NeRF-W (nerf_pl) frame: x = x_colmap / scale_factor, camera axes "right, up, back".
    Poses, near and far planes are taken from nerf_pl's own dataset class, per file name.
  * Ray through pixel (i, j) uses the pixel centre (i + 0.5, j + 0.5), as nerf2mesh does.
  * The appearance embedding index is the COLMAP image id (as in nerf_pl); the default 1123 is
    the image the repository's own demo uses.

Usage:
  python nerfw_render_clean.py --repo external/nerf_pl --root_dir data/phototourism/brandenburg_gate \
      --data nerf2mesh_runs/brandenburg_data --out nerf2mesh_runs/brandenburg_data_nerfw \
      --ckpt pretrained/nerfw_branden/scale2_epoch.29.ckpt [--shard 0 --n_shards 2]

The functions load_models, pixel_rays and render_static are also used by
nerfw_appearance_sweep.py.
"""
import argparse
import os
import shutil
import sys
import time

import numpy as np
import torch


def load_models(repo, ckpt, n_vocab=1500, device='cuda'):
    """NeRF-W coarse and fine models and embeddings, with sizes read from the checkpoint."""
    sys.path.insert(0, os.path.abspath(repo))
    from models.nerf import NeRF, PosEmbedding
    from utils import load_ckpt

    sd = torch.load(ckpt, map_location='cpu')['state_dict']
    n_xyz = (sd['nerf_fine.xyz_encoding_1.0.weight'].shape[1] - 3) // 6
    n_dir = 4
    n_a = sd['embedding_a.weight'].shape[1]
    n_tau = sd['embedding_t.weight'].shape[1]
    emb = {'xyz': PosEmbedding(n_xyz - 1, n_xyz), 'dir': PosEmbedding(n_dir - 1, n_dir)}
    emb['a'] = torch.nn.Embedding(n_vocab, n_a).to(device)
    emb['t'] = torch.nn.Embedding(n_vocab, n_tau).to(device)
    load_ckpt(emb['a'], ckpt, model_name='embedding_a')
    load_ckpt(emb['t'], ckpt, model_name='embedding_t')
    coarse = NeRF('coarse', in_channels_xyz=6 * n_xyz + 3, in_channels_dir=6 * n_dir + 3).to(device)
    fine = NeRF('fine', in_channels_xyz=6 * n_xyz + 3, in_channels_dir=6 * n_dir + 3,
                encode_appearance=True, in_channels_a=n_a,
                encode_transient=True, in_channels_t=n_tau).to(device)
    load_ckpt(coarse, ckpt, model_name='nerf_coarse')
    load_ckpt(fine, ckpt, model_name='nerf_fine')
    print(f'checkpoint {ckpt}: xyz freqs {n_xyz}, appearance dim {n_a}, transient dim {n_tau}')
    return {'coarse': coarse.eval(), 'fine': fine.eval()}, emb


def pixel_rays(c2w, fx, fy, cx, cy, W, H, near, far):
    """(H*W, 8) rays [origin, direction, near, far] through the pixel centres."""
    c2w = torch.as_tensor(np.asarray(c2w), dtype=torch.float32)
    j, i = torch.meshgrid(torch.arange(H, dtype=torch.float32) + 0.5,
                          torch.arange(W, dtype=torch.float32) + 0.5)   # (H, W), 'ij'
    d = torch.stack([(i - cx) / fx, -(j - cy) / fy, -torch.ones_like(i)], -1)
    d = d @ c2w[:, :3].T
    d = (d / torch.norm(d, dim=-1, keepdim=True)).view(-1, 3)
    o = c2w[:, 3].expand_as(d)
    return torch.cat([o, d, near * torch.ones_like(o[:, :1]), far * torch.ones_like(o[:, :1])], 1)


@torch.no_grad()
def render_static(models, emb, rays, H, W, appearance_id=None, a_vector=None,
                  n_samples=64, n_importance=64, chunk=32 * 1024 * 4):
    """Static scene only (no transient head). Appearance: an embedding index, or a vector."""
    from models.rendering import render_rays
    device = next(models['fine'].parameters()).device
    rays = rays.to(device)
    ts = torch.full((len(rays),), appearance_id or 0, dtype=torch.long, device=device)
    rgb = []
    for k in range(0, len(rays), chunk):
        kwargs = {'output_transient': False}
        if a_vector is not None:
            kwargs['a_embedded'] = a_vector.to(device).expand(len(rays[k:k + chunk]), -1)
        res = render_rays(models, emb, rays[k:k + chunk], ts[k:k + chunk], n_samples, False, 0, 0,
                          n_importance, chunk, False, test_time=True, **kwargs)
        rgb.append(res['rgb_fine'].cpu())
    img = torch.cat(rgb).view(H, W, 3).clamp(0, 1).numpy()
    return (img * 255).astype(np.uint8)


def get_opts():
    p = argparse.ArgumentParser()
    p.add_argument('--repo', required=True, help='nerf_pl repository')
    p.add_argument('--root_dir', required=True, help='original Phototourism scene directory')
    p.add_argument('--data', required=True, help='dataset prepared for nerf2mesh (cameras to render)')
    p.add_argument('--out', required=True)
    p.add_argument('--ckpt', required=True)
    p.add_argument('--appearance_id', type=int, default=1123)
    p.add_argument('--N_samples', type=int, default=64)
    p.add_argument('--N_importance', type=int, default=64)
    p.add_argument('--N_vocab', type=int, default=1500)
    p.add_argument('--chunk', type=int, default=32 * 1024 * 4)
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--n_shards', type=int, default=1)
    p.add_argument('--limit', type=int, default=0, help='render only the first N views (for a test)')
    return p.parse_args()


def main():
    a = get_opts()
    models, emb = load_models(a.repo, a.ckpt, a.N_vocab)
    from datasets.colmap_utils import read_cameras_binary, read_images_binary
    from datasets.phototourism import PhototourismDataset
    from PIL import Image

    # ---- poses and depth ranges exactly as nerf_pl defines them -------------------------------
    ds = PhototourismDataset(a.root_dir, split='val', img_downscale=8, use_cache=False)
    id_of = {os.path.splitext(name)[0]: id_ for id_, name in ds.image_paths.items()}

    cams = read_cameras_binary(os.path.join(a.data, 'sparse/0/cameras.bin'))
    imgs = read_images_binary(os.path.join(a.data, 'sparse/0/images.bin'))
    views = sorted(imgs.values(), key=lambda im: im.name)

    # the prepared model must still be in the original COLMAP world frame: compare one pose
    im0 = views[0]
    R0, t0 = im0.qvec2rotmat(), im0.tvec.reshape(3, 1)
    c2w0 = np.linalg.inv(np.concatenate([np.concatenate([R0, t0], 1), [[0, 0, 0, 1]]], 0))[:3]
    c2w0[:, 1:3] *= -1
    ref = ds.poses_dict[id_of[os.path.splitext(im0.name)[0]]]
    scale_factor = float(np.linalg.norm(c2w0[:, 3]) / max(np.linalg.norm(ref[:, 3]), 1e-12))
    err_R = np.abs(c2w0[:, :3] - ref[:, :3]).max()
    err_t = np.abs(c2w0[:, 3] / scale_factor - ref[:, 3]).max()
    print(f'pose check on {im0.name}: rotation diff {err_R:.2e}, translation diff {err_t:.2e}, '
          f'scale_factor {scale_factor:.6f}')
    assert err_R < 1e-4 and err_t < 1e-4, 'prepared dataset is not in the original COLMAP frame'

    os.makedirs(os.path.join(a.out, 'images'), exist_ok=True)
    if not os.path.exists(os.path.join(a.out, 'sparse')):
        shutil.copytree(os.path.join(a.data, 'sparse'), os.path.join(a.out, 'sparse'))
    if not os.path.exists(os.path.join(a.out, 'n2m_frame.json')):
        shutil.copy(os.path.join(a.data, 'n2m_frame.json'), os.path.join(a.out, 'n2m_frame.json'))

    todo = views[a.shard::a.n_shards]
    if a.limit:
        todo = todo[:a.limit]
    print(f'{len(views)} views in the dataset, {len(todo)} in shard {a.shard}/{a.n_shards}', flush=True)

    t_start, done = time.time(), 0
    for im in todo:
        out_path = os.path.join(a.out, 'images', im.name)
        if os.path.exists(out_path):
            continue
        cam = cams[im.camera_id]
        assert cam.model == 'PINHOLE', cam.model
        fx, fy, cx, cy = cam.params
        W, H = cam.width, cam.height
        id_ = id_of[os.path.splitext(im.name)[0]]
        rays = pixel_rays(ds.poses_dict[id_], fx, fy, cx, cy, W, H, ds.nears[id_], ds.fars[id_])
        img = render_static(models, emb, rays, H, W, appearance_id=a.appearance_id,
                            n_samples=a.N_samples, n_importance=a.N_importance, chunk=a.chunk)
        Image.fromarray(img).save(out_path + '.tmp.png')
        os.replace(out_path + '.tmp.png', out_path)
        done += 1
        if done % 20 == 1:
            rate = (time.time() - t_start) / done
            print(f'{done}/{len(todo)} rendered, {rate:.1f} s per view, {im.name} ({W}x{H})', flush=True)
    print(f'DONE shard {a.shard}: {done} rendered in {(time.time() - t_start) / 60:.1f} min; '
          f'{len(os.listdir(os.path.join(a.out, "images")))} images in {a.out}/images')


if __name__ == '__main__':
    main()
