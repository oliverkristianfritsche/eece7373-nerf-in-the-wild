"""PSNR of NeRF-W on the held-out photographs of a Phototourism scene, with the evaluation
protocol of the NeRF-W paper (Section 5, "Evaluation"), which the nerf_pl repository does not
implement:

  a test photograph has no appearance embedding, so one is optimised on the LEFT half of the
  image with the network frozen, and the error is measured on the RIGHT half.

The static scene only is rendered (no transient head), as at test time in the paper. For
reference the script also reports the right-half PSNR without any fitting, using the mean of
the training embeddings.

Rays use the repository's own ray code, so they match how the checkpoint was trained.

Usage:
  python nerfw_eval_test.py --repo external/nerf_pl --root_dir data/phototourism/brandenburg_gate \
      --ckpt pretrained/nerfw_branden/scale2_epoch.29.ckpt --img_downscale 2 --out brandenburg_out/test_eval
"""
import argparse
import os

import numpy as np
import torch
from PIL import Image

from nerfw_render_clean import load_models


POINT_CHUNK = 32 * 1024 * 4     # sample points per network call inside render_rays


def psnr(a, b):
    return float(-10 * torch.log10(torch.mean((a - b) ** 2)))


def render(models, emb, rays, a_vec, chunk, n_samples, n_importance):
    from models.rendering import render_rays
    out = []
    for k in range(0, len(rays), chunk):
        r = rays[k:k + chunk]
        res = render_rays(models, emb, r, torch.zeros(len(r), dtype=torch.long, device=r.device),
                          n_samples, False, 0, 0, n_importance, POINT_CHUNK, False, test_time=True,
                          output_transient=False, a_embedded=a_vec.expand(len(r), -1))
        out.append(res['rgb_fine'])
    return torch.cat(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--repo', required=True)
    p.add_argument('--root_dir', required=True)
    p.add_argument('--ckpt', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--img_downscale', type=int, default=2, help='as the checkpoint was trained')
    p.add_argument('--steps', type=int, default=300)
    p.add_argument('--batch', type=int, default=4096)
    p.add_argument('--lr', type=float, default=0.05)
    p.add_argument('--N_samples', type=int, default=64)
    p.add_argument('--N_importance', type=int, default=64)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--train_check', type=int, default=0,
                   help='also render N training photographs with their own learned appearance '
                        '(no fitting): shows what the model reaches on views it was trained on')
    a = p.parse_args()

    torch.manual_seed(a.seed)
    device = torch.device('cuda')
    models, emb = load_models(a.repo, a.ckpt)
    for m in list(models.values()) + [emb['a'], emb['t']]:
        for q in m.parameters():
            q.requires_grad_(False)
    from datasets.phototourism import PhototourismDataset
    from datasets.ray_utils import get_ray_directions, get_rays
    ds = PhototourismDataset(a.root_dir, split='val', img_downscale=a.img_downscale, use_cache=False)
    mean_a = emb['a'].weight[torch.tensor(ds.img_ids_train, device=device)].mean(0, keepdim=True)
    os.makedirs(a.out, exist_ok=True)

    def load_view(id_):
        name = ds.image_paths[id_]
        img = Image.open(os.path.join(a.root_dir, 'dense/images', name)).convert('RGB')
        W, H = img.size[0] // a.img_downscale, img.size[1] // a.img_downscale
        gt = torch.from_numpy(np.asarray(img.resize((W, H), Image.LANCZOS))).float().div(255).to(device)
        rays_o, rays_d = get_rays(get_ray_directions(H, W, ds.Ks[id_]), torch.FloatTensor(ds.poses_dict[id_]))
        rays = torch.cat([rays_o, rays_d, ds.nears[id_] * torch.ones_like(rays_o[:, :1]),
                          ds.fars[id_] * torch.ones_like(rays_o[:, :1])], 1).view(H, W, 8).to(device)
        return name, W, H, gt, rays

    if a.train_check:
        ids = ds.img_ids_train[::max(1, len(ds.img_ids_train) // a.train_check)][:a.train_check]
        vals = []
        with torch.no_grad():
            for id_ in ids:
                name, W, H, gt, rays = load_view(id_)
                own = emb['a'].weight[id_].unsqueeze(0)
                pred = render(models, emb, rays.reshape(-1, 8), own, 32 * 1024 * 4, a.N_samples,
                              a.N_importance).view(H, W, 3).clamp(0, 1)
                vals.append((psnr(pred, gt), psnr(pred[:, W // 2:], gt[:, W // 2:])))
                print(f'train check {name}: full image {vals[-1][0]:.2f} dB, right half {vals[-1][1]:.2f} dB', flush=True)
        print(f'TRAIN CHECK mean over {len(vals)} training photographs, own appearance, static scene only: '
              f'{np.mean([v[0] for v in vals]):.2f} dB full image, {np.mean([v[1] for v in vals]):.2f} dB right half')

    rows = []
    for id_ in ds.img_ids_test:
        name = ds.image_paths[id_]
        img = Image.open(os.path.join(a.root_dir, 'dense/images', name)).convert('RGB')
        W, H = img.size[0] // a.img_downscale, img.size[1] // a.img_downscale
        img = img.resize((W, H), Image.LANCZOS)
        gt = torch.from_numpy(np.asarray(img)).float().div(255).to(device)          # (H, W, 3)
        c2w = torch.FloatTensor(ds.poses_dict[id_])
        rays_o, rays_d = get_rays(get_ray_directions(H, W, ds.Ks[id_]), c2w)         # (H*W, 3) each
        rays = torch.cat([rays_o, rays_d, ds.nears[id_] * torch.ones_like(rays_o[:, :1]),
                          ds.fars[id_] * torch.ones_like(rays_o[:, :1])], 1).view(H, W, 8).to(device)
        half = W // 2
        left_rays, left_gt = rays[:, :half].reshape(-1, 8), gt[:, :half].reshape(-1, 3)
        right_rays, right_gt = rays[:, half:].reshape(-1, 8), gt[:, half:].reshape(-1, 3)

        with torch.no_grad():
            base = psnr(render(models, emb, right_rays, mean_a, 32 * 1024 * 4, a.N_samples, a.N_importance),
                        right_gt)

        vec = torch.nn.Parameter(mean_a.clone())
        opt = torch.optim.Adam([vec], lr=a.lr)
        sched = torch.optim.lr_scheduler.StepLR(opt, step_size=max(1, a.steps // 3), gamma=0.3)
        for step in range(a.steps):
            idx = torch.randint(0, len(left_rays), (a.batch,), device=device)
            loss = torch.mean((render(models, emb, left_rays[idx], vec, a.batch, a.N_samples,
                                      a.N_importance) - left_gt[idx]) ** 2)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()

        with torch.no_grad():
            full = render(models, emb, rays.reshape(-1, 8), vec.detach(), 32 * 1024 * 4,
                          a.N_samples, a.N_importance).view(H, W, 3).clamp(0, 1)
        fitted = psnr(full[:, half:], gt[:, half:])
        left = psnr(full[:, :half], gt[:, :half])
        rows.append((name, W, H, base, fitted, left))
        print(f'{name} {W}x{H}: right-half PSNR {fitted:.2f} dB after fitting on the left half '
              f'(without fitting {base:.2f}; left half {left:.2f})', flush=True)
        both = torch.cat([gt, full], 1).mul(255).byte().cpu().numpy()                # photo | render
        Image.fromarray(both).save(os.path.join(a.out, os.path.splitext(name)[0] + '.png'))

    mean_fit = np.mean([r[4] for r in rows]); mean_base = np.mean([r[3] for r in rows])
    with open(os.path.join(a.out, 'test_psnr.txt'), 'w') as f:
        f.write('# NeRF-W on held-out photographs: appearance fitted on the left half, PSNR on the right half\n')
        f.write(f'# checkpoint {a.ckpt}, img_downscale {a.img_downscale}, {a.steps} Adam steps, static scene only\n')
        f.write('image width height psnr_right_no_fit psnr_right_fitted psnr_left_fitted\n')
        for r in rows:
            f.write(f'{r[0]} {r[1]} {r[2]} {r[3]:.2f} {r[4]:.2f} {r[5]:.2f}\n')
        f.write(f'MEAN over {len(rows)} images: no fit {mean_base:.2f}, fitted {mean_fit:.2f}\n')
    print(f'MEAN right-half PSNR over {len(rows)} test images: {mean_fit:.2f} dB fitted, '
          f'{mean_base:.2f} dB without fitting (NeRF-W paper, Brandenburg Gate: 29.08 dB)')


if __name__ == '__main__':
    main()
