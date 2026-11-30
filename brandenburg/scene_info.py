"""Scene frame and bounds of a Phototourism scene as the NeRF-W repo (nerf_pl) sees it.

nerf_pl rescales the COLMAP reconstruction so that the largest per-image far bound is 5
(datasets/phototourism.py). Checkpoints live in that rescaled frame, so mesh extraction needs
bounds in it. This script builds the dataset exactly as the repo does, then writes:

  scale_factor   COLMAP units per nerf_pl unit  (x_nerf_pl = x_colmap / scale_factor)
  bbox           robust bounding box of the sparse COLMAP points in the nerf_pl frame
  cameras        number of images, and the box of the camera centres

Usage: python scene_info.py --repo external/nerf_pl --root_dir data/phototourism/brandenburg_gate \
           --out brandenburg_out/scene_info.json [--ckpt some.ckpt]
"""
import argparse
import json
import os
import sys

import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--repo', required=True)
    p.add_argument('--root_dir', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--lo', type=float, default=3.0, help='lower percentile of the point cloud')
    p.add_argument('--hi', type=float, default=97.0, help='upper percentile of the point cloud')
    p.add_argument('--pad', type=float, default=0.15, help='padding, fraction of the box size')
    p.add_argument('--n_cameras', type=int, default=4, help='test photographs to export cameras for')
    p.add_argument('--ckpt', default=None, help='optional: print the layer shapes of a checkpoint')
    a = p.parse_args()

    sys.path.insert(0, os.path.abspath(a.repo))
    from datasets.phototourism import PhototourismDataset
    from datasets.colmap_utils import read_points3d_binary

    ds = PhototourismDataset(a.root_dir, split='val', img_downscale=8, use_cache=False)
    raw = read_points3d_binary(os.path.join(a.root_dir, 'dense/sparse/points3D.bin'))
    raw_xyz = np.array([raw[k].xyz for k in raw])
    # the dataset divides the points by scale_factor in place, keeping their order
    ratio = np.abs(raw_xyz).sum() / np.abs(ds.xyz_world).sum()

    xyz = ds.xyz_world
    lo, hi = np.percentile(xyz, a.lo, axis=0), np.percentile(xyz, a.hi, axis=0)
    pad = (hi - lo) * a.pad
    cam = ds.poses[:, :, 3]
    info = {
        'scale_factor': float(ratio),
        'n_images': int(len(ds.img_ids)),
        'n_train': int(ds.N_images_train),
        'n_test': int(ds.N_images_test),
        'n_points': int(len(xyz)),
        'percentiles': [a.lo, a.hi],
        'bbox_min': (lo - pad).round(4).tolist(),
        'bbox_max': (hi + pad).round(4).tolist(),
        'points_min': xyz.min(0).round(3).tolist(),
        'points_max': xyz.max(0).round(3).tolist(),
        'camera_min': cam.min(0).round(3).tolist(),
        'camera_max': cam.max(0).round(3).tolist(),
        'near_min': float(min(ds.nears.values())),
        'far_max': float(max(ds.fars.values())),
    }
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, 'w') as f:
        json.dump(info, f, indent=2)
    print(json.dumps(info, indent=2))

    # Cameras of a few real photographs (held-out test images of the NeRF-W split, plus the
    # image whose appearance the repo's eval.py uses), for same-viewpoint mesh renders.
    from datasets.colmap_utils import read_cameras_binary
    camdata = read_cameras_binary(os.path.join(a.root_dir, 'dense/sparse/cameras.bin'))
    ids = list(ds.img_ids_test[:a.n_cameras])
    if 1123 in ds.poses_dict and 1123 not in ids:
        ids.append(1123)
    cams = []
    for id_ in ids:
        c = camdata[id_]            # one PINHOLE camera per image in this dataset
        cams.append({
            'name': os.path.splitext(ds.image_paths[id_])[0], 'image_id': int(id_),
            'file': ds.image_paths[id_],
            'c2w': np.asarray(ds.poses_dict[id_], dtype=float).round(6).tolist(),
            'fx': float(c.params[0]), 'fy': float(c.params[1]),
            'cx': float(c.params[2]), 'cy': float(c.params[3]),
            'w': int(c.width), 'h': int(c.height),
        })
    # centres of all cameras (nerf_pl frame), for the "where were the photos taken" animation
    centers = {
        'train': [np.asarray(ds.poses_dict[i])[:, 3].round(5).tolist() for i in ds.img_ids_train],
        'test': [np.asarray(ds.poses_dict[i])[:, 3].round(5).tolist() for i in ds.img_ids_test],
        'mean_up': np.mean([np.asarray(ds.poses_dict[i])[:, 1] for i in ds.img_ids_train], 0).round(5).tolist(),
    }
    with open(os.path.join(os.path.dirname(os.path.abspath(a.out)), 'camera_centers.json'), 'w') as f:
        json.dump(centers, f)

    cam_out = os.path.join(os.path.dirname(os.path.abspath(a.out)), 'cameras.json')
    with open(cam_out, 'w') as f:
        json.dump(cams, f, indent=1)
    print('wrote', cam_out, [c['file'] for c in cams])

    if a.ckpt:
        import torch
        sd = torch.load(a.ckpt, map_location='cpu')
        sd = sd.get('state_dict', sd)
        for k in ('nerf_fine.xyz_encoding_1.0.weight', 'nerf_fine.dir_encoding.0.weight',
                  'nerf_fine.transient_encoding.0.weight', 'embedding_a.weight', 'embedding_t.weight'):
            print(k, tuple(sd[k].shape) if k in sd else 'absent')


if __name__ == '__main__':
    main()
