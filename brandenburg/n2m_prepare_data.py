"""Prepare the Phototourism Brandenburg Gate scene for nerf2mesh.

nerf2mesh's COLMAP loader (nerf/colmap_provider.py) assumes that all images have one size and,
for the rasterizer of stage 1, that fx == fy with the principal point at the image centre.
The Phototourism photographs have many sizes. This script therefore

  1. keeps the images of the NeRF-W training split (brandenburg.tsv, split == train; rows
     without an id are ignored, as the NeRF-W repo does),
  2. cuts the largest centred window with the target aspect ratio out of every image and
     resizes it to one common size (cv2.INTER_AREA). A crop plus a uniform resize is an exact
     pinhole operation: the focal length is multiplied by the resize factor and the principal
     point stays (to within half a source pixel) at the centre,
  3. writes a COLMAP model <out>/sparse/0 in which every image has its own PINHOLE camera with
     the new size and intrinsics, the unchanged pose, and its 2D points moved into the new
     image (nerf2mesh derives a near/far range per image from them). Camera ids are renumbered
     from 1 because the loader reads the image size from camera 1. points3D.bin is copied,
  4. reproduces the transform that the loader applies to COLMAP world coordinates, checks it
     against the loader itself, chooses --scale so that the gate fills the unit cube (mesh
     cascade 0 of nerf2mesh), and writes everything to <out>/n2m_frame.json.

The loader maps a COLMAP point x to   x_n2m = scale * M @ R @ (x - center)   where
  center  mean of the sparse COLMAP points (mean camera position with --enable_cam_center),
  R       rotation that turns the mean camera y axis into +z (rotmat() of the loader),
  M       [[0,1,0],[1,0,0],[0,0,-1]] (the loader swaps x and y and negates z),
  scale   the --scale argument of main.py.
The NeRF-W repo (nerf_pl) uses x_nerfpl = x_colmap / scale_factor, so
  x_nerfpl = (R.T @ M.T @ x_n2m / scale + center) / scale_factor.

Usage: python n2m_prepare_data.py --repo <nerf2mesh> --root_dir data/phototourism/brandenburg_gate \
           --scene_info brandenburg_out/scene_info.json --out nerf2mesh_runs/brandenburg_data
"""
import argparse
import csv
import json
import os
import shutil
import struct
import sys
from types import SimpleNamespace

import cv2
import numpy as np


def write_cameras_binary(path, cams):
    """cams: list of (camera_id, width, height, fx, fy, cx, cy); COLMAP model 1 = PINHOLE."""
    with open(path, 'wb') as f:
        f.write(struct.pack('<Q', len(cams)))
        for cid, w, h, fx, fy, cx, cy in cams:
            f.write(struct.pack('<iiQQ', cid, 1, w, h))
            f.write(struct.pack('<dddd', fx, fy, cx, cy))


def write_images_binary(path, images):
    """images: list of (image_id, qvec, tvec, camera_id, name, xys [N,2], point3D_ids [N])."""
    with open(path, 'wb') as f:
        f.write(struct.pack('<Q', len(images)))
        for iid, qvec, tvec, cid, name, xys, pids in images:
            f.write(struct.pack('<idddddddi', iid, *qvec, *tvec, cid))
            f.write(name.encode('utf-8') + b'\x00')
            f.write(struct.pack('<Q', len(pids)))
            for (x, y), pid in zip(xys, pids):
                f.write(struct.pack('<ddq', x, y, pid))


def rotmat(a, b):
    """Rotation that turns direction a into direction b; same formula as the loader."""
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v = np.cross(a, b)
    c = np.dot(a, b)
    s = np.linalg.norm(v)
    kmat = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + kmat + kmat.dot(kmat) * ((1 - c) / (s ** 2 + 1e-10))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--repo', required=True, help='nerf2mesh working copy')
    p.add_argument('--root_dir', required=True, help='.../brandenburg_gate (has dense/ and the tsv)')
    p.add_argument('--scene_info', required=True, help='scene_info.json of the NeRF-W side (scale_factor)')
    p.add_argument('--out', required=True)
    p.add_argument('--size', nargs=2, type=int, default=[480, 320], help='common width height')
    p.add_argument('--max_upscale', type=float, default=1.25, help='drop images that would be enlarged more')
    p.add_argument('--min_points', type=int, default=16, help='drop images with fewer sparse points in the crop')
    p.add_argument('--gate_box', nargs=6, type=float,
                   default=[-0.57, -0.21, 0.41, 0.67, 0.24, 1.12],
                   help='box of the gate in the nerf_pl frame: xmin ymin zmin xmax ymax zmax')
    p.add_argument('--fill', type=float, default=0.8,
                   help='largest |coordinate| of the gate box in the nerf2mesh frame')
    a = p.parse_args()

    sys.path.insert(0, os.path.abspath(a.repo))
    from nerf.colmap_utils import read_cameras_binary, read_images_binary, read_points3d_binary

    W, H = a.size
    src = os.path.join(a.root_dir, 'dense')
    camdata = read_cameras_binary(os.path.join(src, 'sparse', 'cameras.bin'))
    imdata = read_images_binary(os.path.join(src, 'sparse', 'images.bin'))
    tsv = [f for f in os.listdir(a.root_dir) if f.endswith('.tsv')][0]
    with open(os.path.join(a.root_dir, tsv)) as f:
        rows = list(csv.DictReader(f, delimiter='\t'))
    # like nerf_pl (datasets/phototourism.py), ignore the rows that have no id
    train_names = {r['filename'] for r in rows if r['split'] == 'train' and r['id'] != ''}
    print(f'{len(imdata)} images in the COLMAP model; {tsv}: {len(rows)} rows, '
          f'{len(train_names)} train images with an id (the NeRF-W training set)')

    os.makedirs(os.path.join(a.out, 'images'), exist_ok=True)
    os.makedirs(os.path.join(a.out, 'sparse', '0'), exist_ok=True)

    cams, images, dropped = [], [], []
    stats = {'portrait': 0, 'resize_min': 9.0, 'resize_max': 0.0}
    for iid in sorted(imdata):
        im = imdata[iid]
        if im.name not in train_names:
            continue
        cam = camdata[im.camera_id]
        assert cam.model == 'PINHOLE', cam.model
        fx, fy, cx, cy = cam.params
        img = cv2.imread(os.path.join(src, 'images', im.name), cv2.IMREAD_COLOR)
        h, w = img.shape[:2]
        assert (w, h) == (cam.width, cam.height), (im.name, w, h, cam.width, cam.height)
        # largest centred window with the target aspect ratio
        if w * H >= h * W:
            ch, cw = h, int(round(h * W / H))
        else:
            cw, ch = w, int(round(w * H / W))
        x0, y0 = (w - cw) // 2, (h - ch) // 2
        sx, sy = W / cw, H / ch
        xys = (im.xys - np.array([x0, y0])) * np.array([sx, sy])
        keep = (im.point3D_ids != -1) & (xys[:, 0] >= 0) & (xys[:, 0] < W) & (xys[:, 1] >= 0) & (xys[:, 1] < H)
        if sx > a.max_upscale or keep.sum() < a.min_points:
            dropped.append((im.name, w, h, round(sx, 2), int(keep.sum())))
            continue
        small = cv2.resize(img[y0:y0 + ch, x0:x0 + cw], (W, H), interpolation=cv2.INTER_AREA)
        name = os.path.splitext(im.name)[0] + '.png'
        cv2.imwrite(os.path.join(a.out, 'images', name), small)
        cid = len(cams) + 1
        cams.append((cid, W, H, fx * sx, fy * sy, (cx - x0) * sx, (cy - y0) * sy))
        images.append((iid, im.qvec, im.tvec, cid, name, xys[keep], im.point3D_ids[keep]))
        stats['portrait'] += int(h > w)
        stats['resize_min'] = min(stats['resize_min'], sx)
        stats['resize_max'] = max(stats['resize_max'], sx)

    write_cameras_binary(os.path.join(a.out, 'sparse', '0', 'cameras.bin'), cams)
    write_images_binary(os.path.join(a.out, 'sparse', '0', 'images.bin'), images)
    shutil.copyfile(os.path.join(src, 'sparse', 'points3D.bin'), os.path.join(a.out, 'sparse', '0', 'points3D.bin'))
    c = np.array([x[3:] for x in cams])
    print(f'kept {len(images)} images at {W}x{H} ({stats["portrait"]} were portrait), dropped {len(dropped)}')
    for d in dropped:
        print('  dropped (name, w, h, resize factor, sparse points in crop):', d)
    print(f'resize factor {stats["resize_min"]:.3f} .. {stats["resize_max"]:.3f}; '
          f'|fx/fy - 1| max {np.abs(c[:, 0] / c[:, 1] - 1).max():.2e}; '
          f'|cx - W/2| max {np.abs(c[:, 2] - W / 2).max():.3f} px, |cy - H/2| max {np.abs(c[:, 3] - H / 2).max():.3f} px')

    # ---- the transform of the loader, from the model just written ---------------------------
    out_model = os.path.join(a.out, 'sparse', '0')
    imdata2 = read_images_binary(os.path.join(out_model, 'images.bin'))
    camdata2 = read_cameras_binary(os.path.join(out_model, 'cameras.bin'))
    assert len(imdata2) == len(images) and camdata2[1].width == W and camdata2[1].height == H
    ptsdata = read_points3d_binary(os.path.join(out_model, 'points3D.bin'))
    pts = np.array([ptsdata[k].xyz for k in sorted(ptsdata)])
    w2c = np.stack([np.vstack([np.hstack([imdata2[k].qvec2rotmat(), imdata2[k].tvec[:, None]]), [0, 0, 0, 1]])
                    for k in sorted(imdata2)])
    c2w = np.linalg.inv(w2c)
    center = pts.mean(0)
    up = c2w[:, :3, 1].mean(0)
    R = rotmat(up, np.array([0.0, 0.0, 1.0]))
    M = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
    MR = M @ R

    scale_factor = json.load(open(a.scene_info))['scale_factor']
    g = np.array(a.gate_box)
    corners = np.array([[g[i], g[j], g[k]] for i in (0, 3) for j in (1, 4) for k in (2, 5)])
    corners_unscaled = (corners * scale_factor - center) @ MR.T
    scale = float(np.round(a.fill / np.abs(corners_unscaled).max(), 4))
    cam_n2m = scale * (c2w[:, :3, 3] - center) @ MR.T
    pts_n2m = scale * (pts - center) @ MR.T
    gate_n2m = scale * corners_unscaled

    # the loader itself, with that scale: its transformed sparse points must equal ours
    from nerf.colmap_provider import ColmapDataset
    opt = SimpleNamespace(path=a.out, downscale=1, preload=False, scale=scale, fp16=False, bound=16,
                          enable_cam_center=False, enable_sparse_depth=False, enable_dense_depth=False,
                          enable_cam_near_far=True, camera_traj='', vis_pose=False, min_near=0.05,
                          patch_size=1, stage=0, random_image_batch=True, num_rays=4096)
    ds = ColmapDataset(opt, device='cpu', type='val')
    err_pts = float(np.abs(ds.pts3d - pts_n2m).max())
    val_ids = np.arange(len(images))[::8]
    err_cam = float(np.abs(ds.poses[:, :3, 3].numpy() - cam_n2m[val_ids]).max())
    print(f'check against ColmapDataset: max |difference| sparse points {err_pts:.2e}, camera centres {err_cam:.2e}')
    assert err_pts < 1e-6 and err_cam < 1e-4

    # 4x4 matrix: nerf2mesh frame -> nerf_pl frame
    T = np.eye(4)
    T[:3, :3] = MR.T / (scale * scale_factor)
    T[:3, 3] = center / scale_factor
    back = (np.c_[gate_n2m, np.ones(8)] @ T.T)[:, :3]
    assert np.abs(back - corners).max() < 1e-9
    info = {
        'image_size': [W, H], 'n_images': len(images), 'n_dropped': len(dropped),
        'colmap_center': center.tolist(), 'R': R.tolist(), 'M': M.tolist(),
        'scale': scale, 'scale_factor_nerfpl': scale_factor,
        'nerfpl_from_n2m': T.tolist(),
        'gate_box_nerfpl': a.gate_box,
        'gate_box_n2m_min': gate_n2m.min(0).round(4).tolist(), 'gate_box_n2m_max': gate_n2m.max(0).round(4).tolist(),
        'cameras_n2m_min': cam_n2m.min(0).round(3).tolist(), 'cameras_n2m_max': cam_n2m.max(0).round(3).tolist(),
        'points_n2m_percentile_1': np.percentile(pts_n2m, 1, axis=0).round(3).tolist(),
        'points_n2m_percentile_99': np.percentile(pts_n2m, 99, axis=0).round(3).tolist(),
        'near_far_n2m_median': np.median(ds.cam_near_far.numpy(), axis=0).round(3).tolist(),
        'check_max_abs_diff_points': err_pts, 'check_max_abs_diff_cameras': err_cam,
    }
    with open(os.path.join(a.out, 'n2m_frame.json'), 'w') as f:
        json.dump(info, f, indent=1)
    print(json.dumps(info, indent=1))


if __name__ == '__main__':
    main()
