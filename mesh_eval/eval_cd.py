"""Chamfer distance between a predicted mesh and the ground-truth mesh, following the
evaluation script the nerf2mesh author posted in ashawkey/nerf2mesh issue #46.

Protocol (theirs):
  * predicted vertices are divided by the scale the method trained with (0.8 for nerf2mesh lego)
  * for BOTH meshes, rays are cast from every test camera (transforms_test.json, 800x800,
    pixel centres) and the first hit points are kept; N // n_cameras of them are drawn at
    random per camera (paper: N = 2.5M)
  * CD = (mean_p min_g |p-g| + mean_g min_p |g-p|) / 2, unsquared Euclidean, dataset world units

--mode author  reproduces a quirk of that script: each mesh is first normalised to the unit box
               (centre + per-axis scale) and the UNtransformed camera rays are traced against it;
               hit points are mapped back afterwards. Use this to compare with paper numbers.
--mode exact   traces the rays against the mesh as it is (geometrically correct visibility).

Differences from the original script that do not change the definition: Open3D's CPU ray caster
instead of cubvh, scipy cKDTree instead of sklearn, and the ground truth is expected already in
world coordinates (the original rotated a Y-up OBJ export by 90 degrees to get there).
"""
import argparse
import json

import numpy as np
import open3d as o3d
import trimesh
from scipy.spatial import cKDTree


def camera_rays(pose, fx, fy, cx, cy, H, W):
    """Same convention as the original get_rays: pixel centres, -z forward, y up."""
    j, i = np.meshgrid(np.arange(H, dtype=np.float32) + 0.5,
                       np.arange(W, dtype=np.float32) + 0.5, indexing='ij')
    d = np.stack([(i - cx) / fx, -(j - cy) / fy, -np.ones_like(i)], -1).reshape(-1, 3)
    d = d @ pose[:3, :3].T
    o = np.broadcast_to(pose[:3, 3], d.shape)
    return o.astype(np.float32), d.astype(np.float32)


def sample_surface(mesh, poses, intr, H, W, N, mode, rng):
    v = np.asarray(mesh.vertices, dtype=np.float64)
    f = np.asarray(mesh.faces)
    if mode == 'author':
        vmin, vmax = v.min(0), v.max(0)
        center, scale = (vmin + vmax) / 2, 1 / (vmax - vmin)
        v = (v - center) * scale
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(v.astype(np.float32)),
                        o3d.core.Tensor(f.astype(np.uint32)))
    per_frame = N // len(poses)
    out, n_hit, n_short = [], 0, 0
    for pose in poses:
        o, d = camera_rays(pose, *intr, H, W)
        ans = scene.cast_rays(o3d.core.Tensor(np.concatenate([o, d], 1)))
        t = ans['t_hit'].numpy()          # in units of |d| (d is not normalised)
        hit = np.isfinite(t)
        pos = o[hit] + t[hit, None] * d[hit]
        n_hit += len(pos)
        if len(pos) < per_frame:          # the original script would raise here
            n_short += 1
            idx = np.arange(len(pos))
        else:
            idx = rng.choice(len(pos), per_frame, replace=False)
        out.append(pos[idx])
    pts = np.concatenate(out).astype(np.float64)
    if mode == 'author':
        pts = pts / scale + center
    return pts, n_hit / len(poses), n_short


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--gt', required=True)
    p.add_argument('--transforms', required=True, help='transforms_test.json')
    p.add_argument('--pred', nargs='+', required=True,
                   help='entries "path" or "path:scale" (vertices are divided by scale)')
    p.add_argument('--N', type=int, default=2500000)
    p.add_argument('--H', type=int, default=800)
    p.add_argument('--W', type=int, default=800)
    p.add_argument('--mode', choices=['author', 'exact'], default='author')
    p.add_argument('--seed', type=int, default=0)
    a = p.parse_args()

    tf = json.load(open(a.transforms))
    poses = np.stack([np.array(fr['transform_matrix'], dtype=np.float32) for fr in tf['frames']])
    fl = a.W / (2 * np.tan(tf['camera_angle_x'] / 2))
    intr = (fl, fl, a.W / 2.0, a.H / 2.0)
    print(f'mode={a.mode} N={a.N} cameras={len(poses)} res={a.W}x{a.H} focal={fl:.2f}', flush=True)

    rng = np.random.default_rng(a.seed)   # ground-truth sampling
    gt = trimesh.load(a.gt, force='mesh', process=False)
    gt_pts, hits, short = sample_surface(gt, poses, intr, a.H, a.W, a.N, a.mode, rng)
    print(f'GT {a.gt}: V={len(gt.vertices)} F={len(gt.faces)} points={len(gt_pts)} '
          f'mean hits/camera={hits:.0f} short cameras={short}', flush=True)
    gt_tree = cKDTree(gt_pts)

    print(f'{"mesh":58s} {"pred->gt":>10s} {"gt->pred":>10s} {"CD":>10s} {"CD x1e3":>8s} {"points":>9s}')
    for entry in a.pred:
        path, _, sc = entry.partition(':')
        sc = float(sc) if sc else 1.0
        m = trimesh.load(path, force='mesh', process=False, skip_material=True)
        m.vertices = np.asarray(m.vertices) / sc
        # own generator per mesh, so a result does not depend on which meshes ran before it
        pts, hits, short = sample_surface(m, poses, intr, a.H, a.W, a.N, a.mode,
                                          np.random.default_rng(a.seed + 1))
        d_pg = gt_tree.query(pts, workers=-1)[0].mean()
        d_gp = cKDTree(pts).query(gt_pts, workers=-1)[0].mean()
        cd = (d_pg + d_gp) / 2
        # label by path: several meshes share the file name mesh_0.*
        name = path[len('meshes/'):] if path.startswith('meshes/') else path
        name += f' (/ {sc:g})' if sc != 1 else ''
        print(f'{name:58s} {d_pg:10.6f} {d_gp:10.6f} {cd:10.6f} {cd * 1e3:8.2f} {len(pts):9d}'
              + (f'  [{short} cameras short]' if short else ''), flush=True)


if __name__ == '__main__':
    main()
