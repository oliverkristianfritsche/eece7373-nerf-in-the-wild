"""Quick headless sanity preview of meshes: orthographic depth splats of the vertices
along the three axes, one row per mesh. No OpenGL needed.

Usage: python preview_mesh.py out.png mesh1.ply [mesh2.obj ...]
"""
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import trimesh


def depth_splat(v, axis, res=360):
    """Depth image looking down `axis` (nearest surface along +axis wins)."""
    others = [a for a in range(3) if a != axis]
    lo, hi = v.min(0), v.max(0)
    span = (hi - lo).max()
    c = (lo + hi) / 2
    uv = ((v[:, others] - c[others]) / span + 0.5) * (res - 1)
    uv = np.clip(np.round(uv).astype(int), 0, res - 1)
    d = v[:, axis]
    img = np.full((res, res), -np.inf)
    np.maximum.at(img, (uv[:, 1], uv[:, 0]), d)
    img[np.isinf(img)] = np.nan
    return img[::-1]


def main():
    out, paths = sys.argv[1], sys.argv[2:]
    fig, axes = plt.subplots(len(paths), 3, figsize=(10.5, 3.6 * len(paths)), squeeze=False)
    for r, p in enumerate(paths):
        m = trimesh.load(p, force='mesh', process=False)
        v = np.asarray(m.vertices)
        # sample points on faces so coarse meshes with big triangles still fill in
        pts, _ = trimesh.sample.sample_surface(m, 400000)
        v = np.concatenate([v, pts])
        b = np.round(m.bounds, 3).tolist()
        for a in range(3):
            ax = axes[r, a]
            ax.imshow(depth_splat(v, a), cmap='viridis')
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title('view along ' + 'xyz'[a], fontsize=9)
        name = p.split('/')[-1]
        axes[r, 0].set_ylabel(f'{name}\nV={len(m.vertices)} F={len(m.faces)}', fontsize=7)
        print(name, 'V', len(m.vertices), 'F', len(m.faces), 'bounds', b)
    plt.tight_layout()
    plt.savefig(out, dpi=80)
    print('wrote', out)


if __name__ == '__main__':
    main()
