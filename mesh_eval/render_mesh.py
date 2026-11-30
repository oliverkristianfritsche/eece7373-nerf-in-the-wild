"""Render a mesh from given cameras with simple headlight shading (CPU ray casting, no OpenGL).

Used for the qualitative figures: the same camera as a real photograph, so photo and mesh
can be put side by side.

Cameras come from a JSON file: a list of entries
  {"name": ..., "c2w": 3x4 or 4x4 camera-to-world ("right, up, back" axes, as in NeRF),
   "fx": ..., "fy": ..., "cx": ..., "cy": ..., "w": ..., "h": ...}
The mesh must be in the same world frame as the cameras; --scale divides its vertices first.

Alternatively --transforms takes a NeRF-synthetic transforms_*.json and --frames picks views
from it (square images of --max_side pixels).

Usage: python render_mesh.py --mesh m.ply --cameras cams.json --out_dir renders [--max_side 800]
       python render_mesh.py --mesh m.ply --transforms transforms_test.json --frames 0 60 --out_dir renders
"""
import argparse
import json
import os

import numpy as np
import open3d as o3d
import trimesh
from PIL import Image


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mesh', required=True)
    p.add_argument('--cameras', default=None)
    p.add_argument('--transforms', default=None, help='NeRF-synthetic transforms json')
    p.add_argument('--frames', nargs='+', type=int, default=[0])
    p.add_argument('--out_dir', required=True)
    p.add_argument('--prefix', default='')
    p.add_argument('--scale', type=float, default=1.0)
    p.add_argument('--max_side', type=int, default=800, help='longest image side in pixels')
    p.add_argument('--color', action='store_true',
                   help='use the vertex colours stored in the mesh (see nerfw/color_mesh.py)')
    p.add_argument('--vertex_colors', default=None,
                   help='.npy with one RGB colour per vertex, used instead of the stored ones')
    a = p.parse_args()

    m = trimesh.load(a.mesh, force='mesh', process=False, skip_material=True)
    v = (np.asarray(m.vertices) / a.scale).astype(np.float32)
    scene = o3d.t.geometry.RaycastingScene()
    faces = np.asarray(m.faces)
    scene.add_triangles(o3d.core.Tensor(v), o3d.core.Tensor(faces.astype(np.uint32)))
    vc = None
    if a.vertex_colors:
        vc = np.load(a.vertex_colors)[:, :3].astype(np.float32) / 255
    elif a.color:
        vc = np.asarray(m.visual.vertex_colors)[:, :3].astype(np.float32) / 255
    os.makedirs(a.out_dir, exist_ok=True)

    if a.transforms:
        tf = json.load(open(a.transforms))
        side = a.max_side
        fl = side / (2 * np.tan(tf['camera_angle_x'] / 2))
        cams = [{'name': 'frame%03d' % k, 'c2w': tf['frames'][k]['transform_matrix'],
                 'fx': fl, 'fy': fl, 'cx': side / 2, 'cy': side / 2, 'w': side, 'h': side}
                for k in a.frames]
    else:
        cams = json.load(open(a.cameras))

    for cam in cams:
        s = a.max_side / max(cam['w'], cam['h'])
        w, h = int(round(cam['w'] * s)), int(round(cam['h'] * s))
        fx, fy, cx, cy = cam['fx'] * s, cam['fy'] * s, cam['cx'] * s, cam['cy'] * s
        c2w = np.array(cam['c2w'], dtype=np.float32)
        j, i = np.meshgrid(np.arange(h, dtype=np.float32) + 0.5,
                           np.arange(w, dtype=np.float32) + 0.5, indexing='ij')
        d = np.stack([(i - cx) / fx, -(j - cy) / fy, -np.ones_like(i)], -1).reshape(-1, 3)
        d = d @ c2w[:3, :3].T
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        o = np.broadcast_to(c2w[:3, 3], d.shape).astype(np.float32)
        ans = scene.cast_rays(o3d.core.Tensor(np.concatenate([o, d], 1).astype(np.float32)))
        hit = np.isfinite(ans['t_hit'].numpy())
        n = ans['primitive_normals'].numpy()
        # headlight: brightness from the angle between surface normal and viewing ray
        shade = np.abs((n * d).sum(1))
        img = np.ones((h * w, 3), dtype=np.float32)            # white background
        if vc is None:
            img[hit] = (0.15 + 0.85 * shade[hit])[:, None] * np.array([0.80, 0.82, 0.86])
        else:           # vertex colours, interpolated over the triangle, with gentle shading
            f = faces[ans['primitive_ids'].numpy()[hit]]
            uv = ans['primitive_uvs'].numpy()[hit]
            w0 = (1 - uv[:, 0] - uv[:, 1])[:, None]
            col = w0 * vc[f[:, 0]] + uv[:, :1] * vc[f[:, 1]] + uv[:, 1:2] * vc[f[:, 2]]
            img[hit] = (0.45 + 0.55 * shade[hit])[:, None] * col
        out = os.path.join(a.out_dir, f"{a.prefix}{cam['name']}.png")
        Image.fromarray((img.reshape(h, w, 3) * 255).astype(np.uint8)).save(out)
        print(f"{out}: {w}x{h}, {hit.mean() * 100:.1f}% of pixels hit the mesh", flush=True)


if __name__ == '__main__':
    main()
