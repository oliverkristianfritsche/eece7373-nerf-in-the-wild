"""Copy nerf2mesh meshes of the Brandenburg scene into the frame of the NeRF-W repo (nerf_pl).

nerf2mesh writes its meshes in its own normalised frame. n2m_prepare_data.py derived the 4x4
matrix nerfpl_from_n2m (stored in n2m_frame.json; the derivation is in that script's docstring).
This script applies it to the vertices of one or more meshes (.ply of stage 0, .obj of stage 1;
several inputs are merged into one mesh) and writes a .ply without texture.

Usage: python n2m_export_mesh.py --frame nerf2mesh_runs/brandenburg_data/n2m_frame.json \
           --mesh nerf2mesh_runs/brandenburg/mesh_stage0/mesh_0.ply --out brandenburg_out/x.ply
"""
import argparse
import json

import numpy as np
import trimesh


def load(path):
    if not path.endswith('.obj'):
        m = trimesh.load(path, force='mesh', process=False)
        return np.asarray(m.vertices, dtype=np.float64), np.asarray(m.faces, dtype=np.int64)
    # nerf2mesh's own .obj: "v x y z", "vt u v", "f v/vt v/vt v/vt"; keep the geometry only
    v, f = [], []
    with open(path) as fp:
        for line in fp:
            if line.startswith('v '):
                v.append([float(x) for x in line.split()[1:4]])
            elif line.startswith('f '):
                f.append([int(x.split('/')[0]) - 1 for x in line.split()[1:4]])
    return np.array(v, dtype=np.float64), np.array(f, dtype=np.int64)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--frame', required=True)
    p.add_argument('--mesh', nargs='+', required=True)
    p.add_argument('--out', required=True)
    a = p.parse_args()

    T = np.array(json.load(open(a.frame))['nerfpl_from_n2m'])
    vs, fs, n = [], [], 0
    for path in a.mesh:
        v, f = load(path)
        print(f'{path}: {len(v)} vertices, {len(f)} faces, '
              f'nerf2mesh-frame bounds {v.min(0).round(3).tolist()} .. {v.max(0).round(3).tolist()}')
        vs.append(v)
        fs.append(f + n)
        n += len(v)
    v = np.concatenate(vs) @ T[:3, :3].T + T[:3, 3]
    f = np.concatenate(fs)
    # T is a rotation times a positive scale (determinant > 0), so the face winding is kept
    assert np.linalg.det(T[:3, :3]) > 0
    trimesh.Trimesh(v, f, process=False).export(a.out)
    print(f'{a.out}: {len(v)} vertices, {len(f)} faces, '
          f'nerf_pl-frame bounds {v.min(0).round(3).tolist()} .. {v.max(0).round(3).tolist()}')


if __name__ == '__main__':
    main()
