"""Export the scene geometry of a .blend file as one triangle mesh in Blender WORLD coordinates.

NeRF's transforms_*.json store the cameras' matrix_world, so world coordinates are the frame
all NeRF-synthetic reconstructions live in. Runs inside Blender:

  blender --background --factory-startup --disable-autoexec lego.blend \
      --python export_gt_mesh.py -- out.ply

Every render-visible object instance that has geometry is evaluated with its modifiers and
written as triangles (binary little-endian PLY). No scripts stored in the .blend are executed.
"""
import struct
import sys

import bpy
import numpy as np

out_path = sys.argv[sys.argv.index('--') + 1]

scene = bpy.context.scene
print('blender', bpy.app.version_string, '| file', bpy.data.filepath, '| scene', scene.name,
      '| frame', scene.frame_current)
depsgraph = bpy.context.evaluated_depsgraph_get()

all_v, all_f, offset = [], [], 0
GEOM_TYPES = {'MESH', 'CURVE', 'SURFACE', 'FONT', 'META'}
LIMIT = 4.0   # NeRF-synthetic cameras sit at radius ~4; scene content lies well inside
skipped, kept = [], []
print('cameras:', [(o.name, [round(x, 3) for x in o.matrix_world.translation]) for o in scene.objects if o.type == 'CAMERA'])
print('object types:', {t: sum(1 for o in scene.objects if o.type == t) for t in sorted({o.type for o in scene.objects})})
n_obj = 0
for inst in depsgraph.object_instances:
    obj = inst.object
    if obj.type not in GEOM_TYPES:
        continue
    orig = obj.original
    if orig.hide_render:
        skipped.append((orig.name, 'hide_render'))
        continue
    # objects the camera cannot see (e.g. emissive light panels) are not part of the images
    if not getattr(orig, 'visible_camera', True):
        skipped.append((orig.name, 'not visible to camera'))
        continue
    try:
        mesh = obj.to_mesh()
    except RuntimeError:
        continue
    if mesh is None or len(mesh.polygons) == 0:
        obj.to_mesh_clear()
        continue
    mesh.calc_loop_triangles()
    nv, nt = len(mesh.vertices), len(mesh.loop_triangles)
    co = np.empty(nv * 3, dtype=np.float32)
    mesh.vertices.foreach_get('co', co)
    tri = np.empty(nt * 3, dtype=np.int32)
    mesh.loop_triangles.foreach_get('vertices', tri)
    M = np.array(inst.matrix_world, dtype=np.float64)  # copy now: instances are transient
    v = co.reshape(-1, 3).astype(np.float64)
    v = v @ M[:3, :3].T + M[:3, 3]
    if np.abs(v).max() > LIMIT:
        skipped.append((orig.name, 'outside +-%g: min %s max %s parent=%s inst=%s' % (
            LIMIT, v.min(0).round(2).tolist(), v.max(0).round(2).tolist(),
            orig.parent.name if orig.parent else None, inst.is_instance)))
        obj.to_mesh_clear()
        continue
    kept.append((orig.name, nt))
    all_v.append(v.astype(np.float32))
    all_f.append(tri.reshape(-1, 3) + offset)
    offset += nv
    n_obj += 1
    obj.to_mesh_clear()

print('SKIPPED %d objects:' % len(skipped))
for name, why in skipped:
    print('   skip', name, '|', why)
print('KEPT %d objects; largest by triangles:' % len(kept), sorted(kept, key=lambda k: -k[1])[:8])
V = np.concatenate(all_v)
F = np.concatenate(all_f).astype(np.int32)
print(f'objects {n_obj} | V {len(V)} F {len(F)} | bounds min {V.min(0).round(4).tolist()} '
      f'max {V.max(0).round(4).tolist()}')

with open(out_path, 'wb') as f:
    f.write((
        'ply\nformat binary_little_endian 1.0\n'
        f'element vertex {len(V)}\nproperty float x\nproperty float y\nproperty float z\n'
        f'element face {len(F)}\nproperty list uchar int vertex_indices\nend_header\n'
    ).encode('ascii'))
    f.write(V.astype('<f4').tobytes())
    rec = np.empty(len(F), dtype=[('n', 'u1'), ('idx', '<i4', 3)])
    rec['n'] = 3
    rec['idx'] = F
    f.write(rec.tobytes())
print('wrote', out_path)
