"""GIFs and figures of the COLOURED meshes (frames rendered by nerfw/color_meshes.sbatch):

  figures/lego_meshes_colored.gif       test image and the coloured meshes along the test path
  figures/lego_meshes_colored.png       the same as a still figure, three views
  figures/brandenburg_colored_arc.gif   the coloured mesh of the gate, camera swinging
  figures/brandenburg_relight.gif       one mesh, appearance embedding changing
  figures/brandenburg_colored.png       photograph | grey mesh | coloured mesh, same cameras
"""
import argparse
import os

from PIL import Image

from make_animations import tile_gif
from make_figure import load as load_cell


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', default='.')
    p.add_argument('--step', type=int, default=3)
    a = p.parse_args()
    R, out = a.root, os.path.join(a.root, 'figures')
    os.makedirs(out, exist_ok=True)
    ks = list(range(0, 200, a.step))

    lego = os.path.join(R, 'data/nerf_synthetic/lego/test')
    tmp = os.path.join(R, 'anim_tmp/lego_col')
    cols = [('gt', 'Test image')]
    for key, label in [('nerf_orig', 'NeRF, clean'), ('nerf_all', 'NeRF, corrupted'),
                       ('nerfa_all', 'NeRF-A, corrupted'), ('nerfu_all', 'NeRF-U, corrupted'),
                       ('nerfw_all', 'NeRF-W, corrupted')]:
        if os.path.exists(os.path.join(tmp, f'{key}_frame000.png')):
            cols.append((key, label))
    tile_gif(os.path.join(out, 'lego_meshes_colored.gif'), cols, len(ks),
             lambda key, i: os.path.join(lego, f'r_{ks[i]}.png') if key == 'gt'
             else os.path.join(tmp, f'{key}_frame{ks[i]:03d}.png'),
             cell=(240, 240))

    # still figure: three views
    cw, head = 360, 40
    views = [0, 54, 120]
    fig = Image.new('RGB', (cw * len(cols), head + cw * len(views)), 'white')
    from PIL import ImageDraw
    from make_animations import font
    d = ImageDraw.Draw(fig)
    for c, (key, label) in enumerate(cols):
        d.text((c * cw + 10, 9), label, fill='black', font=font(20))
        for r, k in enumerate(views):
            path = os.path.join(lego, f'r_{k}.png') if key == 'gt' else os.path.join(tmp, f'{key}_frame{k:03d}.png')
            fig.paste(load_cell(path, (cw, cw)), (c * cw, head + r * cw))
    fig.save(os.path.join(out, 'lego_meshes_colored.png'))
    print('wrote', os.path.join(out, 'lego_meshes_colored.png'), fig.size)

    arc = os.path.join(R, 'anim_tmp/bg_col_arc')
    if os.path.isdir(arc):
        n = len([f for f in os.listdir(arc) if f.startswith('arc_frame')])
        tile_gif(os.path.join(out, 'brandenburg_colored_arc.gif'), [('arc', 'NeRF-W mesh, coloured by the model')],
                 n, lambda key, i: os.path.join(arc, f'arc_frame{i:03d}.png'), cell=(480, 320), duration=70)

    rel = os.path.join(R, 'anim_tmp/bg_relight')
    if os.path.isdir(rel):
        files = sorted(f for f in os.listdir(rel) if f.endswith('.png'))
        tile_gif(os.path.join(out, 'brandenburg_relight.gif'), [('r', 'One mesh, appearance changing')],
                 len(files), lambda key, i: os.path.join(rel, files[i]), cell=(480, 320), duration=140)

    # photograph | grey mesh | coloured mesh from the cameras of held-out photographs
    ren = os.path.join(R, 'brandenburg_out/renders')
    names = [n for n in ('84113133_8624314215', '85001381_5684151343', '87789955_4151176666')
             if os.path.exists(os.path.join(ren, f'nerfw_colored_{n}.png'))]
    if names:
        cw, ch = 520, 350
        labels = ['Photograph (held out)', 'NeRF-W mesh', 'NeRF-W mesh, coloured by the model']
        fig = Image.new('RGB', (cw * 3, head + ch * len(names)), 'white')
        d = ImageDraw.Draw(fig)
        for c, lab in enumerate(labels):
            d.text((c * cw + 10, 9), lab, fill='black', font=font(20))
        for r, n in enumerate(names):
            paths = [os.path.join(R, 'brandenburg_out/photos', n + '.jpg'),
                     os.path.join(ren, f'nerfw_scale2_s20_{n}.png'), os.path.join(ren, f'nerfw_colored_{n}.png')]
            for c, path in enumerate(paths):
                if os.path.exists(path):
                    fig.paste(load_cell(path, (cw, ch)), (c * cw, head + r * ch))
        fig.save(os.path.join(out, 'brandenburg_colored.png'))
        print('wrote', os.path.join(out, 'brandenburg_colored.png'), fig.size)


if __name__ == '__main__':
    main()
