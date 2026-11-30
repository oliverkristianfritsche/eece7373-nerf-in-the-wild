"""Tile rendered images into one labelled comparison figure (rows = views, columns = methods).

Usage:
  python make_figure.py --dir renders_lego --out figure.png --rows frame000 frame055 \
      --cols "photo=Test image" "lego_gt=Ground truth" ... [--pattern "{col}_{row}.png"]
"""
import argparse
import os

from PIL import Image, ImageDraw, ImageFont


def load(path, size):
    if not os.path.exists(path):              # allow mixing .png renders and .jpg photos
        for ext in ('.png', '.jpg', '.jpeg'):
            alt = os.path.splitext(path)[0] + ext
            if os.path.exists(alt):
                path = alt
                break
    t = Image.open(path)
    if t.mode == 'RGBA':                      # composite transparent renders on white
        bg = Image.new('RGB', t.size, 'white')
        bg.paste(t, mask=t.split()[3])
        t = bg
    t = t.convert('RGB')
    t.thumbnail(size, Image.LANCZOS)
    cell = Image.new('RGB', size, 'white')
    cell.paste(t, ((size[0] - t.width) // 2, (size[1] - t.height) // 2))
    return cell


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dir', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--rows', nargs='+', required=True)
    p.add_argument('--cols', nargs='+', required=True, help='entries "file_key=Label"')
    p.add_argument('--pattern', default='{col}_{row}.png')
    p.add_argument('--cell', nargs=2, type=int, default=[420, 420])
    a = p.parse_args()

    cols = [c.split('=', 1) for c in a.cols]
    cw, ch = a.cell
    head = 40
    try:
        font = ImageFont.truetype('DejaVuSans.ttf', 20)
    except OSError:
        font = ImageFont.load_default()
    fig = Image.new('RGB', (cw * len(cols), head + ch * len(a.rows)), 'white')
    draw = ImageDraw.Draw(fig)
    for c, (key, label) in enumerate(cols):
        draw.text((c * cw + 10, 8), label, fill='black', font=font)
        for r, row in enumerate(a.rows):
            path = os.path.join(a.dir, a.pattern.format(col=key, row=row))
            fig.paste(load(path, (cw, ch)), (c * cw, head + r * ch))
    fig.save(a.out)
    print('wrote', a.out, fig.size)


if __name__ == '__main__':
    main()
