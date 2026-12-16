"""Make MP4s from a rosbag (sqlite3): side-by-side external|wrist with a mode label, plus each camera alone.
Usage: python3 bag_video.py <bag_dir> <out_prefix>"""
import sqlite3, struct, subprocess, sys, glob
from PIL import Image, ImageDraw, ImageFont

bag, out = sys.argv[1], sys.argv[2]
db = sorted(glob.glob(f'{bag}/bag/*.db3'))[0]
con = sqlite3.connect(f'file:{db}?mode=ro', uri=True)
ids = {n: i for n, i in con.execute('select name,id from topics')}
EXT, WR, MODE = ids['/cameras/external/image_raw'], ids['/cameras/wrist/image_raw'], ids['/teleop/control_mode']


def string(d):
    L = struct.unpack_from('<I', d, 4)[0]
    return d[8:8 + L - 1].decode()


def image(d):
    o = 4 + 8
    L = struct.unpack_from('<I', d, o)[0]; o += 4 + L; o += (-o) % 4
    h, w = struct.unpack_from('<II', d, o); o += 8
    L = struct.unpack_from('<I', d, o)[0]; enc = d[o + 4:o + 4 + L - 1].decode(); o += 4 + L
    o += 1; o += (-o) % 4; o += 4  # is_bigendian, step
    n = struct.unpack_from('<I', d, o)[0]; o += 4
    img = Image.frombytes('RGB', (w, h), d[o:o + n])
    return img if enc == 'rgb8' else Image.frombytes('RGB', (w, h), d[o:o + n], 'raw', 'BGR')


try:
    font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 30)
except OSError:
    font = ImageFont.load_default()
COLORS = {'VR': (40, 120, 230), 'POLICY': (30, 160, 70), 'STOP': (200, 40, 40)}


def ff(path, w, h):
    return subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{w}x{h}',
                             '-r', '30', '-i', '-', '-c:v', 'libx264', '-crf', '18', '-pix_fmt', 'yuv420p', path],
                            stdin=subprocess.PIPE)


sbs, ext, wr = ff(f'{out}.mp4', 1280, 480), ff(f'{out}_external.mp4', 640, 480), ff(f'{out}_wrist.mp4', 640, 480)
mode, wrist, frames, t0, changes = 'STOP', None, 0, None, []
for tid, t, d in con.execute(f'select topic_id,timestamp,data from messages where topic_id in ({EXT},{WR},{MODE}) '
                             'order by timestamp'):
    if tid == MODE:
        m = string(d)
        if m != mode:
            changes.append((t, m))
        mode = m
    elif tid == WR:
        wrist = image(d).resize((640, 480))
    elif wrist is not None:
        t0 = t0 or t
        e = image(d).resize((640, 480))
        canvas = Image.new('RGB', (1280, 480)); canvas.paste(e, (0, 0)); canvas.paste(wrist, (640, 0))
        dr = ImageDraw.Draw(canvas)
        label = f' {mode} '
        box = dr.textbbox((14, 12), label, font=font)
        dr.rectangle((box[0] - 4, box[1] - 4, box[2] + 4, box[3] + 4), fill=COLORS.get(mode, (90, 90, 90)))
        dr.text((14, 12), label, font=font, fill='white')
        dr.text((1280 - 120, 440), f'{(t - t0) / 1e9:5.1f} s', font=ImageFont.truetype(font.path, 24) if hasattr(font, 'path') else font, fill='white')
        sbs.stdin.write(canvas.tobytes()); ext.stdin.write(e.tobytes()); wr.stdin.write(wrist.tobytes())
        frames += 1
for p in (sbs, ext, wr):
    p.stdin.close(); p.wait()
print(f'{out}: {frames} frames = {frames / 30:.1f} s; mode changes:',
      [(round((t - (t0 or t)) / 1e9, 1), m) for t, m in changes])
