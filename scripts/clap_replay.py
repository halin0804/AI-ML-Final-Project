"""Render the KTH 20 A/B comparison from local pose tracks and classifier output."""
import argparse
import csv
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile

from matplotlib import get_data_path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.io import wavfile

from utils.foley import Settings, detect, SR
from utils.foley_audio import render

W, H, FPS = 1280, 720, 25
BG, PANEL, LINE = '#0e1522', '#141f30', '#2b3c52'
INK, DIM, REF = '#f5f7fc', '#a8b9d1', '#a9aeff'
COLORS = ('#ffba72', '#59e4c1')
SETTINGS = (Settings(), Settings(clap_space='image', clap_timing='first'))


@lru_cache(None)
def font(size, face):
    file = ('DejaVuSansMono' if face == 'mono' else 'DejaVuSans')
    if face == 'bold':
        file += '-Bold'
    return ImageFont.truetype(str(Path(get_data_path()) / 'fonts/ttf' / (file+'.ttf')), size)


def text(draw, x, y, value, size=20, color=INK, face='regular', anchor='lm'):
    draw.text((x, y), value, font=font(size, face), anchor=anchor, fill=color)


def pose_view(xy, i, zoom, color, pulse):
    # Keep a fixed camera for both variants. The crop is centered on the first closure.
    canvas = Image.new('RGB', (1120, 776), PANEL)
    d = ImageDraw.Draw(canvas)
    for x in range(0, 1120, 80):
        for y in range(0, 776, 80):
            d.ellipse((x-2, y-2, x+2, y+2), fill=LINE)
    source, scale = (([81, 45], 28) if zoom else ([81, 61], 9))
    pos = (xy-source)*scale + [560, 388]
    pts = pos[i]

    def dot(p, r, fill):
        x, y = p
        d.ellipse((x-r, y-r, x+r, y+r), fill=fill)

    def stroke(a, b, w, c):
        d.line([tuple(a), tuple(b)], fill=c, width=w)
        dot(a, w/2, c)
        dot(b, w/2, c)

    def hands(frame):
        return np.array([frame[[15+s, 17+s, 19+s]].mean(0) for s in (0, 1)])

    for k in range(max(0, i-5), i):
        for p in hands(pos[k]):
            dot(p, 14-(i-k)*1.6, '#415670')
    d.polygon([tuple(pts[j]) for j in (11, 12, 24, 23)], fill='#21344d')
    for a,b in [(11,12),(11,23),(12,24),(23,24),(23,25),(24,26),(25,27),(26,28),
                (27,29),(28,30),(29,31),(30,32)]:
        stroke(pts[a], pts[b], 11, '#8ea7c7')
    head = pts[[7, 8]].mean(0)
    stroke(head, pts[[11,12]].mean(0), 11, '#8ea7c7')
    dot(head, 4.1*scale, '#c1d2e9')
    for s in (0, 1):
        for a,b in [(11,13),(13,15),(15,19),(15,17),(17,19)]:
            stroke(pts[a+s], pts[b+s], (20 if zoom else 13) if a<15 else 8, INK)
        for j in [11,13,15]:
            dot(pts[j+s], 16 if zoom else 12, INK)
    for p in hands(pts):
        dot(p, 27 if zoom else 19, color)
        dot(p, 11 if zoom else 7, BG)
    if 0 <= pulse < 6:
        x, y = hands(pts).mean(0)
        r = (95 if zoom else 54) + 16*pulse
        d.ellipse((x-r, y-r, x+r, y+r), outline=color, width=10-pulse)
    return canvas.resize((560,388), Image.Resampling.LANCZOS)


def offsets(ref, onsets):
    # For this clip, all candidate matches are unique within a quarter second.
    if np.any(np.diff(ref) < 13):
        raise ValueError('Reference windows overlap')
    result = []
    for f in ref:
        hits = [k for k in onsets if abs(k-f) <= 6]
        if len(hits) > 1:
            raise ValueError('Ambiguous match')
        result.append(hits[0]-f if hits else None)
    return result


def diff_label(delta):
    if delta is None:
        return 'Missed'
    if delta == 0:
        return 'In sync'
    return f"{abs(delta)*40} ms " + ('early' if delta < 0 else 'late')


def frame(xy, ref, tracks, variant, i, start, end, slow, pulse):
    image = Image.new('RGB', (W,H), BG)
    d = ImageDraw.Draw(image)
    color = COLORS[variant]
    zoom = slow > 1
    text(d, 52, 41, 'KTH 20    /    EXPLORATORY VALIDATION', 17, DIM, 'bold')
    text(d, 1228, 41, 'FIRST CLAP    /    0.2× SPEED' if zoom else 'FULL CLIP    /    1× SPEED',
         17, DIM, 'bold', 'rm')
    name = ('A   Before', 'B   After')[variant]
    text(d, 50, 96, name, 40, color, 'bold')
    method = ('Minimum 3D hand distance', 'First 2D threshold crossing')[variant]
    text(d, 323, 98, method, 27)
    text(d, 1228, 98, f'{i/FPS:.2f} s', 30, INK, 'mono', 'rm')
    image.paste(pose_view(xy, i, zoom, color, pulse), (50, 144))
    text(d, 665, 172, 'Clap timing', 28, INK, 'bold')
    text(d, 1226, 172, 'SOURCE TIME', 16, DIM, 'mono', 'rm')
    labels = ['Contact', 'A   Before', 'B   After'] if zoom else ['Contact', 'Sound', 'Timing']
    for j, x in enumerate((668, 837, 1040)):
        c = REF if j == 0 else COLORS[j-1] if zoom else color
        text(d, x, 227, labels[j], 21, c, 'bold')
    for n, f in enumerate(ref):
        y = 279 + n*56
        d.line((666,y-28,1228,y-28), fill=LINE, width=1)
        active = n==0 if zoom else f-3 <= i < f+13
        if active:
            d.rectangle((649,y-16,653,y+16), fill=color)
        text(d, 667, y, f'{f/FPS:.2f} s', 22, INK if active else DIM, 'mono')
        if zoom:
            for a,x in enumerate((837,1040)):
                text(d, x, y, diff_label(tracks[a][n]), 21, COLORS[a] if a==variant else DIM)
        else:
            delta = tracks[variant][n]
            text(d, 837, y, '—' if delta is None else f'{(f+delta)/FPS:.2f} s',
                 22, INK if active else DIM, 'mono')
            text(d, 1040, y, diff_label(delta), 21, color if active else INK)
    text(d, 667, 507, 'One source frame lasts 40 ms.', 19, DIM)
    # This overlay is computed after synthesis. References do not trigger audio.
    text(d, 51, 575, 'AI contact', 18, REF, 'bold')
    text(d, 51, 618, 'Clap sound', 18, color, 'bold')
    x_at = lambda idx: 209 + round((idx-start)*1017/(end-start))
    for y in (575,618):
        d.line((209,y,1226,y), fill=LINE, width=3)
    for f,delta in zip(ref, tracks[variant]):
        if start <= f < end:
            x = x_at(f)
            d.polygon([(x,563),(x+12,575),(x,587),(x-12,575)], fill=REF)
        if delta is not None and start <= f+delta < end:
            x = x_at(f+delta)
            d.ellipse((x-10,608,x+10,628), fill=color)
    x = x_at(i)
    d.line((x,550,x,642), fill=INK, width=3)
    text(d, 51, 675, 'Contacts are provisional AI estimates from silent video. Audio is synthesized from detected motion.', 19, DIM)
    return image


def run(root, out):
    pose = dict(np.load(root / 'data/processed/kth20.npz'))
    pred = np.load(root / 'runs/travel_weighted/predictions/kth20.npz')
    t = pose['time']
    if not (np.allclose(t, np.arange(len(t))/FPS) and np.allclose(t, pred['time'])
            and np.isclose(pose['duration'], len(t)/FPS)):
        raise ValueError('Expected matching 25 fps tracks')
    xy = pose['xy'] * [pose['width'], pose['height']]
    variants = [detect(pose, pred['probs'], cfg) for cfg in SETTINGS]
    sounds = []
    onsets = []
    for events, env, duration in variants:
        if any(row['event_type'] != 'clap' for row in events):
            raise ValueError('This replay expects only claps')
        sounds.append(render(events,t,env,duration)[0])
        onsets.append([row['onset_frame_0based'] for row in events])
    with (root / 'planning/events.csv').open(encoding='utf-8-sig') as f:
        ref = sorted(int(r['onset_frame_0based']) for r in csv.DictReader(f)
                     if r['clip_id']=='kth20' and r['event_type']=='clap' and r['uncertain']=='0')
    tracks = [offsets(ref, v) for v in onsets]
    if len(ref)!=4 or any(sum(x is not None for x in tr)!=len(v) for tr,v in zip(tracks,onsets)):
        raise ValueError('Unexpected reference count or unmatched sounds')
    segments = [(v,0,len(t),1) for v in (0,1)] + [(v,20,37,5) for v in (0,1)]
    audio = []
    step = SR//FPS
    for v, start, end, slow in segments:
        # Stretch only the time between events, retaining the original clap timbre.
        pcm = np.zeros((end-start)*slow*step, np.int16)
        if slow==1:
            pcm[:] = sounds[v]
        else:
            for k in onsets[v]:
                if start <= k < end:
                    a = (k-start)*slow*step
                    src = sounds[v][k*step:(k+8)*step]
                    pcm[a:a+len(src)] = src
        audio.append(pcm)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp)/'track.wav'
        wavfile.write(wav, SR, np.concatenate(audio))
        args = ['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24',
                '-s',f'{W}x{H}','-framerate',str(FPS),'-i','pipe:0','-i',str(wav),'-c:v','libx264',
                '-crf','16','-pix_fmt','yuv420p','-c:a','aac','-b:a','192k','-movflags','+faststart',str(out)]
        with subprocess.Popen(args, stdin=subprocess.PIPE) as proc:
            for v,start,end,slow in segments:
                for j in range((end-start)*slow):
                    i = start+j//slow
                    pulse = min([j-(k-start)*slow for k in onsets[v] if start<=k<=i] or [100])
                    proc.stdin.write(frame(xy,ref,tracks,v,i,start,end,slow,pulse).tobytes())
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError('FFmpeg encoding failed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    run(args.root, args.out)
