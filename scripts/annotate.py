"""Review original frames or enter known frame indices. Add one human label at a time."""
from __future__ import annotations

import argparse
import csv
import io
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from scripts.p1_create_raw_keypoints import probe, rgb_frames
from utils.foley_eval import TYPES, annotations
from utils.manifest import ROOT, SPLITS, get_rows, safe_id, sha256

FIELDS = ('clip_id', 'event_id', 'event_type', 'onset_frame_0based', 'onset_sec',
          'offset_frame_0based', 'offset_sec', 'uncertain', 'annotation_notes')
MARKS = {'c': 'clap', '1': 'step_left', '2': 'step_right', 'f': 'landing', 'r': 'rustle'}
STEPS = {'a': -1, 'd': 1, 'j': -10, 'l': 10}


def timeline(clip):
    path = ROOT / 'data' / 'raw_keypoints' / f'{safe_id(clip)}.npz'
    if not path.is_file():
        raise ValueError(f'Run p1 first. Missing {path}')
    with np.load(path, allow_pickle=False) as z:
        if str(z['clip_id']) != clip:
            raise ValueError('Clip ID and keypoint file disagree')
        t = z['time'].astype(float)
        if (t.ndim != 1 or len(t) < 2 or t[0] != 0 or not np.isfinite(t).all()
                or not (np.diff(t) > 0).all() or not np.array_equal(z['frame'], np.arange(len(t)))):
            raise ValueError('Invalid frame order or timestamps in p1 output')
        return t, str(z['video_sha256'])


def event(clip, t, kind, start, end=None, uncertain=False, notes=''):
    if kind not in TYPES or start is None or not 0 <= start < len(t):
        raise ValueError(f'Choose a valid event and frame from 0 to {len(t)-1}')
    if kind == 'rustle':
        if end is None or not start < end < len(t):
            raise ValueError('Rustle needs a later end frame within this clip')
    elif end is not None:
        raise ValueError('Only rustle takes an end frame')
    return dict(clip_id=clip, event_id=f'{clip}_{kind}_{start:06d}', event_type=kind,
                onset_frame_0based=start, onset_sec=f'{t[start]:.9f}',
                offset_frame_0based='' if end is None else end,
                offset_sec='' if end is None else f'{t[end]:.9f}',
                uncertain=int(uncertain), annotation_notes=notes)


def read_existing(data):
    if not data:
        return FIELDS, []
    reader = csv.DictReader(io.StringIO(data.decode('utf-8-sig'), newline=''), strict=True)
    fields = reader.fieldnames or []
    rows = list(reader)
    if (not set(FIELDS).issubset(fields) or len(set(fields)) != len(fields)
            or any(None in r or None in r.values() for r in rows)):
        raise ValueError('Unexpected annotations CSV layout. Existing file left unchanged.')
    return fields, rows


def add_label(path, row, t):
    """Append without rewriting existing bytes or replacing concurrent edits."""
    if path.suffix.lower() != '.csv' or path.is_symlink():
        raise ValueError('Choose a regular .csv file')
    path.parent.mkdir(exist_ok=True, parents=True)
    lock = path.with_name(path.name + '.lock')
    lock.touch(exist_ok=False)
    try:
        original = path.read_bytes() if path.exists() else b''
        fields, rows = read_existing(original)
        matching = [r for r in rows if r['clip_id'] == row['clip_id']]
        annotations(matching, t, t[-1] + np.median(np.diff(t)))
        for r in matching:
            if r['event_type'] != row['event_type']:
                continue
            same_frame = (r['onset_frame_0based'] != '' and
                          int(r['onset_frame_0based']) == row['onset_frame_0based'])
            same_time = (r['onset_sec'] != '' and
                         abs(float(r['onset_sec']) - float(row['onset_sec'])) < .002)
            if same_frame or same_time:
                raise ValueError('This event and onset already exist')
        if any(r['event_id'] == row['event_id'] for r in rows):
            raise ValueError('This event ID already exists')
        buf = io.StringIO(newline='')
        writer = csv.DictWriter(buf, fieldnames=fields)
        if not original:
            writer.writeheader()
        elif not original.endswith((b'\n', b'\r')):
            buf.write('\r\n')
        writer.writerow(row)
        with NamedTemporaryFile(dir=path.parent, delete=False) as f:
            tmp = Path(f.name)
            try:
                f.write(original + buf.getvalue().encode('utf-8'))
                f.flush()
                os.fsync(f.fileno())
                f.close()
                if (path.read_bytes() if path.exists() else b'') != original:
                    raise ValueError('Annotations changed. Reopen before adding a label.')
                os.replace(tmp, path)
            finally:
                tmp.unlink(missing_ok=True)
    finally:
        lock.unlink(missing_ok=True)
    print(f'Saved {row["event_id"]} at {row["onset_sec"]} s')


def previews(video, digest, t):
    """Use p1's decoder. Cache JPEG previews for random access on short clips."""
    import cv2
    if sha256(video) != digest:
        raise ValueError('Video differs from the file used in p1')
    meta = probe(video)
    if len(t) != len(meta['time']) or not np.allclose(t, meta['time'], rtol=0, atol=1e-7):
        raise ValueError('Video PTS do not match p1 output')
    frames = []
    for rgb in rgb_frames(video, meta['transfer']):
        ok, encoded = cv2.imencode('.jpg', rgb[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 97])
        if not ok:
            raise ValueError('Preview encoding failed')
        frames.append(encoded)
    if len(frames) != len(t):
        raise ValueError('Frame count differs from p1 output')
    return frames


def review(args, t, digest):
    import cv2
    video = args.video
    if not video:
        matches = [r for r in get_rows(SPLITS) if r['clip_id'] == args.clip_id]
        if not matches:
            raise ValueError('Pass --video for a pilot, or register this clip as ready')
        video = ROOT / 'data' / 'raw_videos' / matches[0]['local_filename']
    frames = previews(video, digest, t)
    path = args.annotations
    previous = read_existing(path.read_bytes() if path.exists() else b'')[1]
    labels = [r for r in previous if r['clip_id'] == args.clip_id]
    title = 'Human annotation | ' + args.clip_id
    i, uncertain = 0, args.uncertain
    kind = start = end = None
    status = 'Choose a contact or the start of a rustle.'
    try:
        while True:
            frame = cv2.imdecode(frames[i], cv2.IMREAD_COLOR)
            h, w = frame.shape[:2]
            scale = min(1040 / w, 570 / h, 1.)
            frame = cv2.resize(frame, (round(w * scale), round(h * scale)))
            canvas = np.full((frame.shape[0] + 154, 1040, 3), (31, 26, 23), np.uint8)
            x = (canvas.shape[1] - frame.shape[1]) // 2
            canvas[:frame.shape[0], x:x + frame.shape[1]] = frame
            here = [r['event_type'] for r in labels if str(r['onset_frame_0based']) == str(i)]
            lines = [f'Frame {i}/{len(t) - 1}     {t[i]:.6f} s     Saved here: {", ".join(here) or "-"}',
                     'A/D  1 frame     J/L  10 frames     C  clap     1/2  left/right step     F  landing',
                     'R  rustle start/end     U  uncertain     Enter  save     X  clear draft     Q  quit',
                     f'Draft: {kind or "-"}   start {start}   end {end}   uncertain {uncertain}', status]
            for line, text in enumerate(lines):
                color = (115, 222, 239) if line in (0, 4) else (235, 235, 235)
                cv2.putText(canvas, text[:99], (18, frame.shape[0] + 25 + line * 28),
                            cv2.FONT_HERSHEY_SIMPLEX, .57, color, 1, cv2.LINE_AA)
            cv2.imshow(title, canvas)
            key = chr(cv2.waitKey(0) & 255).lower()
            if key in ('q', '\x1b', '\xff'):
                break
            if key in STEPS:
                i = min(len(t) - 1, max(0, i + STEPS[key]))
            elif key == 'u':
                uncertain = not uncertain
            elif key == 'x':
                kind = start = end = None
                uncertain, status = False, 'Draft cleared.'
            elif key in MARKS:
                if kind == 'rustle' and key == 'r':
                    end = i
                elif kind is None:
                    kind, start = MARKS[key], i
                else:
                    status = 'Enter to save or X to clear the current draft.'
                    continue
                status = 'Press R at the end.' if kind == 'rustle' and end is None else 'Enter to save.'
            elif key in ('\r', '\n'):
                try:
                    row = event(args.clip_id, t, kind, start, end, uncertain, args.notes)
                    add_label(path, row, t)
                except ValueError as exc:
                    status = str(exc)
                    continue
                labels.append(row)
                status = f'Saved {kind} at frame {start}.'
                kind = start = end = None
                uncertain = False
    finally:
        cv2.destroyAllWindows()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--clip-id', required=True)
    p.add_argument('--annotations', type=Path, default=ROOT / 'planning' / 'events.csv')
    p.add_argument('--video', type=Path, help='Preview a local video used in p1')
    p.add_argument('--event', choices=TYPES, help='Headless mode, requires --frame')
    p.add_argument('--frame', type=int, help='Zero-based original onset frame')
    p.add_argument('--end-frame', type=int, help='First frame after rustle')
    p.add_argument('--uncertain', action='store_true')
    p.add_argument('--notes', default='')
    args = p.parse_args(argv)
    if args.event is None and (args.frame is not None or args.end_frame is not None):
        p.error('Use --event with --frame')
    if args.event and args.video:
        p.error('Choose --video preview or --event headless mode')
    try:
        t, digest = timeline(args.clip_id)
        if args.event:
            row = event(args.clip_id, t, args.event, args.frame, args.end_frame, args.uncertain, args.notes)
            add_label(args.annotations, row, t)
        else:
            review(args, t, digest)
    except (OSError, ValueError, csv.Error) as exc:
        p.error(str(exc))


if __name__ == '__main__':
    main()
