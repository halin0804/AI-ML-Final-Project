"""p1_2. Keep the original timeline for Foley and make 30 Hz classification features."""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np

from utils.pose_features import build_features
from utils.manifest import safe_id
from utils.pose_io import (PROCESSED_DIR, RAW_KEYPOINT_DIR, add_selection,
                           ready_rows, save_npz)


def process(source: Path, output: Path):
    if source.resolve() == output.resolve():
        raise ValueError('Keep the raw NPZ in a separate directory.')
    with np.load(source, allow_pickle=False) as z:
        required = {'time', 'world', 'image_xy', 'width', 'height'}
        if not required.issubset(z.files):
            raise ValueError(f'{source} is missing {sorted(required.difference(z.files))}. '
                             'Use p1 with the source video to preserve original timing.')
        if 'clip_id' in z and str(z['clip_id']) != source.stem:
            raise ValueError(f'clip_id differs from raw filename: {source.name}')
        time = z['time'].astype('f8')
        if len(time) < 2:
            raise ValueError(f'Need at least two frames: {source.name}')
        duration = float(z['duration']) if 'duration' in z else time[-1] + np.median(np.diff(time))
        fps = float(z['fps']) if 'fps' in z else len(time) / duration
        features = build_features(time, z['world'], z['image_xy'],
                                  int(z['width']), int(z['height']), duration)
        keep = ('pts', 'time_base', 'pts_inferred', 'width', 'height', 'video_sha256',
                'detected', 'model_complexity', 'smooth_landmarks', 'mediapipe_version', 'axes')
        meta = {k: z[k] for k in keep if k in z}
    save_npz(output, **features, **meta, clip_id=source.stem, frame=np.arange(len(time)),
             duration=duration, fps=fps, time=time)
    valid = np.isfinite(features['features_xyz']).all(axis=1)
    print(f'{source.name}: {len(time)} original frames, {valid.sum()}/{len(valid)} '
          f'usable 30 Hz frames, {features["estimated"].sum()} interpolated joint samples')
    if len(valid) < 30 or not np.lib.stride_tricks.sliding_window_view(valid, 30).all(1).any():
        print('WARNING: no usable one-second window. Review framing, visibility and PTS.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_selection(parser)
    parser.add_argument('--raw-dir', type=Path, default=RAW_KEYPOINT_DIR)
    parser.add_argument('--out-dir', type=Path, default=PROCESSED_DIR)
    args = parser.parse_args()
    ids = ([safe_id(args.clip_id)] if args.clip_id else
           [r['clip_id'] for r in ready_rows(args.manifest, args.split)])
    for clip_id in ids:
        process(args.raw_dir / f'{clip_id}.npz', args.out_dir / f'{clip_id}.npz')


if __name__ == '__main__':
    main()
