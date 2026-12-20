"""p1. Extract local video poses while preserving every decoded presentation time."""
from __future__ import annotations

import argparse
from fractions import Fraction
import json
from pathlib import Path
import subprocess

import numpy as np

from utils.manifest import safe_id, sha256
from utils.pose_io import (RAW_KEYPOINT_DIR, RAW_VIDEO_DIR, add_selection,
                           ready_rows, save_npz)


def probe(video: Path) -> dict:
    """Decode frame metadata in presentation order, including VFR clips."""
    entries = ('stream=width,height,time_base,color_transfer,avg_frame_rate:'
               'frame=pts,best_effort_timestamp,duration_time,pkt_duration_time')
    info = json.loads(subprocess.check_output([
        'ffprobe', '-v', 'error', '-select_streams', 'v:0',
        '-show_entries', entries, '-of', 'json', str(video.resolve())
    ]))
    if not info.get('streams') or not info.get('frames'):
        raise ValueError(f'No video frames: {video}')
    s, frames = info['streams'][0], info['frames']
    base = Fraction(s['time_base'])
    try:
        pts = np.array([int(f.get('pts', f.get('best_effort_timestamp'))) for f in frames],
                       dtype=np.int64)
    except (TypeError, ValueError) as exc:
        raise ValueError('Missing frame timestamp. Re-export or recapture this clip.') from exc
    time = (pts - pts[0]) * float(base)
    if len(time) < 2 or np.any(np.diff(time) <= 0):
        raise ValueError('Need at least two video frames with strictly increasing PTS.')
    last = frames[-1]
    tail = float(last.get('duration_time') or last.get('pkt_duration_time') or 0)
    duration = time[-1] + (tail if tail > 0 else np.median(np.diff(time)))
    return dict(pts=pts, time_base=str(base), time=time, duration=duration,
                pts_inferred=np.array(['pts' not in f for f in frames]),
                frame=np.arange(len(pts)), fps=len(time) / duration,
                source_width=s['width'], source_height=s['height'],
                transfer=s.get('color_transfer', 'unknown'))


def rgb_frames(video: Path, transfer: str):
    """Let FFmpeg rotate and resize, then stream self-describing RGB frames."""
    filters = ["scale='min(iw,1280)':'min(ih,1280)':"
               "force_original_aspect_ratio=decrease:force_divisible_by=2"]
    if transfer in ('arib-std-b67', 'smpte2084'):
        filters += ['zscale=t=linear:npl=100', 'format=gbrpf32le', 'zscale=p=bt709',
                    'tonemap=tonemap=hable:desat=0', 'zscale=t=bt709:m=bt709:r=tv']
    filters += ['format=rgb24']
    command = ['ffmpeg', '-nostdin', '-v', 'error', '-xerror', '-i', str(video.resolve()),
               '-map', '0:v:0', '-an', '-vf', ','.join(filters),
               '-fps_mode', 'passthrough', '-c:v', 'ppm', '-f', 'image2pipe', '-']
    with subprocess.Popen(command, stdout=subprocess.PIPE) as proc:
        try:
            stream = proc.stdout
            while magic := stream.readline():
                if magic.strip() != b'P6':
                    raise ValueError('Unexpected FFmpeg frame format')
                width, height = map(int, stream.readline().split())
                if stream.readline().strip() != b'255':
                    raise ValueError('Expected 8-bit RGB')
                rgb = stream.read(height * width * 3)
                if len(rgb) != height * width * 3:
                    raise ValueError('Truncated frame')
                yield np.frombuffer(rgb, np.uint8).reshape(height, width, 3)
            if proc.wait():
                raise subprocess.CalledProcessError(proc.returncode, command)
        finally:
            if proc.poll() is None:
                proc.kill()


def create_pose(complexity: int, smooth: bool, allow_model_download: bool):
    import mediapipe as mp
    if not hasattr(mp, 'solutions'):
        raise RuntimeError('Install mediapipe==0.10.21 for the course Pose API.')
    heavy = Path(mp.__file__).parent / 'modules/pose_landmark/pose_landmark_heavy.tflite'
    if complexity == 2 and not heavy.is_file() and not allow_model_download:
        raise FileNotFoundError('Heavy model missing. Use bundled --complexity 1, or '
                                'opt into the MediaPipe download via --allow-model-download.')
    return mp.solutions.pose.Pose(
        static_image_mode=False, model_complexity=complexity,
        smooth_landmarks=smooth, enable_segmentation=False,
        min_detection_confidence=0.5, min_tracking_confidence=0.5
    )


def extract_3d_keypoints(video: Path, output: Path, complexity=1, smooth=True,
                         allow_model_download=False):
    import mediapipe as mp
    if not video.is_file():
        raise FileNotFoundError(video)
    if video.resolve() == output.resolve():
        raise ValueError('Input and output paths must differ.')
    meta = probe(video)
    n = len(meta['time'])
    world = np.full((n, 33, 4), np.nan, np.float32)
    image = np.full((n, 33, 3), np.nan, np.float32)
    presence = np.full((n, 33), np.nan, np.float32)
    count = 0
    # A new tracker per recording avoids carrying state across cuts or splits.
    with create_pose(complexity, smooth, allow_model_download) as pose:
        for i, rgb in enumerate(rgb_frames(video, meta['transfer'])):
            if i >= n:
                raise ValueError('Decoded more frames than ffprobe reported.')
            if i == 0:
                height, width = rgb.shape[:2]
            elif rgb.shape[:2] != (height, width):
                raise ValueError('Resolution changed during the clip.')
            count += 1
            result = pose.process(rgb)
            if not (result.pose_world_landmarks and result.pose_landmarks):
                continue  # Keep the NaN row and original presentation time.
            landmarks = result.pose_landmarks.landmark
            world[i] = [(p.x, -p.y, p.z, p.visibility)
                        for p in result.pose_world_landmarks.landmark]
            image[i] = [(p.x, p.y, p.z) for p in landmarks]
            presence[i] = [p.presence if p.HasField('presence') else np.nan for p in landmarks]
    if count != n:
        raise ValueError(f'Frame mismatch: decoded {count}, expected {n}.')
    frame, joint = np.nonzero(np.isfinite(world[:, :, 0]))
    # Keep the six-column course format alongside the dense, timestamped arrays.
    rows = np.column_stack([frame, joint, world[frame, joint]])
    detected = np.isfinite(world[:, :, :3]).all(axis=(1, 2))
    digest = sha256(video)
    save_npz(output, **meta, world=world, image_xy=image[:, :, :2], image_xyz=image,
             data=rows, presence=presence, width=width, height=height, detected=detected,
             clip_id=output.stem, video_sha256=digest, model_complexity=complexity,
             smooth_landmarks=smooth, mediapipe_version=mp.__version__,
             axes='world: pelvis-relative xyz in m, +y up. image_xy: normalized, +y down.')
    print(f'{output.name}: {detected.sum()}/{n} poses, {meta["duration"]:.3f} s, '
          f'{meta["fps"]:.2f} mean fps, {width} x {height}')
    if not detected.any():
        print('WARNING: no person detected. Raw timing saved for troubleshooting.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_selection(parser)
    parser.add_argument('video', type=Path, nargs='?', help='Local development clip')
    parser.add_argument('--video-dir', type=Path, default=RAW_VIDEO_DIR)
    parser.add_argument('--out-dir', type=Path, default=RAW_KEYPOINT_DIR)
    parser.add_argument('--complexity', type=int, choices=(1, 2), default=1)
    parser.add_argument('--no-smoothing', action='store_true')
    parser.add_argument('--allow-model-download', action='store_true')
    args = parser.parse_args()
    if args.video:
        jobs = [(safe_id(args.clip_id or args.video.stem), args.video)]
    elif args.clip_id:
        parser.error('Supply the pilot video path when using --clip-id.')
    else:
        jobs = []
        for row in ready_rows(args.manifest, args.split):
            relative = Path(row['local_filename'])
            video = (args.video_dir / relative).resolve()
            if relative.is_absolute() or not video.is_relative_to(args.video_dir.resolve()):
                raise ValueError(f'Expected a relative path within {args.video_dir}: {relative}')
            if not video.is_file():
                raise FileNotFoundError(video)
            jobs.append((row['clip_id'], video))
    for clip_id, video in jobs:
        extract_3d_keypoints(video, args.out_dir / f'{clip_id}.npz', args.complexity,
                             not args.no_smoothing, args.allow_model_download)


if __name__ == '__main__':
    main()
