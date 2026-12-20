"""Optional offline inspection of a raw clip's mic. Never supplies labels or predictions."""
import argparse
import csv
from fractions import Fraction
import json
from pathlib import Path
import subprocess

import numpy as np

from scripts.p1_create_raw_keypoints import probe


def sample_clock(stream, frames):
    """Reject gaps instead of silently collapsing them in a raw PCM pipe."""
    rate, channels = int(stream['sample_rate']), int(stream['channels'])
    tick = Fraction(stream['time_base'])
    if not frames or rate <= 0 or tick <= 0 or channels <= 0:
        raise ValueError('Invalid audio clock or empty track.')
    try:
        pts = np.array([int(f['pts']) for f in frames], dtype=np.int64)
        sizes = np.array([int(f['nb_samples']) for f in frames])
    except (KeyError, ValueError, TypeError) as exc:
        raise ValueError('Missing audio timestamps or sample counts.') from exc
    elapsed = (pts - pts[0]) * float(tick)
    expected = np.r_[0, sizes[:-1].cumsum()] / rate
    tolerance = float(tick) if tick * rate > 1 else 0.0
    if (np.any(sizes <= 0) or np.any(np.diff(pts) <= 0)
            or np.max(abs(elapsed - expected)) > tolerance + 1e-9
            or any(f['channels'] != channels for f in frames)):
        raise ValueError('Discontinuous audio PTS or channels. Cannot compare this clip.')
    return rate, channels, int(pts[0]) * tick, int(sizes.sum())


def microphone(path):
    meta = json.loads(subprocess.check_output([
        'ffprobe', '-v', 'error', '-select_streams', 'a:0', '-show_entries',
        'stream=time_base,sample_rate,channels:frame=pts,nb_samples,channels',
        '-of', 'json', str(path.resolve())]))
    if not meta.get('streams'):
        raise ValueError('No audio stream. Choose an unmuted original recording.')
    rate, channels, start, count = sample_clock(meta['streams'][0], meta.get('frames'))
    raw = subprocess.check_output([
        'ffmpeg', '-nostdin', '-v', 'error', '-xerror', '-copyts', '-i', str(path.resolve()),
        '-map', '0:a:0', '-f', 'f32le', '-'])
    if len(raw) != 4 * channels * count:
        raise ValueError('Audio decode length differs from probe. Timing unreliable.')
    samples = np.frombuffer(raw, '<f4').reshape(count, channels)
    return np.abs(samples).max(axis=1), rate, start


def detect(samples, rate, start):
    """First sharp rise in each burst. Fixed review heuristic, no model inputs."""
    width = max(1, round(.002 * rate))
    blocks = np.pad(samples, (0, -len(samples) % width)).reshape(-1, width)
    rms = np.sqrt(np.mean(blocks**2, axis=1))
    t = start + np.arange(len(rms)) * width / rate
    past = np.lib.stride_tricks.sliding_window_view(
        np.pad(rms, (30, 0), mode='edge'), 31)[:, :-1]
    threshold = np.maximum(max(.001, .025 * rms.max()), 4 * np.median(past, axis=1))
    above = rms > threshold
    hits = []
    for i in np.flatnonzero(above & ~np.r_[False, above[:-1]]):
        k = int(np.argmax(blocks[i] > threshold[i]))
        onset = t[i] + k / rate
        if not hits or onset - hits[-1] >= .100:
            hits.append(onset)
    return t, rms, hits


def check(path, out, events=None):
    video = probe(path)
    first = int(video['pts'][0]) * Fraction(video['time_base'])
    samples, rate, audio_start = microphone(path)
    offset = float(audio_start - first)
    if offset >= video['duration'] or offset + len(samples) / rate <= 0:
        raise ValueError('No overlapping microphone and video times.')
    t, rms, hits = detect(samples, rate, offset)
    hits = [h for h in hits if 0 <= h < video['duration']]
    scheduled = []
    if events:
        with events.open(newline='', encoding='utf-8-sig') as file:
            scheduled = [(float(r['onset_sec']), r['event_type'])
                         for r in csv.DictReader(file) if r['event_type'] != 'rustle']
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'mic_candidates.csv').open('w', newline='') as file:
        w = csv.writer(file)
        w.writerow(['mic_sec', 'nearest_frame_0based', 'frame_sec', 'nearest_event',
                    'scheduled_sec', 'scheduled_minus_mic_ms'])
        for h in hits:
            frame = int(np.argmin(abs(video['time'] - h)))
            match = ['', '', '']
            if scheduled:
                sec, kind = min(scheduled, key=lambda e: abs(e[0] - h))
                match = [kind, sec, round(1000 * (sec - h), 2)]
            w.writerow([round(h, 6), frame, round(video['time'][frame], 6), *match])
    info = dict(video_first_pts_sec=float(first), audio_first_pts_sec=float(audio_start),
                audio_minus_video_start_sec=offset, sample_rate=rate, candidates=len(hits),
                note='Review only. Nearest scheduled event can repeat or be unrelated.')
    (out / 'mic_check.json').write_text(json.dumps(info, indent=2) + '\n')
    from matplotlib.figure import Figure
    fig = Figure(figsize=(10, 3), layout='constrained')
    ax = fig.subplots()
    ax.plot(t, rms, color='#476680', lw=1, label='Mic RMS')
    ax.vlines(hits, 0, 1, transform=ax.get_xaxis_transform(), color='#cc4f24',
              lw=1, label='Candidate')
    if scheduled:
        ax.vlines([s for s, _ in scheduled], 0, 1, transform=ax.get_xaxis_transform(),
                  color='#129073', ls='--', label='Scheduled')
    ax.set(xlim=(0, video['duration']), xlabel='Seconds from first video frame',
           ylabel='Amplitude', title='Microphone review only')
    ax.legend()
    fig.savefig(out / 'mic_timeline.png', dpi=140)
    return info


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--events', type=Path)
    args = parser.parse_args()
    try:
        print(check(args.path, args.out, args.events))
    except (ValueError, OSError, subprocess.CalledProcessError, KeyError) as exc:
        parser.error(str(exc))
