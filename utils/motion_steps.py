"""Exploratory lower-frame optical flow for the two cropped gait retakes only.
No microphone, activity label or hand-authored cue times are used. Cues are
motion proxies. A local maximum followed by slowing may indicate a foot plant.
"""
from pathlib import Path
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from utils.foley_audio import render, SR


def motion_scores(video):
    stream = cv2.VideoCapture(str(video))
    prev, values = None, [0.]
    try:
        while True:
            ok, image = stream.read()
            if not ok:
                break
            small = cv2.resize(image, (380, 267), interpolation=cv2.INTER_AREA)
            now = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)[135:258, 75:]
            if prev is not None:
                uv = cv2.calcOpticalFlowFarneback(prev, now, None, .5, 3, 21, 3, 5, 1.2, 0)
                values.append(float(np.percentile(uv[:, :, 1], 96)))
            prev = now
    finally:
        stream.release()
    return np.array(values)


def estimate(scores):
    z = gaussian_filter1d(scores, .75)
    peaks = find_peaks(z, distance=7, prominence=1.20, height=2.7)[0]
    # The final reach toward the camera is excluded from this gait-only preview.
    peaks = [int(p) for p in peaks if p < len(z)-30 and z[p] < 12]
    interval = np.median(np.diff(peaks)) if len(peaks)>1 else 30
    voice = "Running" if interval < 13 else "Walking"
    cues = []
    for p in peaks:
        end = min(p + 4, len(z) - 1)
        stop = next((j for j in range(p+1, end+1) if z[j] < .65*z[p]), end)
        if not cues or stop - cues[-1][0] >= (6 if voice == 'Running' else 11):
            cues.append((stop, float(np.clip(.27 + z[p]*.062, .34, .83))))
    return voice, cues


def motion_audio(scores, time, duration):
    if len(scores)!=len(time):
        raise ValueError('Unexpected number of frames in the cropped retake.')
    voice, cues = estimate(scores)
    rows = [dict(event_type='step', onset_frame_0based=k, onset_sec=float(time[k]),
                 onset_sample=round(float(time[k])*SR), offset_sec='', action=voice,
                 gain=gain, mode='optical_flow') for k,gain in cues]
    pcm, _ = render(rows, time, np.zeros(len(time)), duration)
    return pcm, rows

