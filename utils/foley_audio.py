"""Reproducible Foley synthesis or local WAV playback. No input microphone track."""
from math import gcd

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, resample_poly, sosfilt

from .foley import SR


def _unit(x):
    return x / max(1e-12, np.abs(x).max())


def _read(path):
    rate, audio = wavfile.read(path)
    # Convert uint8 silence to zero and average channels before normalizing.
    x = audio.astype(float) - (128 if audio.dtype == np.uint8 else 0)
    if x.ndim == 2:
        x = x.mean(axis=1)
    if not len(x) or not np.isfinite(x).all() or not x.any():
        raise ValueError(f"Empty or invalid audio: {path}")
    if rate != SR:
        factor = gcd(rate, SR)
        x = resample_poly(x, SR // factor, rate // factor)
    x = _unit(x)
    return x[np.flatnonzero(np.abs(x) >= .02)[0]:]


def _noise(rng, n, low, high):
    filt = butter(2, [low, high], btype="band", fs=SR, output="sos")
    return _unit(sosfilt(filt, rng.normal(size=n)))


def _impact(kind, rng):
    t = np.arange(int(SR * .32)) / SR
    if kind == "clap":
        # Several short, partially overlapping impulses and a room-like decay.
        x = _noise(rng, len(t), 900, 10500) * np.exp(-t/.035)
        for delay, gain in ((0, 1), (.004, .8), (.009, .5)):
            u = t - delay
            x += gain * _noise(rng, len(t), 1600, 13000) * (u >= 0) * np.exp(-u/.006)
        x += .24 * np.cos(2*np.pi*1130*t) * np.exp(-t/.008)
    else:
        hz, decay = {"walking": (105, .045), "running": (126, .033),
                     "landing": (68, .062)}[kind]
        hz *= rng.uniform(.955, 1.045)
        x = .68 * np.cos(2*np.pi*hz*t) * np.exp(-t/decay)
        x += _noise(rng, len(t), 240, 2300) * np.exp(-t/.019)
        x += .38 * _noise(rng, len(t), 1800, 6000) * np.exp(-abs(t-.044)/.016)
    x = _unit(x)
    x[0] = max(.20, abs(x[0]))  # known transient at sample zero for timing checks
    return x


def _loop(x, n):
    """Crossfade a short cloth recording at each wrap."""
    if len(x) >= n:
        return x[:n].copy()
    fade = min(int(.02*SR), len(x)//4)
    if fade < 2:
        raise ValueError("Rustle sample too short")
    out = np.zeros(n)
    position = 0
    while position < n:
        size = min(n - position, len(x))
        k = min(size, fade) if position else 0
        ramp = np.arange(k) / fade
        out[position:position+k] *= 1-ramp
        out[position:position+k] += x[:k]*ramp
        out[position+k:position+size] = x[k:size]
        position += len(x) - fade
    return out


def render(events, t, env, duration, samples=None, seed=42):
    """Return PCM16 and sound-source metadata. Intervals use exclusive offsets."""
    rng = np.random.default_rng(seed)
    mix = np.zeros(round(duration*SR))
    bank, sources = {}, {}
    if samples is not None and not samples.is_dir():
        raise FileNotFoundError(samples)
    for row in events:
        name = row["event_type"]
        kind = row["action"].lower() if name.startswith("step") else name
        path = samples / f"{kind}.wav" if samples is not None else None
        if kind not in bank:
            bank[kind] = _read(path) if path and path.is_file() else None
            sources[kind] = path.name if bank[kind] is not None else "procedural"
        start, x = row["onset_sample"], bank[kind]
        if kind == "rustle":
            end = round(row["offset_sec"]*SR)
            n = end-start
            x = _noise(rng, n, 650, 8500) if x is None else _loop(x, n)
            # One continuous layer, shaped by a speed curve and short edge fades.
            x *= np.interp(np.arange(start, end)/SR, t, env) * .48
            k = min(n//2, int(.012*SR))
            if k:
                x[:k] *= np.linspace(0, 1, k)
                x[-k:] *= np.linspace(1, 0, k)
        else:
            x = (_impact(kind, rng) if x is None else x) * row["gain"]
        stop = min(start + len(x), len(mix))
        mix[start:stop] += x[:stop-start]
    # Only attenuate on overload, preserving speed-dependent level across quiet clips.
    scale = .95 / max(.95, np.abs(mix).max())
    return np.rint(mix * scale * 32767).astype(np.int16), dict(sources=sources,
                                                              mix_gain=scale, seed=seed)
