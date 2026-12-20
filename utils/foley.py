"""Offline, label-free motion cues on original presentation timestamps."""
from dataclasses import dataclass
import numpy as np

from .manifest import LABELS

ACTIONS = tuple(LABELS)
SR = 48000


@dataclass(frozen=True)
class Settings:
    min_prob: float = .45
    max_gap_s: float = .10
    clap_close: float = .55       # shoulder widths
    clap_reopen: float = .90
    foot_down: float = .055       # image torso heights
    foot_up: float = .14
    hip_lift: float = .06
    flight_s: float = .067
    rustle_start: float = .32     # m/s, relative to hips
    rustle_full: float = 2.5
    rustle_min_s: float = .10
    rustle_turn_s: float = .20
    clap_space: str = "world"
    clap_timing: str = "minimum"
    step_timing: str = "height"
    landing_down: float | None = None

    def __post_init__(self):
        if self.clap_space not in ("image", "world") or self.clap_timing not in ("first", "minimum"):
            raise ValueError("Use world or image, and minimum or first for clap timing")
        if self.step_timing not in ("height", "side_peak"):
            raise ValueError("Use height or side_peak for step timing")
        thresholds = (v for k, v in vars(self).items()
                      if k not in ("clap_space", "clap_timing", "step_timing")
                      and not (k == "landing_down" and v is None))
        if not (all(isinstance(x, (float, int)) and not isinstance(x, bool)
                    and np.isfinite(x) and x > 0 for x in thresholds)
                and self.min_prob <= 1 and self.clap_close < self.clap_reopen
                and self.foot_down < self.foot_up and self.rustle_start < self.rustle_full
                and (self.landing_down is None or self.landing_down < self.foot_up)):
            raise ValueError("Invalid Foley thresholds")


def _blocks(t, valid, gap):
    """Half-open continuous runs. Never bridge a gap by interpolating a contact."""
    broken = np.diff(t) > gap + 1e-8
    starts = np.flatnonzero(valid & np.r_[True, ~valid[:-1] | broken])
    stops = np.flatnonzero(valid & np.r_[~valid[1:] | broken, True]) + 1
    return zip(starts, stops)


def _approach(x, t, a, i):
    j = max(a, np.searchsorted(t, t[i] - .10))
    j = min(j, i - 1)
    return max(0., (x[j] - x[i]) / (t[i] - t[j]))


def clap_gap(points, ok):
    """Mean hand displacement in shoulder widths, in 3-D metres or 2-D pixels."""
    shoulder = ok[:, 11] & ok[:, 12]
    if not shoulder.any():
        return np.full(len(ok), np.nan)
    scale = np.median(np.linalg.norm(points[shoulder, 11] - points[shoulder, 12], axis=1))
    if scale <= 1e-6:
        return np.full(len(ok), np.nan)
    # Use corresponding landmarks on both hands to avoid asymmetric finger dropouts.
    pair = ok[:, [15, 17, 19]] & ok[:, [16, 18, 20]]
    delta = points[:, [15, 17, 19]] - points[:, [16, 18, 20]]
    diff = np.where(pair[..., None], delta, 0).sum(axis=1)
    dist = np.linalg.norm(diff, axis=1) / (scale * pair.sum(axis=1).clip(min=1))
    return np.where(pair[:, 0], dist, np.nan)


def _claps(t, points, ok, cfg):
    dist = clap_gap(points, ok)
    for a, b in _blocks(t, np.isfinite(dist), cfg.max_gap_s):
        opened = None
        for i in range(a, b):
            if dist[i] >= cfg.clap_reopen:
                if opened is not None and i > opened + 1:
                    segment = dist[opened+1:i]
                    if segment.min() <= cfg.clap_close:
                        # Reopening confirms the cycle offline. Timestamp the original approach.
                        index = (np.argmax(segment <= cfg.clap_close) if cfg.clap_timing == "first"
                                 else np.argmin(segment))
                        hit = opened + 1 + index
                        yield hit, _approach(dist, t, opened, hit)
                opened = i


def _height(t, sole, scale, moving):
    """Compensate approximately linear perspective drift for a walking/running clip."""
    valid = np.isfinite(sole)
    if not valid.any():
        return sole
    x, y = t[valid], sole[valid]
    slope = 0.
    if moving and x[-1] - x[0] > 1.5:
        band = .32 * (x[-1] - x[0])
        first, last = x <= x[0]+band, x >= x[-1]-band
        slope = (np.quantile(y[last], .90) - np.quantile(y[first], .90)) / (
            x[last].mean() - x[first].mean())
    residual = sole - slope*t
    return (np.quantile(residual[valid], .90) - residual) / scale


def _side_steps(t, pixels, ok, cfg):
    """A timing proxy for lateral travel. Return None for the original height rule."""
    from scipy.signal import find_peaks
    torso = ok[:, [11, 12, 23, 24]].all(axis=1)
    if torso.sum() < 3:
        return None
    hips = pixels[:, 23:25].mean(axis=1)
    size = np.median(hips[torso, 1] - pixels[torso, 11:13, 1].mean(axis=1))
    travel = np.diff(np.quantile(hips[torso, 0], [.10, .90]))[0]
    if size < 1 or travel < 1.5 * size:
        return None
    # Only for continuous one-way passes, with a fixed camera.
    q1, q3 = np.quantile(t[torso], [.25, .75])
    direction = (np.median(hips[torso & (t >= q3), 0])
                 - np.median(hips[torso & (t <= q1), 0]))
    if abs(direction) < size:
        return None
    ankles = pixels[:, 27:29, 0]
    width = np.abs(ankles[:, 0] - ankles[:, 1]) / size
    ids = [29, 30, 31, 32]
    sole = np.max(np.where(ok[:, ids], pixels[:, ids, 1], -np.inf), axis=1)
    sole[~np.isfinite(sole)] = np.nan
    ground = _height(t, sole, size, moving=True)
    events = []
    # Smooth in seconds within each continuous run of observed ankles.
    for a, b in _blocks(t, ok[:, [27, 28]].all(1) & np.isfinite(ground), cfg.max_gap_s):
        if b-a < 3:
            continue
        smooth = np.empty(b-a)
        for i in range(a, b):
            lo = max(a, np.searchsorted(t, t[i]-.15))
            hi = min(b, np.searchsorted(t, t[i]+.15, side="right"))
            w = np.exp(-.5*((t[lo:hi]-t[i])/.05)**2)
            smooth[i-a] = np.average(width[lo:hi], weights=w)
        peaks, _ = find_peaks(smooth, height=.30, prominence=.10)
        for i in peaks + a:
            if events and t[i]-t[events[-1][0]] < .20:
                continue
            lo = max(a, np.searchsorted(t, t[i]-.08-1e-8))
            hi = min(b, np.searchsorted(t, t[i]+.08+1e-8))
            if ground[lo:hi].min() > cfg.foot_up:
                continue
            # The leading ankle is only an estimate of anatomical side.
            side = int(np.argmax(ankles[i]*np.sign(direction)))
            events.append((i, ("step_left", "step_right")[side], _approach(ground, t, a, i)))
    return events


def _feet(t, xy, ok, cfg, side_steps=None):
    torso = ok[:, [11, 12, 23, 24]].all(axis=1)
    if not torso.any():
        return
    y = xy[..., 1]
    hip = y[:, 23:25].mean(axis=1)
    scale = np.median(hip[torso] - y[torso, 11:13].mean(axis=1))
    if scale < 1e-5:
        return
    jumps = []
    for side, name in enumerate(("step_left", "step_right")):
        ids = [29+side, 31+side]
        sole = np.where(ok[:, ids].all(axis=1), y[:, ids].max(axis=1), np.nan)
        jumps.append(_height(t, sole, scale, moving=False))
        if side_steps is not None:
            continue
        h = _height(t, sole, scale, moving=True)
        for a, b in _blocks(t, np.isfinite(h), cfg.max_gap_s):
            lifted = False
            for i in range(a, b):
                if h[i] >= cfg.foot_up:
                    lifted = True
                elif lifted and h[i] <= cfg.foot_down:
                    yield i, name, _approach(h, t, a, i)
                    lifted = False

    if side_steps is not None:
        yield from side_steps
    # Lower of the two feet must leave the ground. First touchdown consumes the flight.
    h = np.minimum(*jumps)
    down = cfg.foot_down if cfg.landing_down is None else cfg.landing_down
    for a, b in _blocks(t, np.isfinite(h) & torso, cfg.max_gap_s):
        ground = flight = None
        for i in range(a, b):
            if h[i] <= down:
                if flight is not None and t[i] - t[flight] >= cfg.flight_s:
                    # The hips can start rising before either toe leaves the ground.
                    j = max(a, np.searchsorted(t, t[ground] - .25))
                    lift = (np.median(hip[j:ground+1]) - hip[flight:i].min()) / scale
                    if lift >= cfg.hip_lift:
                        yield i, "landing", _approach(h, t, flight, i)
                ground, flight = i, None
            elif h[i] >= cfg.foot_up and ground is not None and flight is None:
                flight = i


def _arm_envelope(t, xyz, ok, gate, cfg):
    speed = np.zeros(len(t))
    for side in (0, 1):
        ids = [13+side, 15+side]
        for a, b in _blocks(t, ok[:, ids].all(axis=1) & gate, cfg.max_gap_s):
            if b - a < 3:
                continue
            u = np.gradient(xyz[a:b, ids], t[a:b], axis=0)
            motion = np.linalg.norm(u, axis=2) @ [.3, .7]
            speed[a:b] = np.maximum(speed[a:b], motion)
    level = np.clip((speed - cfg.rustle_start)/(cfg.rustle_full - cfg.rustle_start), 0, 1)
    # Short release carries the noise bed through a turn, never through lost tracking.
    arms = (ok[:, 13] & ok[:, 15]) | (ok[:, 14] & ok[:, 16])
    for a, b in _blocks(t, gate & arms, cfg.max_gap_s):
        for i in range(a + 1, b):
            level[i] = max(level[i], level[i-1] * np.exp(-(t[i]-t[i-1]) / .045))
        # A brief reversal should not restart a new noise source.
        voiced = np.flatnonzero(level[a:b] > .035) + a
        for left, right in zip(voiced, voiced[1:]):
            if right-left > 1 and t[right]-t[left+1] <= cfg.rustle_turn_s:
                level[left+1:right] = np.interp(t[left+1:right], t[[left, right]], level[[left, right]])
    return level


def detect(pose, probs, cfg=Settings()):
    t = np.asarray(pose["time"], dtype=float)
    xyz, xy = pose["xyz"], pose["xy"]
    ok = pose["reliable"].astype(bool) & np.isfinite(xyz).all(2) & np.isfinite(xy).all(2)
    if (not len(t) or not np.isfinite(t).all() or abs(t[0]) > 1e-6 or (np.diff(t) <= 0).any()
            or probs.shape != (len(t), len(ACTIONS)) or not np.isfinite(probs).all()
            or np.any((probs < 0) | (probs > 1.00001))
            or not np.all(np.isclose(probs.sum(1), 1, atol=1e-5) | (probs.sum(1) == 0))):
        raise ValueError("Check timestamp order and frame probabilities")
    duration = float(pose["duration"]) if "duration" in pose else t[-1] + 1/float(pose["fps"])
    if not np.isfinite(duration) or duration <= t[-1]:
        raise ValueError("Duration must extend beyond the last frame PTS")
    label, confidence = probs.argmax(1), probs.max(1)
    gate = confidence >= cfg.min_prob
    rows = []

    def add(i, kind, gain, end=None):
        sample = int(round(t[i] * SR))
        rows.append(dict(event_type=kind, onset_frame_0based=int(i), onset_sec=sample/SR,
                         offset_sec="" if end is None else round(end*SR)/SR,
                         onset_sample=sample, action=ACTIONS[label[i]],
                         confidence=float(confidence[i]), gain=float(gain)))

    hands = xyz
    if cfg.clap_space == "image" or cfg.step_timing == "side_peak":
        if "width" not in pose or "height" not in pose:
            raise ValueError("Image cues require the original width and height")
        size = np.array([float(pose["width"]), float(pose["height"])])
        if not np.isfinite(size).all() or size.min() <= 0:
            raise ValueError("Check original image dimensions")
        pixels = xy * size
        if cfg.clap_space == "image":
            hands = pixels
    for i, speed in _claps(t, hands, ok, cfg):
        if gate[i] and label[i] == 3:
            add(i, "clap", np.clip(.32 + .055*speed, .32, .95))
    steps = (_side_steps(t, pixels, ok, cfg)
             if cfg.step_timing == "side_peak" and np.any(gate & (label <= 1)) else None)
    for i, kind, speed in _feet(t, xy, ok, cfg, steps):
        if gate[i] and label[i] in ((2,) if kind == "landing" else (0, 1)):
            add(i, kind, np.clip(.30 + .18*speed + .10*(label[i] != 0), .30, .95))

    env = _arm_envelope(t, xyz, ok, gate & (label == 4), cfg)
    for a, b in _blocks(t, env > .035, cfg.max_gap_s):
        end = t[b] if b < len(t) else duration
        end = min(end, t[b-1] + 1/float(pose["fps"])) if end-t[b-1] > cfg.max_gap_s else end
        if end-t[a] >= cfg.rustle_min_s:
            add(a, "rustle", .48*env[a:b].max(), end)
    return sorted(rows, key=lambda row: row["onset_sample"]), env, duration
