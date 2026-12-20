"""Kinematic features. Contact diagnostics stay on the source PTS axis."""
from __future__ import annotations

import json
import numpy as np

RATE = 30
MAX_SPAN = .120  # upper bound on the elapsed time BETWEEN two observed endpoints
MIN_VISIBILITY = .5
ANGLES = [(11, 13, 15), (12, 14, 16), (13, 11, 23), (14, 12, 24),
          (11, 23, 25), (12, 24, 26), (23, 25, 27), (24, 26, 28)]
BONES = [(11, 13), (12, 14), (13, 15), (14, 16),
         (23, 25), (24, 26), (25, 27), (26, 28)]
FEET = [29, 30, 31, 32]


def norm(x):
    return np.linalg.norm(x, axis=-1)


def repair(time, world, xy):
    """Keep finite low-visibility predictions for XYZ only, never flag them as observed."""
    xyz = world[:, :, :3].astype(np.float64, copy=True)
    xy = xy.astype(np.float64, copy=True)
    reliable = (np.isfinite(xyz).all(axis=-1) & (world[:, :, 3] >= MIN_VISIBILITY)
                & ((xy >= 0) & (xy <= 1)).all(axis=-1))
    estimated = np.zeros_like(reliable)
    for j in range(33):
        observed = np.flatnonzero(reliable[:, j])
        for k in np.flatnonzero(np.diff(observed) > 1):
            left, right = observed[k:k + 2]
            span = time[right] - time[left]
            if span > MAX_SPAN:
                continue
            gap = slice(left + 1, right)
            alpha = (time[gap, None] - time[left]) / span
            for arr in (xyz, xy):
                arr[gap, j] = (1 - alpha) * arr[left, j] + alpha * arr[right, j]
            estimated[gap, j] = True
    return xyz, xy, reliable, estimated


def resample(time, duration, values, observed):
    """Map to a common 30 Hz grid, preserving real gaps and exact observations."""
    grid = np.arange(max(1, round(duration * RATE))) / RATE
    hi = np.searchsorted(time, grid).clip(0, len(time) - 1)
    lo = np.maximum(hi - 1, 0)
    hi = np.where(abs(grid - time[lo]) < 1e-8, lo, hi)
    lo = np.where((abs(grid - time[hi]) < 1e-8) | (grid > time[-1]), hi, lo)
    span = time[hi] - time[lo]
    alpha = np.divide(grid - time[lo], span, out=np.zeros_like(grid), where=span > 0)
    # A final frame is displayed until its end PTS, up to the gap limit.
    support = (span <= MAX_SPAN) & (grid - time[-1] <= MAX_SPAN)
    interp = []
    for x in values:
        a = alpha.reshape((-1,) + (1,) * (x.ndim - 1))
        y = (1 - a) * x[lo] + a * x[hi]
        y[~support] = np.nan
        interp.append(y)
    ok = observed[lo] & observed[hi] & support[:, None]
    return grid, interp, ok


def derivative(x):
    """Central difference with one-sided edges. Never differentiate across NaN."""
    if len(x) < 2:
        return np.full_like(x, np.nan)
    delta = np.diff(x, axis=0) * RATE
    left, right = np.concatenate([delta[:1], delta]), np.concatenate([delta, delta[-1:]])
    return np.where(np.isfinite(left) & np.isfinite(right), .5 * (left + right),
                    np.where(np.isfinite(left), left, right))


def angles(xyz, valid):
    a, b, c = np.array(ANGLES).T
    u, v = xyz[:, a] - xyz[:, b], xyz[:, c] - xyz[:, b]
    den = norm(u) * norm(v)
    ok = (den > 1e-8) & valid[:, a] & valid[:, b] & valid[:, c]
    cos = np.divide((u * v).sum(-1), den, out=np.full_like(den, np.nan), where=ok)
    return np.arccos(np.clip(cos, -1., 1.))


def median_scale(x, valid):
    use = x[valid & np.isfinite(x) & (x > 1e-6)]
    return np.median(use) if use.size else np.nan


def contact_channels(xyz, xy, valid, width, height):
    """Original frame cues. No per-frame ground correction or audio label use."""
    scale = median_scale(norm(xyz[:, 11] - xyz[:, 12]), valid[:, 11] & valid[:, 12])
    pair = valid[:, [15, 17, 19]] & valid[:, [16, 18, 20]]
    delta = xyz[:, [15, 17, 19]] - xyz[:, [16, 18, 20]]
    avg = np.where(pair[:, :, None], delta, 0).sum(axis=1) / pair.sum(axis=1).clip(1)[:, None]
    hands = np.where(pair.any(axis=1), norm(avg) / scale, np.nan)
    pixels = xy * np.array([width, height])
    torso = pixels[:, 11:13].mean(1) - pixels[:, 23:25].mean(1)
    torso_px = median_scale(norm(torso), valid[:, [11, 12, 23, 24]].all(axis=1))
    y = np.where(valid[:, FEET], pixels[:, FEET, 1], np.nan)
    floor = np.nanquantile(y, .95) if np.isfinite(y).any() else np.nan
    heights = (floor - y) / torso_px
    return hands, heights, scale, torso_px, floor


def pre_contact_speed(time, cues, max_lookback=.10):
    """Positive = closing or descending. Never span an unobserved point."""
    speeds = np.full_like(cues, np.nan)
    for i in range(1, len(time)):
        j = np.searchsorted(time, time[i] - max_lookback - 1e-8)
        if j < i:
            valid = np.isfinite(cues[j:i + 1]).all(axis=0)
            speeds[i, valid] = (cues[j, valid] - cues[i, valid]) / (time[i] - time[j])
    return speeds


def period_diagnostic(signal):
    """First strong autocorrelation peak within ~0.2–1.5 s. Exploratory only."""
    # Only the longest uninterrupted segment is used. No cross-gap comparison.
    edges = np.flatnonzero(np.diff(np.r_[False, np.isfinite(signal), False]))
    if len(edges) < 2:
        return np.nan, np.nan
    start, end = max(zip(edges[::2], edges[1::2]), key=lambda pair: pair[1] - pair[0])
    x = signal[start:end]
    max_lag = min(45, len(x) // 2)
    if max_lag < 6 or np.std(x) < 1e-6:
        return np.nan, np.nan
    corr = {}
    for lag in range(5, max_lag + 2):
        a, b = x[:-lag], x[lag:]
        a, b = a - a.mean(), b - b.mean()
        corr[lag] = np.dot(a, b) / max(1e-12, norm(a) * norm(b))
    for lag in range(6, max_lag + 1):
        if corr[lag] >= .5 and corr[lag - 1] < corr[lag] >= corr[lag + 1]:
            return lag / RATE, corr[lag]
    return np.nan, np.nan


def feature_blocks(xyz, visibility, ok, hands, heights):
    """Blocks in deterministic column order, all on the same classification grid."""
    v = derivative(xyz)
    theta = angles(xyz, ok)
    a, b = np.array(BONES).T
    bone = xyz[:, b] - xyz[:, a]
    unit = bone / np.maximum(norm(bone)[..., None], 1e-8)
    unit[~(ok[:, a] & ok[:, b])] = np.nan
    left = [15, 27, 25, 13, 31]
    right = [16, 28, 26, 14, 32]
    d = np.where(ok[:, left] & ok[:, right], norm(xyz[:, left] - xyz[:, right]), np.nan)
    distances = np.column_stack([hands, d])
    return dict(xyz=xyz, velocity=v, acceleration=derivative(v), speed=norm(v),
                angle=theta, angular_velocity=derivative(theta), distance=distances,
                closing=-derivative(distances), foot_height=heights,
                foot_descent=-derivative(heights), visibility=visibility,
                observed=ok, bone_direction=unit)


def horizontal_travel(x, scale, rate=RATE):
    """Absolute horizontal hip speed in projected torso lengths/s over a 200 ms span."""
    k = np.arange(len(x))
    lo, hi = np.maximum(k-3, 0), np.minimum(k+3, len(x)-1)
    bad = np.r_[0, np.cumsum(~np.isfinite(x))]
    valid = (hi > lo) & ((bad[hi+1]-bad[lo]) == 0) & np.isfinite(scale) & (scale > 1.e-6)
    v = np.full(len(x), np.nan)
    v[valid] = (abs(x[hi[valid]]-x[lo[valid]]) * rate /
                ((hi[valid]-lo[valid]) * scale))
    return v


def build_features(time, world, xy, width, height, duration):
    time = np.asarray(time, dtype=np.float64)
    if (time.ndim != 1 or len(time) < 2 or time[0] != 0 or not np.isfinite(time).all()
            or np.any(np.diff(time) <= 0) or not np.isfinite(duration) or duration <= time[-1]):
        raise ValueError('Need strictly increasing finite time from zero and a valid duration.')
    if world.shape != (len(time), 33, 4) or xy.shape != (len(time), 33, 2):
        raise ValueError('Expected world (T,33,4) and image_xy (T,33,2).')
    if min(width, height) <= 0:
        raise ValueError('Invalid image dimensions.')
    xyz, xy, reliable, estimated = repair(time, world, xy)
    visibility = world[:, :, 3]
    hands, heights, scale, torso, floor = contact_channels(xyz, xy, reliable, width, height)
    approach = pre_contact_speed(time, np.column_stack([hands, heights]))
    grid, (p, vis, d, h), ok = resample(time, duration, [xyz, visibility, hands, heights], reliable)
    hip_x = np.where((reliable | estimated)[:, 23:25].all(1),
                     xy[:, 23:25, 0].mean(1) * width, np.nan)
    _, (hip_grid,), _ = resample(time, duration, [hip_x], reliable)
    travel = horizontal_travel(hip_grid, torso)
    blocks = feature_blocks(p, vis, ok, d, h)
    # Never fill XYZ holes in the model input. Keep a shared mask across
    # feature sets. Missing distances use -1 so they don't mimic contact.
    flat, slices, offset = [], {}, 0
    for name, value in blocks.items():
        x = value.reshape(len(grid), -1)
        if name != 'xyz':
            x = np.where(np.isfinite(x), x, -1. if name == 'distance' else 0.)
        flat.append(x)
        slices[name] = [offset, offset + x.shape[1]]
        offset += x.shape[1]
    full = np.column_stack(flat).astype(np.float32)
    hand_col = slices['distance'][0]
    ankle_y = np.where(ok[:, 27] & ok[:, 28], p[:, 27, 1] - p[:, 28, 1], np.nan)
    wrist_speed = np.where(ok[:, 15] & ok[:, 16], blocks['speed'][:, 15:17].mean(1), np.nan)
    periods = np.array([period_diagnostic(x) for x in (d, ankle_y, wrist_speed)])
    return dict(xyz=xyz.astype('f4'), xy=xy.astype('f4'), visibility=visibility,
                reliable=reliable, estimated=estimated, hand_distance=hands,
                foot_height=heights, pre_contact_speed=approach,
                shoulder_width_m=scale, torso_px=torso, floor_y_px=floor,
                period_sec=periods[:, 0], period_corr=periods[:, 1],
                grid=grid, feature_slices=json.dumps(slices),
                features_xyz=full[:, :99], features_velocity=full[:, :198],
                features_hands=np.column_stack([full[:, :99], full[:, hand_col]]),
                grid_travel=travel,
                features_travel=np.column_stack([full[:, :99], np.nan_to_num(travel)]).astype('f4'),
                features_full=full, grid_angle=blocks['angle'], grid_rate=RATE,
                min_visibility=MIN_VISIBILITY, max_span=MAX_SPAN)
