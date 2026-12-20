"""Causal, pose-only onset forecasts. The online API consumes one raw p1 frame at a time."""
from collections import deque

import numpy as np
import torch
from torch import nn

KINDS = ('clap', 'step', 'landing')
LAGS = np.arange(-5, 1, dtype=np.float64) * .04  # 200 ms of observed history
HORIZON = .100
TOL = .040
COOLDOWN = .200
MAX_GAP = .085
JOINTS = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32]
TRIPLES = np.array([(11,13,15), (12,14,16), (13,11,23), (14,12,24),
                    (11,23,25), (12,24,26), (23,25,27), (24,26,28)])
# 16 XYZ joints plus 9 image-based geometry cues. Each comparison adds a feature family.
WIDTHS = {'position': 57, 'velocity': 114, 'acceleration': 171, 'angle': 179, 'angular': 187}


def frame_values(world, image_xy, size):
    """Current observations only. The hip origin in world space loses global jump motion."""
    xyz = np.asarray(world, dtype=float)[:, :3].copy()
    xy = np.asarray(image_xy, dtype=float) * size
    if xyz.shape != (33,3) or xy.shape != (33,2):
        raise ValueError('Expected 33 pose landmarks')
    good = (np.isfinite(xyz).all(1) & np.isfinite(xy).all(1)
            & (np.asarray(world)[:, 3] >= .5) & (xy >= 0).all(1) & (xy <= size).all(1))
    if not good[[11,12,23,24]].all():
        return None
    xyz[~good] = np.nan
    xy[~good] = np.nan
    hips, shoulders = xy[23:25].mean(0), xy[11:13].mean(0)
    length = np.linalg.norm(hips-shoulders)
    if length < 1:
        return None
    # 2-D distances in torso lengths. Retain absolute vertical positions as image fractions.
    norm = (xy-hips)/length
    geometry = np.array([
        np.linalg.norm(norm[15]-norm[16]), abs(norm[15,0]-norm[16,0]),
        abs(norm[27,0]-norm[28,0]), abs(norm[25,0]-norm[26,0]),
        norm[27,1], norm[28,1], hips[1]/size[1],
        max(xy[29,1], xy[31,1])/size[1] if good[[29,31]].all() else np.nan,
        max(xy[30,1], xy[32,1])/size[1] if good[[30,32]].all() else np.nan])
    a, b, c = TRIPLES.T
    u, v = xyz[a]-xyz[b], xyz[c]-xyz[b]
    cos = (u*v).sum(1) / np.maximum(1e-8, np.linalg.norm(u,axis=1)*np.linalg.norm(v,axis=1))
    return np.concatenate([xyz[JOINTS].reshape(-1), geometry, np.arccos(np.clip(cos,-1,1))])


class History:
    """Resample only the already received prefix. Reset after tracking loss or a PTS gap."""
    def __init__(self, width, height):
        self.size = np.array([width,height], dtype=float)
        if self.size.shape != (2,) or not np.isfinite(self.size).all() or min(self.size) <= 0:
            raise ValueError('Invalid frame size')
        self.buffer = deque()
        self.last = None

    def push(self, t, world, image_xy):
        t = float(t)
        if not np.isfinite(t) or (self.last is not None and t <= self.last):
            raise ValueError('Provide strictly increasing PTS in seconds')
        if self.last is not None and t-self.last > MAX_GAP + 1e-8:
            self.buffer.clear()
        self.last = t
        x = frame_values(world, image_xy, self.size)
        if x is None:
            self.buffer.clear()
            return None
        self.buffer.append((t,x))
        grid = t + LAGS
        while len(self.buffer) > 1 and self.buffer[1][0] <= grid[0]+1e-8:
            self.buffer.popleft()
        if self.buffer[0][0] > grid[0]+1e-8:
            return None
        ts, values = zip(*self.buffer)
        ts, values = np.array(ts), np.stack(values)
        # Interpolation endpoints are past or present, never after the decision.
        hi = np.searchsorted(ts, grid-1e-8).clip(0,len(ts)-1)
        lo = np.maximum(hi-1,0)
        lo[np.abs(ts[hi]-grid) < 1e-8] = hi[np.abs(ts[hi]-grid) < 1e-8]
        alpha = ((grid-ts[lo])/np.maximum(ts[hi]-ts[lo],1e-8))[:,None]
        alpha[lo==hi] = 0
        z = (1-alpha)*values[lo] + alpha*values[hi]
        pos, angle = z[:, :57], z[:, 57:]
        speed = np.diff(pos,axis=0)/.04
        accel = np.diff(speed,axis=0)/.04
        omega = np.diff(angle,axis=0)/.04
        return np.concatenate([pos[2:],speed[1:],accel,angle[2:],omega[1:]],1).astype('f4')


def raw_features(pose):
    h = History(float(pose['width']),float(pose['height']))
    x = np.full((len(pose['time']),4,WIDTHS['angular']),np.nan,'f4')
    valid = np.zeros(len(x),bool)
    for i,(t,w,xy) in enumerate(zip(pose['time'],pose['world'],pose['image_xy'],strict=True)):
        row = h.push(t,w,xy)
        if row is not None:
            x[i], valid[i] = row, True
    return x, valid


def scale_features(x, mean, std):
    # Unobserved features map to zero after training-only normalization.
    return np.nan_to_num(np.clip((x-mean)/std, -5,5),nan=0).astype('f4')


def require_descent(features, scores):
    """Optional post-model rule. Both the hip and the lower sole must descend over 80 ms."""
    values = np.asarray(features)
    # Image Y increases down. Only observed positions in the decision's history are used.
    hip = values[..., :, 54]
    sole = np.max(values[..., :, 55:57],axis=-1)
    down = (hip[..., -1] > hip[..., -3]) & (sole[..., -1] > sole[..., -3])
    result = np.array(scores,copy=True)
    result[..., 2] = np.where(down,result[...,2],0.)
    return result


class ContactNet(nn.Module):
    def __init__(self, n, architecture='mlp'):
        super().__init__()
        if architecture not in ('mlp','gru'):
            raise ValueError('Choose mlp or gru')
        self.gru = architecture == 'gru'
        if self.gru:
            self.encoder = nn.GRU(n,32,batch_first=True)
            self.head = nn.Linear(32,3)
        else:
            self.encoder = nn.Sequential(nn.Flatten(),nn.Linear(n*4,48),nn.ReLU(),nn.Dropout(.20),
                                         nn.Linear(48,24),nn.ReLU())
            self.head = nn.Linear(24,3)

    def forward(self, x):
        h = self.encoder(x)
        return self.head(h[0][:,-1] if self.gru else h)


class Trigger:
    """Independent first upward crossings. Neither peaks nor future cleanup are used."""
    def __init__(self, thresholds):
        self.thresholds = np.asarray(thresholds,float)
        if self.thresholds.shape!=(3,) or not np.all((self.thresholds>0)&(self.thresholds<1)):
            raise ValueError('Need three thresholds between 0 and 1')
        self.previous = np.zeros(3,bool)
        self.last = np.full(3,-np.inf)

    def push(self, t, scores):
        high = np.asarray(scores) >= self.thresholds
        emit = high & ~self.previous & (t-self.last >= COOLDOWN-1e-8)
        self.previous = high
        self.last[emit] = t
        return [dict(event_type=KINDS[j], decision_sec=float(t), predicted_sec=float(t+HORIZON),
                     score=float(scores[j])) for j in np.flatnonzero(emit)]


def schedule(t, scores, thresholds):
    state = Trigger(thresholds)
    return [event for now,s in zip(t,scores,strict=True) for event in state.push(now,s)]


class Forecaster:
    """Use a new instance per recording. No action, annotations, clip length or audio required."""
    def __init__(self, checkpoint, width, height):
        ck = torch.load(checkpoint, map_location='cpu', weights_only=True)
        if ck['schema'] != 'causal_v1' or ck['horizon'] != HORIZON or tuple(ck['kinds']) != KINDS:
            raise ValueError('Incompatible forecast checkpoint')
        self.history = History(width,height)
        self.n = WIDTHS[ck['features']]
        self.descent = ck.get('landing_guard', False)
        self.model = ContactNet(self.n,ck['architecture'])
        self.model.load_state_dict(ck['weights'])
        self.model.eval()
        self.mean = np.asarray(ck['mean'],'f4')
        self.std = np.asarray(ck['std'],'f4')
        self.trigger = Trigger(ck['thresholds'])

    @torch.inference_mode()
    def push(self, t, world, image_xy):
        x = self.history.push(t,world,image_xy)
        if x is None:
            scores = np.zeros(3)
        else:
            z = scale_features(x[:,:self.n], self.mean,self.std)
            scores = torch.sigmoid(self.model(torch.from_numpy(z[None])))[0].numpy()
            if self.descent:
                scores = require_descent(x,scores)
        return scores, self.trigger.push(t,scores)
