"""Incremental pose-to-sound controller. No clip labels or future frames."""
from collections import deque
from queue import SimpleQueue, Empty
from time import perf_counter
import json

import numpy as np
import torch

from scripts.p4_predict import load_model, signature
from utils.foley import SR, clap_gap
from utils.foley_audio import _impact, _noise
from utils.forecast import Forecaster
from utils.manifest import LABELS
from utils.pose_features import horizontal_travel

MODES = ("auto", "clap", "walking", "running", "landing", "cloth")
VOICE = ("walking", "running", "landing", "clap", "cloth")


class Controller:
    """Use a trailing 30 Hz window for context and a 200 ms history for anticipation."""
    def __init__(self, root, checkpoint, size):
        self.size = np.asarray(size, float)
        self.forecast = Forecaster(checkpoint, *size)
        path = root / "runs/travel_weighted"
        if signature(path) != json.loads((path.parent/"freeze.json").read_text())[path.name]:
            raise ValueError("Unexpected action checkpoint")
        cfg = json.loads((path/"config.json").read_text())
        self.model = load_model(path, cfg)
        self.mean, self.std = np.array(cfg["mean"]), np.array(cfg["scale"])
        self.recent = deque()
        self.last = {}
        self.last_frame = -1.
        self.reset_motion()

    def reset_motion(self):
        self.opened = False
        self.prev = None
        self.recent.clear()
        self.floor = deque()
        self.lift = [False, False]
        self.flight = None
        self.gap = np.nan
        self.last_clap = -10.

    @torch.inference_mode()
    def action(self, t, xyz, px, ok):
        if not np.isfinite(xyz).all():
            self.recent.clear()
            return None, 0.
        hip = px[23:25].mean(0)
        scale = np.linalg.norm(px[11:13].mean(0)-hip) if ok[[11,12,23,24]].all() else np.nan
        self.recent.append((t,xyz.flatten(),hip[0] if ok[23:25].all() else np.nan,scale))
        while len(self.recent)>2 and self.recent[1][0] < t-1:
            self.recent.popleft()
        if self.recent[0][0] > t-29/30+1e-7:
            return None, 0.
        ts,poses,x,scales=zip(*self.recent)
        ts=np.array(ts)
        target=t+np.arange(-29,1)/30
        hi=np.searchsorted(ts,target).clip(1,len(ts)-1)
        a=((target-ts[hi-1])/(ts[hi]-ts[hi-1])).clip(0,1)[:,None]
        poses=np.stack(poses)
        pos=poses[hi]*a+poses[hi-1]*(1-a)
        scale=np.nanmedian(scales) if np.isfinite(scales).any() else np.nan
        travel=horizontal_travel(np.interp(target,ts,x),scale)
        z=(np.column_stack([pos,np.nan_to_num(travel)])-self.mean)/self.std
        probs=self.model(torch.tensor(z[None],dtype=torch.float32)).softmax(1)[0].numpy()
        return int(probs.argmax()),float(probs.max())

    def push(self,t,world,xy,mode="auto",anticipate=True):
        if t-self.last_frame>.12:
            self.reset_motion()
        self.last_frame=t
        xyz=world[:,:3]
        px=xy*self.size
        good=(world[:,3]>=.5)&np.isfinite(xyz).all(1)&(xy>=0).all(1)&(xy<=1).all(1)
        scores,alarms=self.forecast.push(t,world,xy)
        label,score=self.action(t,xyz,px,good)
        action=VOICE[label] if label is not None else None
        selected=mode if mode!="auto" else action
        gap=clap_gap(px[None],good[None])[0]
        closing=np.isfinite(gap) and np.isfinite(self.gap) and gap < self.gap
        self.gap=gap
        arm=0.
        if self.prev is not None:
            at,prev,vis=self.prev
            for i in (13,14):
                ids=[i,i+2]
                if (vis & good)[ids].all():
                    speed=(np.linalg.norm(xyz[ids]-prev[ids],axis=1)@[.3,.7])/(t-at)
                    arm=max(arm,float(np.clip((speed-.32)/2.18,0,1)))
        self.prev=(t,xyz.copy(),good)
        sounds=[]
        def trigger(kind,when,reason):
            key="step" if kind in ("walking","running") else kind
            if when-self.last.get(key,-9)<(.32 if key=="landing" else .20):
                return
            self.last[key]=when
            if kind=="clap":self.last_clap=when
            sounds.append((kind,when,reason))
        if not np.isfinite(gap):
            self.opened=False
        elif gap>=.9:
            self.opened=True
        torso=good[[11,12,23,24]].all()
        soles=good[[29,30,31,32]].all()
        # A side view can project opposite arm swings onto one another.
        # Use torso orientation while the action window is still filling.
        front=not torso or np.linalg.norm(px[11]-px[12]) >= .45*max(
            1.,np.linalg.norm(px[11:13].mean(0)-px[23:25].mean(0)))
        allow_clap=mode=="clap" or (mode=="auto" and front and
                                   action not in ("walking","running","landing"))
        allow_feet=selected in ("walking","running","landing") and torso and soles
        if anticipate:
            for e in alarms:
                k,when=e['event_type'],float(e['predicted_sec'])
                if k=="clap" and allow_clap and self.opened and closing and gap<1.45:
                    trigger("clap",when,"forecast")
                    self.opened=False
                if allow_feet and ((k=="step" and selected in ("walking","running")) or
                                    (k=="landing" and selected=="landing")):
                    trigger(selected,when,"forecast")
        if self.opened and gap<=.55:
            if allow_clap:trigger("clap",t,"observed")
            self.opened=False
        # A running ground estimate backs up the forecast. Never bridge a missing sole.
        if not (torso and soles):
            self.floor.clear()
            self.lift=[False,False]
            self.flight=None
        else:
            h=np.mean(px[23:25,1])
            scale=max(1.,h-np.mean(px[11:13,1]))
            y=np.maximum(px[29:31,1],px[31:33,1])
            self.floor.append((t,float(max(y)),h))
            while t-self.floor[0][0]>1.35:self.floor.popleft()
            floor=np.quantile([f[1] for f in self.floor],.90)
            up=(floor-y)/scale
            if min(up)>.14 and max(f[2] for f in self.floor)-h>.06*scale:
                if self.flight is None:self.flight=t
            if self.flight is not None and min(up)<=.10:
                if selected=="landing" and t-self.flight>=.067:trigger("landing",t,"observed")
                self.flight=None
            for i in range(2):
                if up[i]>=.14:self.lift[i]=True
                if self.lift[i] and up[i]<=.055:
                    if selected in ("walking","running"):trigger(selected,t,"observed")
                    self.lift[i]=False
        level=arm if selected=="cloth" and t-self.last_clap>.20 else 0.
        return dict(label=LABELS[label] if label is not None else "Acquiring",score=score,
                    sounds=sounds,level=level,visible=int(good.sum()),scores=scores)


class Mixer:
    """Single-consumer sample mixer. Absolute times use the same monotonic clock as capture."""
    def __init__(self):
        rng=np.random.default_rng(42)
        self.bank={k:_impact(k,rng).astype('f4')*.55 for k in VOICE[:4]}
        self.noise=_noise(rng,SR*4,650,8500).astype('f4')*.33
        self.pending=SimpleQueue()
        self.voices=[]
        self.level=self.gain=0.
        self.last_update=-99.
        self.cursor=0
        self.status_count=0
        self.muted=False

    def update(self,state,origin,t,advance):
        self.level=state["level"]
        self.last_update=origin+t
        for kind,target,_ in state["sounds"]:
            self.pending.put((kind,origin+max(t,target-advance)))

    def mix(self,block,n):
        while True:
            try:kind,target=self.pending.get_nowait()
            except Empty:break
            self.voices.append([self.bank[kind],-round(max(0.,target-block)*SR)])
        audio=np.zeros(n,'f4')
        remaining=[]
        for x,offset in self.voices:
            start=max(0,-offset)
            stop=min(n,len(x)-offset)
            if stop>start:audio[start:stop]+=x[start+offset:stop+offset]
            if offset+n<len(x):remaining.append([x,offset+n])
        self.voices=remaining
        level=self.level if block-self.last_update<.16 else 0.
        target=self.gain+(level-self.gain)*(1-np.exp(-n/(.028*SR)))
        ix=(np.arange(n)+self.cursor)%len(self.noise)
        audio+=self.noise[ix]*np.linspace(self.gain,target,n,dtype='f4')
        self.gain=target
        self.cursor+=n
        if self.muted:audio.fill(0)
        return np.clip(audio,-.95,.95)

    def callback(self,outdata,frames,clock,status):
        if status:self.status_count+=1
        dac=perf_counter()+max(0.,clock.outputBufferDacTime-clock.currentTime)
        outdata[:,0]=self.mix(dac,frames)

