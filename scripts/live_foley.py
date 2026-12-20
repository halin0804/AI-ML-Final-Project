"""Run a causal Foley instrument on a camera, recording or a timestamped NPZ."""
import argparse
from contextlib import ExitStack,closing
import csv
from pathlib import Path
from queue import Empty, Queue
from threading import Event,Thread
from time import perf_counter,sleep

import cv2
import numpy as np
from scipy.io import wavfile
import torch

from scripts.p1_create_raw_keypoints import create_pose,probe,rgb_frames
from scripts.p6_render import BONES
from utils.foley import SR
from utils.live import Controller,Mixer,MODES
from utils.manifest import ROOT


def camera_frames(index):
    cap=cv2.VideoCapture(index)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError("Camera unavailable. Check camera access or select a different --camera.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,960)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT,540)
    cap.set(cv2.CAP_PROP_BUFFERSIZE,1)
    newest=Queue(maxsize=1)
    stop=Event()
    def grab():
        while not stop.is_set():
            ok,frame=cap.read()
            stamp=perf_counter()
            try:newest.get_nowait()
            except Empty:pass
            newest.put((stamp,frame if ok else None))
            if not ok:break
    worker=Thread(target=grab,daemon=True)
    worker.start()
    try:
        while True:
            try:t,frame=newest.get(timeout=5.)
            except Empty:raise RuntimeError("Camera stopped responding")
            if frame is None:break
            yield t,cv2.cvtColor(frame,cv2.COLOR_BGR2RGB),None,None
    finally:
        stop.set()
        worker.join(timeout=1)
        cap.release()


def frames(a):
    if a.pose:
        with np.load(a.pose,allow_pickle=False) as z:
            w,h=int(z['width']),int(z['height'])
            for t,world,xy in zip(z['time'],z['world'],z['image_xy'],strict=True):
                yield float(t),np.zeros((h,w,3),'u1'),world,xy
    elif a.video:
        meta=probe(a.video)
        for t,image in zip(meta['time'],rgb_frames(a.video,meta['transfer']),strict=True):
            yield float(t),image,None,None
    else:yield from camera_frames(a.camera)


def overlay(image,xy,world,state,mode,early,muted,elapsed,cue):
    h,w=image.shape[:2]
    frame=cv2.resize(cv2.cvtColor(image,cv2.COLOR_RGB2BGR),(900,round(h*900/w)))
    fh=frame.shape[0]
    valid=(world[:,3]>=.5)&(xy>=0).all(1)&(xy<=1).all(1)
    pts=(np.nan_to_num(xy)*[900,fh]).astype(int)
    for j,k in BONES:
        if valid[j] and valid[k]:
            cv2.line(frame,pts[j],pts[k],(178,235,78),2,cv2.LINE_AA)
            cv2.circle(frame,pts[k],4,(240,250,250),-1,cv2.LINE_AA)
    panel=np.full((fh+170,900,3),(36,22,9),'u1')
    panel[56:56+fh]=frame
    def put(x,y,msg,color=(252,240,236),size=.55):
        cv2.putText(panel,msg,(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,color,1,cv2.LINE_AA)
    mint=(191,232,99)
    put(18,35,"FOLEY   /   "+mode.upper(),mint,.72)
    put(305,35,state['label'].replace('_',' ')+('   {:.0%}'.format(state['score']) if state['score'] else ''),size=.66)
    put(659,35,"MUTED" if muted else cue.upper(),(104,201,255),.69)
    put(18,fh+84,f"{state['visible']}/33 visible    {elapsed:.1f} ms compute    "+("Forecast + contacts" if early else "Contacts only"),mint)
    put(18,fh+116,"0 Auto   1 Clap   2 Walk   3 Run   4 Land   5 Cloth       F Forecast   M Mute   Q Quit")
    put(18,fh+148,"Keep your whole body in frame. Start with feet down and hands apart.",(200,180,154))
    cv2.imshow("Motion Foley",panel)
    return cv2.waitKey(1)&255


def main():
    p=argparse.ArgumentParser(description=__doc__)
    src=p.add_mutually_exclusive_group()
    src.add_argument('--video',type=Path)
    src.add_argument('--pose',type=Path)
    src.add_argument('--camera',type=int,default=0)
    p.add_argument('--mode',choices=MODES,default="auto")
    p.add_argument('--contacts-only',action='store_true')
    p.add_argument('--checkpoint',type=Path,default=ROOT/'studies/forecast/results/forecast_descent.pth')
    p.add_argument('--advance-ms',type=float,default=0.)
    p.add_argument('--complexity',type=int,choices=(1,2),default=1)
    p.add_argument('--device',type=int)
    p.add_argument('--export',type=Path,help='Render a causal simulation to WAV and CSV without devices')
    args=p.parse_args()
    offline=bool(args.export)
    camera=not (args.pose or args.video)
    if offline and camera:p.error('Use --pose or --video with --export')
    if not 0<=args.advance_ms<=100:p.error('--advance-ms must be between 0 and 100')
    if not args.checkpoint.is_file():p.error('Specify the forecast_descent.pth checkpoint')
    torch.set_num_threads(1)
    mode=args.mode
    early=not args.contacts_only
    engine=None
    audio=Mixer()
    compute,log,pcm=[],[],[]
    cursor=0
    t0=None
    last_sound=(-10.,"")
    origin=0.
    def fill(end):
        nonlocal cursor
        while cursor<end:
            n=min(256,end-cursor)
            pcm.append(audio.mix(cursor/SR,n))
            cursor+=n
    with ExitStack() as stack:
        if not args.pose:
            try:pose=stack.enter_context(create_pose(args.complexity,True,False))
            except RuntimeError as e:
                if "NSOpenGLPixelFormat" in str(e):
                    raise SystemExit("Start from Terminal in a signed-in Mac desktop session. NPZ playback also works without OpenGL.") from e
                raise
        if not offline:
            import sounddevice as sd
            stack.callback(cv2.destroyAllWindows)
            stack.enter_context(sd.OutputStream(samplerate=SR,blocksize=256,channels=1,dtype='float32',
                latency='low',device=args.device,callback=audio.callback))
        stream=stack.enter_context(closing(frames(args)))
        for stamp,img,world,xy in stream:
            if engine is None:
                h,w=img.shape[:2]
                engine=Controller(ROOT,args.checkpoint,(w,h))
                t0=stamp
                origin=0. if offline else (stamp if camera else perf_counter())
            t=stamp-t0
            if offline:fill(round(t*SR))
            elif not camera:sleep(max(0.,origin+t-perf_counter()))
            start=perf_counter()
            if world is None:
                result=pose.process(img)
                world=np.full((33,4),np.nan,'f4')
                xy=np.full((33,2),np.nan,'f4')
                if result.pose_world_landmarks and result.pose_landmarks:
                    world[:]=[(q.x,-q.y,q.z,q.visibility) for q in result.pose_world_landmarks.landmark]
                    xy[:]=[(q.x,q.y) for q in result.pose_landmarks.landmark]
            state=engine.push(t,world,xy,mode,early)
            ms=(perf_counter()-start)*1000
            audio.update(state,origin,t,args.advance_ms/1000)
            if state['sounds']:last_sound=(t,state['sounds'][-1][0])
            if offline:
                compute.append(ms)
                for kind,at,reason in state['sounds']:
                    log.append([t,at,max(t,at-args.advance_ms/1000),kind,reason,state['label'],state['score']])
            else:
                cue=last_sound[1] if t-last_sound[0]<.22 else ("cloth" if state['level']>.03 else "")
                k=overlay(img,xy,world,state,mode,early,audio.muted,ms,cue)
                if k in (27,ord('q')) or cv2.getWindowProperty("Motion Foley",cv2.WND_PROP_VISIBLE)<1:break
                if ord('0')<=k<=ord('5'):mode=MODES[k-ord('0')]
                if k==ord('m'):audio.muted=not audio.muted
                if k==ord('f'):early=not early
        if engine is None:raise RuntimeError("No frames received")
        if not offline and not camera:sleep(.43)
    if offline:
        fill(round((t+.45)*SR))
        path=args.export.with_suffix('.wav')
        path.parent.mkdir(parents=True,exist_ok=True)
        wavfile.write(path,SR,np.rint(32767*np.concatenate(pcm)).astype('i2'))
        with path.with_suffix('.csv').open('w',newline='') as f:
            writer=csv.writer(f)
            writer.writerow(['decision_s','target_s','scheduled_s','sound','source','window_action','window_score'])
            writer.writerows(log)
        print(f'{len(compute)} frames, {len(log)} impacts. Compute median / p95 (ms), excluding first frame and I/O',
              np.percentile(compute[1:] or compute,[50,95]),path)
    else:print("Audio status flags",audio.status_count)


if __name__=='__main__':main()
