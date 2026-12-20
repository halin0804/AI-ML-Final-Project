"""Measure local pose and forecast compute only on one video. No device or audio timing."""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from scripts.p1_create_raw_keypoints import create_pose, probe, rgb_frames
from utils.forecast import Forecaster
from utils.manifest import sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video',type=Path)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--complexity',type=int,choices=[1,2],default=2)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error('Choose a fresh output directory')
    torch.set_num_threads(1)
    meta = probe(args.video)
    rows,events = [],[]
    with create_pose(args.complexity,True,False) as tracker:
        for i,(t,image) in enumerate(zip(meta['time'],rgb_frames(args.video,meta['transfer']),strict=True)):
            if i==0:
                height,width = image.shape[:2]
                stream = Forecaster(args.checkpoint,width,height)
            start = perf_counter_ns()
            result = tracker.process(image)
            after_pose = perf_counter_ns()
            world = np.full((33,4),np.nan,'f4')
            xy = np.full((33,2),np.nan,'f4')
            if result.pose_world_landmarks and result.pose_landmarks:
                world[:] = [(p.x,-p.y,p.z,p.visibility) for p in result.pose_world_landmarks.landmark]
                xy[:] = [(p.x,p.y) for p in result.pose_landmarks.landmark]
            _,alarms = stream.push(t,world,xy)
            end = perf_counter_ns()
            events.extend(alarms)
            rows.append(dict(frame=i,pts_sec=float(t),pose_ms=(after_pose-start)/1e6,
                             convert_and_forecast_ms=(end-after_pose)/1e6,total_ms=(end-start)/1e6))
    if len(rows)<2:
        raise ValueError('Use a longer clip')
    summary = dict(video_sha256=sha256(args.video), checkpoint_sha256=sha256(args.checkpoint),
                   frames=len(rows), width=width, height=height,
                   model='MediaPipe Pose '+('Heavy' if args.complexity==2 else 'Full'),
                   scope='One sequential CPU replay, excludes decoding, capture, playback and output buffers',
                   first_frame_ms=rows[0]['total_ms'],elapsed_per_frame={},alarms=events)
    for key in ['pose_ms','convert_and_forecast_ms','total_ms']:
        times = np.array([r[key] for r in rows[1:]])
        summary['elapsed_per_frame'][key] = dict(mean=times.mean(),median=np.median(times),
                                                p95=np.percentile(times,95))
    args.out.mkdir(parents=True)
    with (args.out/'profile.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    (args.out/'profile.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(summary['elapsed_per_frame'])


if __name__=='__main__':
    main()
