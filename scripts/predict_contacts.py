"""Replay one raw pose track causally and audition the forecast times in a local WAV."""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.io import wavfile
import torch

from utils.foley import SR
from utils.foley_audio import render
from utils.forecast import Forecaster, KINDS


def replay(path, checkpoint, output):
    with np.load(path,allow_pickle=False) as z:
        t, world, xy = z['time'],z['world'],z['image_xy']
        predictor = Forecaster(checkpoint,z['width'],z['height'])
        duration = float(z['duration'])
    if not len(t) or abs(t[0])>1e-6 or not np.isfinite(duration) or duration<=t[-1]:
        raise ValueError('Expected a complete raw p1 timeline starting at zero')
    frames, alarms = [],[]
    for now,w,p in zip(t,world,xy,strict=True):
        scores,events = predictor.push(now,w,p)
        frames.append(dict(decision_sec=now,**dict(zip(KINDS,scores))))
        alarms.extend(events)
    # The WAV is an audition, not a real-time device clock. Never trigger from reference labels.
    audible = []
    for e in alarms:
        sample = round(e['predicted_sec']*SR)
        e['sample'] = sample
        e['in_clip'] = int(sample < round(duration*SR))
        if e['in_clip']:
            # Single step timbre for both feet and gaits. No offline action scores are used.
            audible.append(dict(event_type=e['event_type'],action='Walking' if e['event_type']=='step'
                                else e['event_type'],onset_sample=sample,gain=.65))
    pcm, _ = render(audible,t,np.zeros_like(t),duration)
    output.mkdir(parents=True,exist_ok=False)
    for name,rows,columns in (('scores',frames,['decision_sec',*KINDS]),
                              ('alarms',alarms,['event_type','decision_sec','predicted_sec','score','sample','in_clip'])):
        with (output/(name+'.csv')).open('w',newline='',encoding='utf-8') as f:
            writer = csv.DictWriter(f,fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
    wavfile.write(output/'forecast.wav',SR,pcm)
    print(f'{len(t)} source frames, {len(alarms)} forecasts, {len(audible)} scheduled in clip')
    return alarms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pose',type=Path,help='Raw p1 keypoints with pose world and image coordinates')
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error('Use a fresh --out directory')
    torch.set_num_threads(1)
    replay(args.pose,args.checkpoint,args.out)


if __name__=='__main__':
    main()
