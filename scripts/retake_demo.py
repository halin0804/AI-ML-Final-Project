"""Render the follow-up demonstration separately from the locked five-clip test."""
import argparse
import json
from pathlib import Path
import numpy as np
from scripts import p6_render as p6
from scripts.submit_demo import display
from utils.manifest import ROOT, read_csv
from utils.motion_steps import motion_audio, motion_scores

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analysis', type=Path, required=True)
    parser.add_argument('--videos', type=Path)
    parser.add_argument('--retakes',type=Path)
    parser.add_argument('--short', action='store_true')
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    skeleton = args.videos is None
    refs=read_csv(ROOT/'planning/events.csv')
    rows={r['clip_id']:r for r in read_csv(args.analysis/'A/planning/manifest.csv') if r['split']=='test'}
    items=[]
    for cid in (['T06','T07'] if args.short else ['T03','T06','T07','T04','T05']):
        gait=cid in ('T06','T07')
        for stage in (['B'] if args.short else ['A','B']):
            base=args.analysis/stage
            p6.ROOT=base
            src=(args.retakes if gait or cid=='T04' else args.videos) if not skeleton else None
            video=src/rows[cid]['local_filename'] if src else None
            item=p6.prepare(base/'runs/travel_weighted',cid,rows[cid],refs,video,not skeleton,skeleton)
            flow=stage=='B' and gait
            if flow:
                scores=np.loadtxt(args.analysis/(cid+'_flow.csv'))
                if video and not np.allclose(motion_scores(video),scores,atol=1e-5):
                    raise ValueError('Retake flow trace mismatch')
                item['pcm'],item['events']=motion_audio(scores,item['pose']['time'],item['duration'])
                args.out.parent.mkdir(parents=True,exist_ok=True)
                args.out.with_name(cid+'_cues.json').write_text(json.dumps(item['events'],indent=2))
                print(cid,len(item['events']), 'flow events',flush=True)
            heading=('RETAKE    /    B      Pose recovery    +    Optical flow footsteps' if flow else
                     'RETAKE    /    A      Original tracking' if gait else
                     'REPLAY    /    B      Pose recovery' if stage=='B' else 'TEST    /    A      Original tracking')
            if cid == "T04":
                heading = "CROPPED    /    " + stage + ("      Original settings" if stage == "A" else "      Pose recovery")
            bounds = {"T03": (.055,0,.695,1), "T05": (.05,0,.77,.80)}.get(cid)
            items.append(dict(item,comparison=stage,pass_title=heading,overlay=stage=='B',display_bounds=bounds,flow=flow))
    if not args.short:
        p6.check_demo(items)
    p6.frame=display
    p6.export(items,args.out,demo=not skeleton and not args.short)

if __name__=='__main__':
    main()
