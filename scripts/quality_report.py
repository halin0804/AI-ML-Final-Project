"""Export measured pose quality, timing gates and matched events from a saved analysis."""
import csv, json
import numpy as np
from utils.manifest import ROOT,get_rows,read_csv,LABELS
from utils.foley import Settings,_claps
from utils.models_data import create_sequences

def write(path,rows):
    if not rows: return
    with path.open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

def main():
    cfg=Settings(**json.loads((ROOT/'runs/foley_freeze.json').read_text())['settings'])
    out=ROOT/'runs/quality'
    out.mkdir(exist_ok=True)
    quality,hand,impacts=[],[],[]
    for row in get_rows('test'):
        cid=row['clip_id']
        with np.load(ROOT/f'data/processed/{cid}.npz') as z:
            detected=z['detected']
            ok=z['reliable']
            t=z['time']
            valid=np.isfinite(z["features_xyz"]).all(1)
            a=np.flatnonzero(np.diff(np.r_[False,valid,False])).reshape(-1,2)
            length=max((int(y-x) for x,y in a),default=0)
            starts=create_sequences(z['features_xyz'],stride=1)[1]
            with np.load(ROOT/f'runs/travel_weighted/predictions/{cid}.npz') as pred:
                counts=pred['coverage_count']
                quality.append(dict(clip=cid,frames=len(t),poses=int(detected.sum()),
                    pose_pct=round(detected.mean()*100,2),wrists_both=int(ok[:,15:17].all(1).sum()),
                    heels_toes_all=int(ok[:,29:33].all(1).sum()),hip_pair=int(ok[:,23:25].all(1).sum()),
                    interpolated_joints=int(z['estimated'].sum()),valid_grid=int(valid.sum()),
                    longest_grid_run=length,windows=len(starts),frames_covered=int((counts>0).sum()),
                    first_covered_sec=round(t[counts>0][0],4) if counts.any() else '',
                    last_covered_sec=round(t[counts>0][-1],4) if counts.any() else ''))
            for name in ['baseline','travel_weighted']:
                folder=ROOT/'runs'/name
                if row['action']=='Clapping':
                    with np.load(folder/f'predictions/{cid}.npz') as pred:
                        prob=pred['probs']
                    candidates=_claps(t,z['xy']*[float(z['width']),float(z['height'])],ok,cfg)
                    for i,speed in candidates:
                        p=prob[i]
                        hand.append(dict(run=name,clip=cid,frame=i,seconds=round(t[i],4),
                            top=LABELS[p.argmax()] if p.sum() else 'none',clap_score=round(float(p[3]),4),
                            played=int(p[3]>=cfg.min_prob and p.argmax()==3)))
                path=folder/f'foley/{cid}/metrics.json'
                if path.is_file():
                    for k,v in json.loads(path.read_text())['per_type'].items():
                        for pair in v['pairs']:
                            impacts.append(dict(run=name,clip=cid,kind=k,**pair))
    for file,rows in [('coverage',quality),('clap_gate',hand),('pairs',impacts)]:
        write(out/(file+'.csv'),rows)
        if rows and file!='pairs':print((out/(file+'.csv')).read_text())
if __name__=='__main__':main()
