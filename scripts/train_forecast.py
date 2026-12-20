"""Secondary development study. Select a causal predictor on training subjects, then report validation."""
import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch.nn.functional import binary_cross_entropy_with_logits

from utils.forecast import (ContactNet, HORIZON, KINDS, TOL, WIDTHS, raw_features, require_descent,
                            scale_features, schedule, Forecaster)
from utils.forecast_eval import Targets, make_targets, score_events, summarize
from utils.manifest import get_rows, read_csv, sha256

CODE = Path(__file__).resolve().parents[1]
SEED = 42
EPOCHS = 30
EXPERIMENTS = [(k,'mlp') for k in WIDTHS] + [('angular','gru')]
LEVELS = np.arange(1,10)/10


@dataclass
class Clip:
    cid: str
    split: str
    subject: str
    path: Path
    t: np.ndarray
    x: np.ndarray
    valid: np.ndarray
    targets: Targets


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def read_clips(source, references):
    rows = get_rows(('train','val'),source/'planning/manifest.csv')
    windows = read_csv(references/'windows.csv')
    bounds = {r['clip_id']:(int(r['first_inclusive']),int(r['last_inclusive'])) for r in windows}
    if len(bounds) != len(windows) or set(bounds) != {r['clip_id'] for r in rows}:
        raise ValueError('Supply one reviewed interval per ready development clip')
    markers = defaultdict(list)
    for r in read_csv(references/'events.csv'):
        if r['clip_id'] not in bounds:
            raise ValueError('Annotation outside the development inventory')
        markers[r['clip_id']].append(r)
    data, seen = [],set()
    for r in rows:
        cid = r['clip_id']
        path = source/'data/raw_keypoints'/(cid+'.npz')
        with np.load(path,allow_pickle=False) as z:
            pose = dict(z)
        digest = str(pose['video_sha256'])
        if str(pose['clip_id'])!=cid or digest in seen:
            raise ValueError('Pose identity mismatch or duplicated source video')
        seen.add(digest)
        if r['action']!='Arm_Swinging' and not markers[cid]:
            raise ValueError('Missing impact review for '+cid)
        x,valid = raw_features(pose)
        t = pose['time']
        targets = make_targets(t,*bounds[cid],markers[cid])
        data.append(Clip(cid,r['split'],r['subject'],path,t,x,valid,targets))
    train = [c for c in data if c.split=='train']
    val = [c for c in data if c.split=='val']
    if not val or {c.subject for c in train} & {c.subject for c in val}:
        raise ValueError('Use different performers for training and validation in this study')
    return train,val


def folds(train):
    # Group actors by dataset and assign them round-robin. No clip crosses subjects.
    groups = defaultdict(set)
    for c in train:
        groups[c.subject.split('_')[0]].add(c.subject)
    index = {person:i%3 for people in groups.values() for i,person in enumerate(sorted(people))}
    if len(set(index.values())) != 3:
        raise ValueError('Need at least three training performers per source for grouped tuning')
    return index


def fit(clips, mode, architecture):
    torch.manual_seed(SEED)
    n = WIDTHS[mode]
    x = np.concatenate([c.x[c.valid,:,:n] for c in clips])
    y = np.concatenate([c.targets.binary[c.valid] for c in clips])
    mask = np.concatenate([c.targets.train_mask[c.valid] for c in clips])
    use = mask.any(1)
    x,y,mask = x[use],y[use],mask[use]
    count = (y & mask).sum(0)
    if not count.all():
        raise ValueError('A training fold has no positives')
    mean = np.nanmean(x,axis=(0,1),dtype=np.float64).astype('f4')
    std = np.nanstd(x,axis=(0,1),dtype=np.float64).astype('f4')
    mean = np.nan_to_num(mean)
    std[~np.isfinite(std) | (std<1e-5)] = 1
    x = torch.from_numpy(scale_features(x,mean,std))
    y,mask = torch.tensor(y,dtype=torch.float32),torch.tensor(mask,dtype=torch.float32)
    weight = torch.sqrt((mask.sum(0)-torch.tensor(count))/torch.tensor(count))
    model = ContactNet(n,architecture)
    optimizer = torch.optim.AdamW(model.parameters(),lr=.001)
    history = []
    for epoch in range(EPOCHS):
        model.train()
        total = 0.
        for idx in torch.randperm(len(x)).split(96):
            optimizer.zero_grad()
            scores = model(x[idx])
            loss = binary_cross_entropy_with_logits(scores,y[idx],pos_weight=weight,reduction='none')
            loss = (loss*mask[idx]).sum()/mask[idx].sum()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            optimizer.step()
            total += float(loss.detach()) * float(mask[idx].sum())
        history.append(dict(epoch=epoch+1,training_loss=total/float(mask.sum())))
    return model.eval(),mean,std,history


@torch.inference_mode()
def predict(fitted, clip):
    model,mean,std,_ = fitted
    scores = np.zeros((len(clip.t),3),'f4')
    x = scale_features(clip.x[clip.valid,:,:len(mean)],mean,std)
    if len(x):
        scores[clip.valid] = torch.sigmoid(model(torch.from_numpy(x))).numpy()
    return scores


def records(clips, outputs, levels):
    return [r for c in clips for r in score_events(c,schedule(c.t,outputs[c.cid],levels))]


def tune(train, groups, mode, architecture):
    oof = {}
    for fold in range(3):
        fitted = fit([c for c in train if groups[c.subject]!=fold],mode,architecture)
        for c in train:
            if groups[c.subject]==fold:
                oof[c.cid] = predict(fitted,c)
    # Each event type has its own trigger. Choose thresholds using held-out TRAIN actors only.
    search = []
    for threshold in LEVELS:
        recs = records(train,oof,[threshold]*3)
        for kind in KINDS:
            row = summarize([r for r in recs if r['event_type']==kind])
            search.append(dict(event_type=kind,threshold=float(threshold),**row))
    levels = [max((r for r in search if r['event_type']==k),
                  key=lambda r:(r['f1'], -abs(.5-r['threshold'])))['threshold'] for k in KINDS]
    return levels,summarize(records(train,oof,levels)),search


def run(source, references, out):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    random.seed(SEED)
    np.random.seed(SEED)
    train,val = read_clips(source,references)
    groups = folds(train)
    out.mkdir(parents=True,exist_ok=False)
    inventory = []
    for c in train+val:
        v = c.targets
        inventory.append(dict(clip_id=c.cid,split=c.split,subject=c.subject,fold=groups.get(c.subject,''),
                              frames=len(c.t),ready=int(c.valid.sum()),outside=v.outside_n,uncertain=v.uncertain_n,
                              **{k:len(v.reference[j]) for j,k in enumerate(KINDS)},sha256=sha256(c.path)))
    write_csv(out/'inventory.csv',inventory)
    results,searches = [],[]
    for mode,arch in EXPERIMENTS:
        name = arch+'_'+mode
        levels,metrics,search = tune(train,groups,mode,arch)
        results.append(dict(model=name,width=WIDTHS[mode],**dict(zip(KINDS,levels)),**metrics))
        searches.extend(dict(model=name,**row) for row in search)
        print(name,'training OOF F1',round(metrics['f1'],3),levels,flush=True)
    # Prefer the earlier, simpler entry on a tie. Validation never sets thresholds or weights.
    winner = max(results,key=lambda row:row['f1'])['model']
    write_csv(out/'selection_train.csv',results)
    write_csv(out/'thresholds_train.csv',searches)
    config = dict(selected=winner, horizon_sec=HORIZON,tolerance_sec=TOL,seed=SEED,epochs=EPOCHS,
                  torch=str(torch.__version__),labels_sha256=sha256(references/'events.csv'),
                  windows_sha256=sha256(references/'windows.csv'),criterion='training subject OOF micro event F1')
    (out/'selection.json').write_text(json.dumps(config,indent=2)+'\n')
    val_results,losses,chosen_rows,frame_scores,alarms=[],[],[],[],[]
    (out/'models').mkdir()
    for (mode,arch),selection in zip(EXPERIMENTS,results):
        name = selection['model']
        levels = [selection[k] for k in KINDS]
        fitted = fit(train,mode,arch)
        model,mean,std,hist = fitted
        losses.extend(dict(model=name,**r) for r in hist)
        scores = {c.cid:predict(fitted,c) for c in val}
        recs = records(val,scores,levels)
        for kind in ('all',*KINDS):
            stats = summarize([r for r in recs if kind=='all' or r['event_type']==kind])
            val_results.append(dict(model=name,selected=int(name==winner),event_type=kind,**stats))
        params = dict(schema='causal_v1',weights=model.state_dict(),architecture=arch,features=mode,
                      mean=mean.tolist(),std=std.tolist(),thresholds=levels,kinds=list(KINDS),
                      horizon=HORIZON)
        torch.save(params,out/'models'/(name+'.pth'))
        if name!=winner:
            continue
        chosen_rows = recs
        checkpoint = out/'forecast.pth'
        torch.save(params,checkpoint)
        # Exploratory follow-up prompted by early landing alarms on validation.
        # Freeze every learned weight and threshold before this paired comparison.
        guarded = {c.cid:require_descent(c.x,scores[c.cid]) for c in val}
        extra = records(val,guarded,levels)
        write_csv(out/'matches_descent.csv',extra)
        write_csv(out/'descent.csv',[
            dict(event_type=k,**summarize([r for r in extra if k=='all' or r['event_type']==k]))
            for k in ('all',*KINDS)])
        guard_path = out/'forecast_descent.pth'
        torch.save(dict(params,landing_guard=True),guard_path)
        guard_alarms = []
        # Independently replay one frame at a time. No duration, labels or forecasts enter push().
        for c in val:
            with np.load(c.path,allow_pickle=False) as z:
                raw = dict(z)
            stream = Forecaster(checkpoint,raw['width'],raw['height'])
            variant = Forecaster(guard_path,raw['width'],raw['height'])
            emitted = []
            emitted_guard = []
            for i,t in enumerate(c.t):
                s,ev = stream.push(t,raw['world'][i],raw['image_xy'][i])
                sg,eg = variant.push(t,raw['world'][i],raw['image_xy'][i])
                if not np.allclose(sg,guarded[c.cid][i],atol=2e-6):
                    raise RuntimeError('Descent scores differ during replay')
                emitted_guard += eg
                guard_alarms += [dict(clip_id=c.cid,**e) for e in eg]
                if not np.allclose(s,scores[c.cid][i],atol=2e-6):
                    raise RuntimeError('Batched and streaming scores differ')
                frame_scores.append(dict(clip_id=c.cid,frame=i,decision_sec=t,ready=int(c.valid[i]),
                                         **dict(zip(KINDS,s))))
                emitted += ev
                alarms += [dict(clip_id=c.cid,**e) for e in ev]
            fields = lambda rows:[(r['event_type'],r['decision_sec']) for r in rows]
            if fields(emitted)!=fields(schedule(c.t,scores[c.cid],levels)):
                raise RuntimeError('Streaming triggers differ')
            if fields(emitted_guard)!=fields(schedule(c.t,guarded[c.cid],levels)):
                raise RuntimeError('Streaming descent triggers differ')
        if guard_alarms:
            write_csv(out/'alarms_descent.csv',guard_alarms)
    write_csv(out/'validation.csv',val_results)
    write_csv(out/'history.csv',losses)
    write_csv(out/'matches.csv',chosen_rows)
    write_csv(out/'frames.csv',frame_scores)
    if alarms:
        write_csv(out/'alarms.csv',alarms)
    print('Chosen from training only:',winner,summarize(chosen_rows))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=CODE)
    p.add_argument('--references',type=Path,default=CODE/'studies/forecast/references')
    p.add_argument('--out',type=Path,default=CODE/'private/forecast')
    args = p.parse_args()
    if args.out.exists():
        p.error('Use a new output directory')
    run(args.source,args.references,args.out)


if __name__ == '__main__':
    main()
