"""Replay the frozen study from an immutable keypoint inventory in a new workspace."""
import argparse
from pathlib import Path
import os
import shutil
import subprocess
import sys

CODE = Path(__file__).resolve().parents[1]
RUNS = [('baseline','xyz','mlp',False), ('velocity','velocity','mlp',False),
        ('temporal','velocity','lstm',False), ('balanced','velocity','lstm',True),
        ('travel','travel','mlp',False), ('travel_weighted','travel','mlp',True),
        ('xyz_weighted','xyz','mlp',True)]
FINAL = ['baseline','travel_weighted']


def execute(root,script,*params):
    print('Running',script,*params,flush=True)
    subprocess.run([sys.executable,'-m','scripts.'+script,*params],cwd=CODE,
                   env={**os.environ,'HAR_FOLEY_ROOT':str(root)},check=True)


def copy_models(src,dst,names):
    for name in names:
        d=dst/'runs'/name
        d.mkdir(parents=True,exist_ok=True)
        for part in ['config.json','best.pth']:
            shutil.copy2(src/'runs'/name/part,d/part)


def score(root):
    execute(root,'p4_predict','--run',*FINAL,'--split','test')
    for name in FINAL:
        execute(root,'diagnose','--run',name,'--split','test')
        execute(root,'p5_foley','--run',name,'--split','test','--evaluate')
    execute(root,'quality_report')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--train',action='store_true')
    parser.add_argument('--stability',action='store_true')
    parser.add_argument('--render',action='store_true')
    args=parser.parse_args()
    dest=args.out.resolve()
    if dest.exists():parser.error('Select a new output folder.')
    dest.mkdir(parents=True)
    shutil.copytree(CODE/'planning',dest/'planning')
    shutil.copytree(CODE/'data/raw_keypoints',dest/'data/raw_keypoints')
    execute(dest,'audit','--check','keypoints','--require','final')
    execute(dest,'p1_2_post_processing')
    for f in ['xyz','velocity','travel']:
        execute(dest,'p2_create_dataset','--features',f)
    models=[m[0] for m in RUNS]
    if args.train:
        for name,f,m,weighted in RUNS:
            execute(dest,'p3_train_mlp','--run',name,'--features',f,'--model',m,
                    *(['--balanced'] if weighted else []))
    else:
        copy_models(CODE,dest,models)
        for file in ('freeze.json','foley_freeze.json'):
            shutil.copy2(CODE/'runs'/file,dest/'runs'/file)
    execute(dest,'p4_predict','--run',*models,'--split','val')
    if args.stability:execute(dest,'stability')
    execute(dest,'p4_predict','--run',*FINAL,'--freeze','--foley-config','config/sync_candidate.json')
    execute(dest,'p1_2_post_processing','--split','test')
    score(dest)
    # Reuse the same weights and split. The relaxed detector is an exploratory replay.
    alt=dest/'recovery'
    shutil.copytree(CODE/'planning',alt/'planning')
    shutil.copytree(CODE/'studies/recovery/data/raw_keypoints',alt/'data/raw_keypoints')
    copy_models(dest,alt,FINAL)
    for file in ['freeze.json','foley_freeze.json']:
        shutil.copy2(dest/'runs'/file,alt/'runs'/file)
    execute(alt,'p1_2_post_processing','--split','test')
    score(alt)
    if args.render:
        execute(dest,'submit_demo','--skeleton','--recovery',str(alt))
    print('Results:',dest)


if __name__=='__main__':main()
