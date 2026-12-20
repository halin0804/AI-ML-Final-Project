"""Rebuild the separate cropped follow-up demo from public pose and motion traces."""
import argparse
import shutil
from pathlib import Path
from scripts.replay import CODE, FINAL, copy_models, execute


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--analysis-only', action='store_true')
    args = parser.parse_args()
    dest = args.out.resolve()
    dest.mkdir(parents=True, exist_ok=False)
    study = CODE / 'studies/retakes'
    for trace in study.glob('*_flow.csv'):
        shutil.copy2(trace, dest)
    for stage in ('A', 'B'):
        run = dest / stage
        original = CODE if stage == 'A' else CODE / 'studies/recovery'
        shutil.copytree(CODE / 'planning', run / 'planning')
        shutil.copy2(study / 'manifest.csv', run / 'planning')
        raw = run / 'data/raw_keypoints'
        raw.mkdir(parents=True)
        for cid in ('T03','T04','T05','T06','T07'):
            src = original / 'data/raw_keypoints' if cid in ('T03','T05') else study / stage
            shutil.copy2(src / (cid + '.npz'), raw)
        copy_models(CODE, run, FINAL)
        for f in ('freeze.json','foley_freeze.json'):
            shutil.copy2(CODE / 'runs' / f, run / 'runs')
        execute(run, 'p1_2_post_processing', '--split', 'test')
        execute(run, 'p4_predict', '--run', *FINAL, '--split', 'test')
        for model in FINAL:
            execute(run, 'p5_foley', '--run', model, '--split', 'test')
        execute(run, 'quality_report')
    if not args.analysis_only:
        execute(CODE, 'retake_demo', '--analysis', str(dest), '--out', str(dest / 'Foley_Demo.mp4'))


if __name__ == '__main__':
    main()
