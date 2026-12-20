"""Reproduce the public, exploratory event study. Operates on copies, never personal tests."""
import argparse
from collections import defaultdict
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

from scripts.p1_2_post_processing import process
from utils.foley import ACTIONS, Settings, clap_gap, detect
from utils.foley_eval import annotations, evaluate, summarize
from utils.manifest import get_rows, read_csv, sha256, SPLITS

CODE = Path(__file__).resolve().parents[1]
MODEL = 'travel_weighted'
TOL = 2 / 30


def write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load(path):
    with np.load(path, allow_pickle=False) as z:
        return dict(z)


def check_pair(before, after):
    for key in ('clip_id', 'video_sha256', 'model_complexity', 'mediapipe_version',
                'time', 'duration', 'width', 'height'):
        if not np.array_equal(before[key], after[key]):
            raise ValueError('Two extractions differ in ' + key)
    if not before['smooth_landmarks'] or after['smooth_landmarks']:
        raise ValueError('Expected original smooth and alternate unsmoothed tracks')


def prepare(src, review, dest):
    rows = get_rows(('train','val'), src/'planning/manifest.csv')
    if len(rows) != 45 or any(r['split'] == 'test' for r in rows):
        raise ValueError('Use the 45 public development clips only')
    dest.mkdir(parents=True, exist_ok=False)
    shutil.copytree(src/'planning', dest/'planning')
    target = dest/'runs'/MODEL
    target.mkdir(parents=True)
    for name in ('config.json', 'best.pth'):
        shutil.copy2(src/'runs'/MODEL/name, target/name)
    for r in rows:
        name = r['clip_id'] + '.npz'
        process(src/'data/raw_keypoints'/name, dest/'data/processed'/name)
        process(review/'no_smoothing'/name, dest/'alternate'/name)
        check_pair(load(dest/'data/processed'/name), load(dest/'alternate'/name))
    subprocess.run([sys.executable, '-m', 'scripts.p4_predict', '--run', MODEL, '--split', 'val'],
                   env={**os.environ, 'HAR_FOLEY_ROOT': str(dest)}, check=True, cwd=CODE)
    return {r['clip_id']: r for r in rows}


def step_interval(source, events, window, time):
    """One type for both feet in this secondary timing-only analysis."""
    first, last = window
    if not 0 <= first <= last < len(time):
        raise ValueError('Invalid coverage window')
    def contact(frame):
        return dict(event_type='step_left', onset_sec=float(time[frame]))
    truth, pred = [], []
    for row in source:
        i = int(row['frame'])
        if not 0 <= i < len(time) or abs(time[i] - float(row['time_sec'])) > .002:
            raise ValueError('Step reference does not match frame PTS')
        if first <= i <= last:
            if int(row['uncertain']):
                raise ValueError('Do not include uncertain steps in a scoring interval')
            truth.append(contact(i))
    for event in events:
        i = event['onset_frame_0based']
        if first <= i <= last and event['event_type'] in ('step_left', 'step_right'):
            pred.append(dict(event_type='step_left', onset_sec=event['onset_sec']))
    return truth, pred


def trace(out, pose, probs, truth):
    ok = pose['reliable'].astype(bool)
    xy = pose['xy'] * [pose['width'], pose['height']]
    d3, d2 = (clap_gap(x, ok) for x in (pose['xyz'], xy))
    ref = {int(r['onset_frame_0based']) for r in truth}
    write_csv(out/'clap_trace.csv', [
        dict(frame=i, pts_sec=t, visual_ref=int(i in ref), p_clapping=probs[i, 3],
             gap_3d=d3[i], gap_image=d2[i]) for i, t in enumerate(pose['time'])])


def study(root, review, rows):
    refs, steps, stats = defaultdict(list), defaultdict(list), defaultdict(list)
    detail = []
    candidate = Settings(**json.loads((CODE/'config/sync_candidate.json').read_text()))
    for r in read_csv(root/'planning/events.csv') + read_csv(review/'references/clap_train.csv'):
        if r['clip_id'] in rows:
            refs[r['clip_id']].append(r)
    for r in read_csv(review/'references/steps.csv'):
        steps[r['clip_id']].append(r)
    intervals = {r['clip_id']: (int(r['first_inclusive']), int(r['last_inclusive']))
                 for r in read_csv(review/'references/step_windows.csv')}
    if set(intervals) != set(steps):
        raise ValueError('Missing step coverage records')
    out = root/'tables'
    out.mkdir()
    for cid in sorted(set(refs) | set(steps)):
        f = root/'data/processed'/(cid+'.npz')
        original, alternate = load(f), load(root/'alternate'/f.name)
        t = original['time']
        train = rows[cid]['split'] == 'train'
        is_step = cid in steps
        if train:
            if rows[cid]['action'] != 'Clapping':
                raise ValueError('Only auxiliary training claps can use a known action')
            probs = np.tile(np.eye(len(ACTIONS))[ACTIONS.index('Clapping')], (len(t), 1))
        else:
            prediction = load(root/'runs'/MODEL/'predictions'/f.name)
            if (str(prediction['processed_sha256']) != sha256(f)
                    or tuple(prediction['labels']) != ACTIONS
                    or not np.array_equal(prediction['time'], t)):
                raise ValueError('Mismatched model predictions')
            probs = prediction['probs']
        if cid == 'kth20':
            trace(out, original, probs, refs[cid])
        if is_step:
            settings = {'height': Settings(), 'side_peak': Settings(step_timing='side_peak')}
            groups = ('steps_val_pooled', rows[cid]['action']+'_val_pooled')
        else:
            settings = {space+'_'+timing: Settings(clap_space=space, clap_timing=timing)
                        for space in ('world', 'image') for timing in ('minimum', 'first')}
            if not train:
                settings['image_first_landing'] = candidate
            groups = (('clap_train_forced',) if train else
                      ('original_val', refs[cid][0]['event_type']+'_val'))
        for smoothing, pose in [('on', original), ('off', alternate)]:
            for method, cfg in settings.items():
                events, _, duration = detect(pose, probs, cfg)
                if is_step:
                    truth, pred = step_interval(steps[cid], events, intervals[cid], t)
                else:
                    truth, pred = annotations(refs[cid], t, duration), events
                report = evaluate(truth, pred, TOL)
                # One target family per clip. Withhold the entire family for ambiguity.
                excluded = bool(report['excluded_types'])
                if not excluded:
                    for group in groups:
                        stats[(group, smoothing, method)].append(report)
                detail.append(dict(clip_id=cid, group=groups[0], smoothing=smoothing,
                                   method=method, excluded=int(excluded),
                                   window=str(intervals[cid]) if is_step else 'full',
                                   ref_seconds=' '.join(f"{float(r['onset_sec']):.3f}" for r in truth),
                                   pred_seconds=' '.join(f"{r['onset_sec']:.3f}" for r in pred),
                                   **{k: '' if excluded else v for k,v in report['impacts'].items()}))
    totals = []
    for (group, smooth, method), scores in sorted(stats.items()):
        totals.append(dict(group=group, smoothing=smooth, method=method, clips=len(scores),
                           **summarize(scores)['impacts']))
    write_csv(out/'per_clip.csv', detail)
    write_csv(out/'summary.csv', totals)
    info = dict(study='exploratory, provisional AI visual references', time='scheduled WAV',
                tolerance_ms=TOL*1000, model=MODEL, classifier_track='always smoothed',
                step_scoring='windowed, side pooled', training_claps='action provided',
                weights_sha256=sha256(root/'runs'/MODEL/'best.pth'))
    (out/'method.json').write_text(json.dumps(info, indent=2)+'\n', encoding='utf-8')
    print(out)


def render_comparison(root, review):
    """Hold HAR predictions fixed. Change only the p5 event configuration."""
    env = {**os.environ, 'HAR_FOLEY_ROOT': str(root)}
    def run(module, *args):
        subprocess.run([sys.executable, '-m', 'scripts.'+module, *args],
                       env=env, cwd=CODE, check=True)
    for name, config in [('A_original', []), ('B_candidate', ['--config', 'config/sync_candidate.json'])]:
        shutil.copytree(root/'runs'/MODEL/'predictions', root/'runs'/name/'predictions')
        run('p5_foley', '--run', name, '--split', 'val', '--evaluate', *config)
    run('p6_render', '--run', 'B_candidate', '--compare-to', 'A_original',
        '--skeleton', '--name', 'Timing_AB', '--step-review', str(review/'references'))
    run('clap_replay', '--root', str(root), '--out', str(root/'renders/Clap_AB.mp4'))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, default=CODE)
    p.add_argument('--review', type=Path, default=CODE/'studies/sync')
    p.add_argument('--out', type=Path, default=CODE/'private/sync')
    p.add_argument('--render', action='store_true', help='Render both validation previews')
    args = p.parse_args()
    dest = args.out.resolve()
    if dest.exists():
        p.error('Choose a new output directory')
    rows = prepare(args.source.resolve(), args.review.resolve(), dest)
    study(dest, args.review.resolve(), rows)
    if args.render:
        render_comparison(dest, args.review.resolve())


if __name__ == '__main__':
    main()
