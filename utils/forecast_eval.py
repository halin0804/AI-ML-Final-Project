"""Labels for training and post-hoc evaluation. Never imported by the streaming predictor."""
from dataclasses import dataclass
import numpy as np

from .foley_eval import match
from .forecast import KINDS, HORIZON, TOL

UNCERTAIN_GUARD = .12


@dataclass
class Targets:
    reference: list
    eligible: np.ndarray
    binary: np.ndarray
    train_mask: np.ndarray
    uncertain_n: int
    outside_n: int


def make_targets(t, first, last, rows):
    """Use reference PTS only for supervision and accounting, never as a model input."""
    if not 0 <= first <= last < len(t):
        raise ValueError('Check review coverage')
    clear, uncertain = ([[] for _ in KINDS] for _ in range(2))
    outside = 0
    for row in rows:
        kind = row['event_type']
        if kind == 'rustle':
            continue
        if kind in ('step_left','step_right'):
            kind = 'step'
        j = KINDS.index(kind)
        i = int(row['onset_frame_0based'])
        if not 0 <= i < len(t) or abs(float(row['onset_sec'])-t[i]) > .002:
            raise ValueError('Reference frame disagrees with PTS')
        if not first <= i <= last:
            outside += 1
            continue
        if row['uncertain'] not in ('0','1'):
            raise ValueError('Uncertainty flag must be 0 or 1')
        entry = uncertain if row['uncertain']=='1' else clear
        if t[i] in clear[j]+uncertain[j]:
            raise ValueError('Duplicate contact')
        entry[j].append(float(t[i]))
    forecast = t + HORIZON
    # Censor alarms whose target is unobservable. Retain even unforecastable early references.
    covered = (t >= t[first]) & (forecast <= t[last] + TOL + 1e-9)
    eligible = np.repeat(covered[:,None],len(KINDS),axis=1)
    binary = np.zeros_like(eligible)
    for j in range(len(KINDS)):
        for r in uncertain[j]:
            eligible[:,j] &= np.abs(forecast-r) > UNCERTAIN_GUARD+1e-9
        for r in clear[j]:
            if any(abs(r-u) <= UNCERTAIN_GUARD+TOL for u in uncertain[j]):
                raise ValueError('Overlapping clear and uncertain contact regions')
            binary[:,j] |= np.abs(forecast-r) <= TOL+1e-9
    # Only fully observed future windows are used for learning.
    mask = eligible & ((forecast[:,None]+TOL) <= t[last]+1e-9)
    return Targets(clear,eligible,binary,mask,sum(map(len,uncertain)),outside)


def score_events(clip, events):
    """Count each unmatched in-scope alarm and every missed clear event, including warm-up."""
    out = []
    for j,kind in enumerate(KINDS):
        truth = clip.targets.reference[j]
        predictions = []
        for e in events:
            if e['event_type'] != kind:
                continue
            d, p = e['decision_sec'], e['predicted_sec']
            i = int(np.searchsorted(clip.t,d))
            if i >= len(clip.t) or abs(clip.t[i]-d)>1e-8 or abs((p-d)-HORIZON)>1e-8:
                raise ValueError('Alarm does not use a source decision PTS and the fixed horizon')
            if clip.targets.eligible[i,j]:
                predictions.append(e)
        pairs = match(truth,[e['predicted_sec'] for e in predictions],TOL)
        by_prediction = {p:r for r,p in pairs}
        paired = {r for r,p in pairs}
        def record(status, ref='', decision='', predicted='', score='', lead='', error=''):
            out.append(dict(clip_id=clip.cid,event_type=kind,status=status,
                            reference_sec=ref,decision_sec=decision,predicted_sec=predicted,
                            score=score,lead_ms=lead,error_ms=error))
        for e in predictions:
            d,p,s = e['decision_sec'],e['predicted_sec'],e['score']
            if p in by_prediction:
                ref = by_prediction[p]
                if d >= ref:
                    raise ValueError('Post-contact alarm cannot be an anticipation hit')
                record('TP',ref,d,p,s,round(1000*(ref-d),5),round(1000*(p-ref),5))
            else:
                record('FP',decision=d,predicted=p,score=s)
        for ref in truth:
            if ref not in paired:
                record('FN',ref)
    return out


def summarize(records):
    matched = [r for r in records if r['status']=='TP']
    tp = len(matched)
    fp = sum(r['status']=='FP' for r in records)
    fn = sum(r['status']=='FN' for r in records)
    leads = [r['lead_ms'] for r in matched]
    errors = [r['error_ms'] for r in matched]
    return dict(reference=tp+fn,tp=tp,fp=fp,fn=fn,
                precision=tp/(tp+fp) if tp+fp else None, recall=tp/(tp+fn) if tp+fn else None,
                f1=2*tp/(2*tp+fp+fn) if tp+fp+fn else None,
                mean_lead_ms=float(np.mean(leads)) if tp else None,
                min_lead_ms=min(leads) if tp else None, max_lead_ms=max(leads) if tp else None,
                matched_mae_ms=float(np.mean(np.abs(errors))) if tp else None)
