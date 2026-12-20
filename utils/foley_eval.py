"""Match like events within each clip. Missing denominators stay undefined."""
from math import isfinite
from statistics import mean, median

HITS = ("clap", "step_left", "step_right", "landing")
TYPES = HITS + ("rustle",)


def _uncertain(row):
    flag = str(row.get("uncertain", "")).strip().lower()
    if flag in {"0", "no", "false", "n", ""}:
        return False
    if flag in {"1", "yes", "true", "y"}:
        return True
    raise ValueError(f"Unknown uncertain flag {flag!r}")


def _check(row):
    if row["event_type"] not in TYPES:
        raise ValueError(f"Unknown event type {row['event_type']}")
    if _uncertain(row):
        return
    start = float(row["onset_sec"])
    if not isfinite(start) or start < 0:
        raise ValueError("Invalid onset time")
    if row["event_type"] == "rustle":
        end = float(row["offset_sec"])
        if not isfinite(end) or end <= start:
            raise ValueError("Rustle needs a later offset")


def annotations(rows, t, duration):
    """Allow seconds or zero-based frame indices. Reject inconsistent labels."""
    result = []
    for source in rows:
        row = source.copy()
        if not _uncertain(row):
            for when in (("onset", "offset") if row["event_type"] == "rustle" else ("onset",)):
                frame = row.get(f"{when}_frame_0based", "")
                value = row.get(f"{when}_sec", "")
                if frame != "":
                    n = int(frame)
                    if not 0 <= n < len(t):
                        raise ValueError(f"Annotation frame outside clip: {n}")
                    if value != "" and abs(float(value) - t[n]) > .002:
                        raise ValueError(f"Frame and seconds disagree: {row}")
                    value = t[n]
                if value == "" or float(value) > duration:
                    raise ValueError(f"Check {when} time: {row}")
                row[f"{when}_sec"] = float(value)
        _check(row)
        result.append(row)
    return result


def match(reference, predicted, tolerance):
    """Chronological DP. Maximize matches first and minimize total absolute error next."""
    prev = [(0, 0, ()) for _ in range(len(predicted)+1)]
    for r in sorted(reference):
        curr = [prev[0]]
        for j, p in enumerate(sorted(predicted)):
            best = max(curr[-1], prev[j+1])
            error = abs(p-r)
            if error <= tolerance + 1e-12:
                count, score, pairs = prev[j]
                best = max(best, (count+1, score-error, pairs+((r, p),)))
            curr.append(best)
        prev = curr
    return prev[-1][2]


def _ratio(a, b):
    return a/b if b else None


def _stats(tp, fp, fn, errors, duplicates):
    return dict(tp=tp, fp=fp, fn=fn, duplicate_candidates=duplicates,
                precision=_ratio(tp, tp+fp), recall=_ratio(tp, tp+fn),
                f1=_ratio(2*tp, 2*tp+fp+fn),
                mae_ms=mean(map(abs, errors)) if errors else None,
                median_abs_ms=median(map(abs, errors)) if errors else None,
                bias_ms=mean(errors) if errors else None)


def _hits(truth, guesses, tolerance):
    pairs = match(truth, guesses, tolerance)
    errors = [1000*(p-r) for r, p in pairs]
    nearby = sum(any(abs(p-r) <= tolerance+1e-12 for r in truth) for p in guesses)
    tp = len(pairs)
    return dict(**_stats(tp, len(guesses)-tp, len(truth)-tp, errors, nearby-tp),
                pairs=[dict(ref_sec=r, pred_sec=p, error_ms=e)
                       for (r, p), e in zip(pairs, errors)])


def _total(groups):
    errors = [pair["error_ms"] for group in groups for pair in group["pairs"]]
    return _stats(sum(g["tp"] for g in groups), sum(g["fp"] for g in groups),
                  sum(g["fn"] for g in groups), errors,
                  sum(g["duplicate_candidates"] for g in groups))


def _rustle(truth, guesses):
    # Sweep interval boundaries. Overlaps within a track count once.
    edges = []
    for side, rows in enumerate((truth, guesses)):
        for row in rows:
            if row["event_type"] == "rustle":
                edges += [(float(row["onset_sec"]), side, 1), (float(row["offset_sec"]), side, -1)]
    active, intersection, union, last = [0, 0], 0., 0., 0.
    for t, side, delta in sorted(edges):
        if any(active):
            union += t-last
        if all(active):
            intersection += t-last
        active[side] += delta
        last = t
    return dict(intersection_sec=intersection, union_sec=union, iou=_ratio(intersection, union))


def evaluate(reference, prediction, tolerance=2/30):
    """One fully annotated clip, times in seconds. Positive bias means late playback."""
    if not isfinite(tolerance) or tolerance < 0:
        raise ValueError("Use a non-negative tolerance in seconds")
    for row in [*reference, *prediction]:
        _check(row)
    excluded = {r["event_type"] for r in reference if _uncertain(r)}
    scores = {}
    for kind in HITS:
        if kind not in excluded:
            times = [[float(r["onset_sec"]) for r in rows if r["event_type"] == kind]
                     for rows in (reference, prediction)]
            scores[kind] = _hits(*times, tolerance)
    cloth = None if "rustle" in excluded else _rustle(reference, prediction)
    return dict(tolerance_ms=tolerance*1000, excluded_types=sorted(excluded),
                per_type=scores, impacts=_total(list(scores.values())), rustle=cloth)


def summarize(results):
    groups = [g for r in results for g in r["per_type"].values()]
    intersection = sum(r["rustle"]["intersection_sec"] for r in results if r["rustle"])
    union = sum(r["rustle"]["union_sec"] for r in results if r["rustle"])
    return dict(annotated_clips=len(results), impacts=_total(groups),
                rustle=dict(iou=_ratio(intersection, union), union_sec=union,
                            intersection_sec=intersection))
