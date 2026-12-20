"""Audit the MP4 audio track against p5 PCM. Correlation uses the known waveform."""
from pathlib import Path
import subprocess

import numpy as np
from scipy.signal import correlate

from .foley import SR
from .foley_eval import HITS, evaluate, summarize

RADIUS = round(.120 * SR)
TEMPLATE = round(.040 * SR)
MIN_CORRELATION = .65
MIN_MARGIN = .04


def _decode(mp4):
    # Preserve track offsets. Align sample zero to the first displayed video timestamp.
    video_start = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=start_time", "-of", "default=nw=1:nk=1", str(mp4)], text=True).strip()
    if not video_start:
        raise ValueError(f"No video stream in {mp4}")
    start = float(video_start) if video_start != "N/A" else 0.
    raw = subprocess.check_output([
        "ffmpeg", "-nostdin", "-v", "error", "-copyts", "-i", str(mp4),
        "-map", "0:a:0", "-af", f"asetpts=PTS-({start:.9f})/TB,aresample={SR}:first_pts=0",
        "-ac", "1", "-f", "f32le", "pipe:1"])
    decoded = np.frombuffer(raw, dtype="<f4")
    if not len(decoded) or not np.isfinite(decoded).all():
        raise ValueError("Empty or invalid decoded audio")
    return decoded


def _align(decoded, expected, at):
    """Normalized correlation. Reject silent, weak and repeating/ambiguous templates."""
    n = len(expected)
    result = dict(shift_samples=None, shift_ms=None, correlation=None, margin=None)
    if n < SR // 200 or np.max(abs(expected)) < 1e-4:
        return dict(**result, status="insufficient_reference")
    lo, hi = at - RADIUS, at + n + RADIUS
    if lo >= len(decoded) or hi <= 0:
        return dict(**result, status="outside_track")
    y = np.zeros(n + 2*RADIUS)
    begin, end = max(lo, 0), min(hi, len(decoded))
    y[begin-lo:end-lo] = decoded[begin:end]
    energy = np.cumsum(np.r_[0., y*y])
    local = energy[n:] - energy[:-n]
    norm = np.sum(expected**2)
    # Ignore near-silence instead of amplifying codec residue to unit energy.
    score = correlate(y, expected, mode="valid", method="fft")
    score /= np.sqrt(norm * np.maximum(local, norm*.01))
    peak = int(np.argmax(score))
    lag = peak - RADIUS
    outside = np.abs(np.arange(len(score)) - peak) > SR*.002
    result.update(correlation=float(score[peak]), margin=float(score[peak] - score[outside].max()))
    if score[peak] < MIN_CORRELATION:
        return dict(**result, status="weak_match")
    if result["margin"] < MIN_MARGIN:
        return dict(**result, status="ambiguous")
    if abs(lag) == RADIUS:
        return dict(**result, status="search_boundary")
    result.update(shift_samples=lag, shift_ms=1000*lag/SR, status="matched")
    return result


def verify(mp4: Path, plan: list[dict]) -> dict:
    """Check clip alignment and local transfer of known impact waveforms after muxing."""
    decoded = _decode(mp4)
    clips, shifts, reports = [], [], []
    for item in plan:
        start = int(item["start_sample"])
        pcm = np.asarray(item["pcm"], dtype=np.float64) / 32768
        if start < 0 or pcm.ndim != 1 or not len(pcm):
            raise ValueError("Expected a nonempty mono PCM segment and nonnegative start_sample")
        alignment = _align(decoded, pcm, start)
        rows = sorted((e for e in item["events"] if e["event_type"] in (*HITS, "step")),
                      key=lambda e: int(e["onset_sample"]))
        events, measurements = [], []
        for j, row in enumerate(rows):
            sample = int(row["onset_sample"])
            if sample < 0 or sample >= len(pcm):
                raise ValueError(f"Impact outside PCM segment in {item['clip_id']}")
            end = int(rows[j+1]["onset_sample"]) if j+1 < len(rows) else len(pcm)
            found = _align(decoded, pcm[sample:min(end, sample+TEMPLATE)], start+sample)
            local = None
            if found["status"] == "matched":
                loc = sample + found["shift_samples"]
                if 0 <= loc < len(pcm) and start+loc < len(decoded):
                    local = loc/SR
                    shifts.append(found["shift_ms"])
                    measurements.append(dict(event_type=row["event_type"], onset_sec=local))
                else:
                    found.update(status="outside_clip", shift_ms=None, shift_samples=None)
            events.append(dict(event_type=row["event_type"], scheduled_sec=sample/SR,
                               aligned_onset_sec=local, **found))

        reference = [r for r in item["reference"] if r["event_type"] in HITS]
        metrics = None
        if reference and len(measurements) == len(rows):
            metrics = evaluate(reference, measurements)
            metrics.pop("rustle")
            reports.append(dict(metrics, rustle=None))
        clips.append(dict(clip_id=item["clip_id"], start_sample=start, alignment=alignment,
                          events=events, reference_metrics=metrics,
                          has_impact_reference=bool(reference)))
    summary = dict(scheduled_impacts=sum(len(c["events"]) for c in clips),
                   verified_impacts=len(shifts), median_shift_ms=float(np.median(shifts)) if shifts else None,
                   max_abs_shift_ms=max(map(abs, shifts), default=None),
                   annotated_clips=len(reports), impacts=summarize(reports)["impacts"] if reports else None,
                   withheld_clips=[c["clip_id"] for c in clips if c["has_impact_reference"]
                                   and c["reference_metrics"] is None])
    return dict(method="Normalized correlation with known pre-encode PCM. Positive lag means later.",
                limits="Scheduled impact transfer diagnostic only. No blind detection or rustle timing.",
                sample_rate=SR, decoded_samples=len(decoded), search_ms=RADIUS*1000/SR,
                template_ms=TEMPLATE*1000/SR, min_correlation=MIN_CORRELATION,
                min_margin=MIN_MARGIN, tolerance_ms=2000/30, clips=clips, summary=summary)
