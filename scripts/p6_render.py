"""Render an English annotated preview or a test-only MP4 from p4 and p5 outputs."""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import subprocess
import tempfile

from matplotlib import get_data_path
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from scipy.io import wavfile

from scripts.p1_create_raw_keypoints import rgb_frames, probe
from utils.foley import SR
from utils.foley_eval import annotations
from utils.manifest import ROOT, LABELS, SPLITS, get_rows, safe_id, read_csv, sha256

W, H, FPS = 1280, 720, 30
BG, WHITE, MUTED, LINE = "#000000", "#FFFFFF", "#B7BBC2", "#393C41"
MINT, AMBER, RED, BLUE = "#5DE2C0", "#FFD293", "#FF9085", "#82BBFF"
BONES = [(11,12),(11,13),(13,15),(15,19),(12,14),(14,16),(16,20),
         (11,23),(12,24),(23,24),(23,25),(24,26),(25,27),(26,28),
         (27,29),(28,30),(29,31),(30,32),(27,31),(28,32)]


@lru_cache(maxsize=32)
def font(size, bold):
    import os
    folder = Path(os.environ.get("PAPERLOGY_DIR", str(Path.home() / "Library/Fonts")))
    for ext in ("ttf","otf"):
        face = folder / (("Paperlogy-7Bold" if bold else "Paperlogy-5Medium")+"."+ext)
        if face.is_file():
            return ImageFont.truetype(str(face),size)
    path = Path(get_data_path()) / "fonts/ttf"
    return ImageFont.truetype(str(path / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")), size)


def text(draw, x, y, value, size=20, color=WHITE, bold=False, right=False):
    draw.text((x, y), str(value).replace("_", " "), fill=color, font=font(size, bold),
              anchor="rm" if right else "lm")


def skeleton(pose, idx):
    w, h = int(pose["width"]), int(pose["height"])
    scale = 2 * min(780/w, 476/h)
    image = Image.new("RGB", (round(w*scale), round(h*scale)), "#000000")
    draw = ImageDraw.Draw(image)
    p = pose["xy"][idx] * image.size
    present = np.isfinite(p).all(1)
    valid = pose["reliable"][idx] & present
    if not present.any():
        text(draw, image.width//2-195, image.height//2, "Pose unavailable", 44, MUTED)
    if present[[0, 11, 12]].all():
        neck = (p[11] + p[12]) / 2
        draw.line([tuple(neck), tuple(p[0])], fill=LINE, width=7)
    # Faint bones show low-visibility estimates. The contact gate uses reliable points only.
    for a, b in BONES:
        if present[a] and present[b]:
            good = valid[a] and valid[b]
            color = (BLUE if b % 2 else MINT) if good else "#526980"
            draw.line([tuple(p[a]), tuple(p[b])], fill=color, width=10 if good else 6)
    for j in [0, *range(11,17), 19, 20, *range(23,33)]:
        if present[j]:
            x, y = p[j]
            r = 22 if j == 0 else 9
            draw.ellipse((x-r,y-r,x+r,y+r), fill=WHITE if valid[j] else "#7188A0")
    return image


def title(prob):
    return LABELS[int(prob.argmax())] if prob.sum() > 0 else "Unclassified"


def frame(item, idx, now, image, counter, total, demo):
    canvas = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(canvas)
    mode = "TEST" if demo else "DEVELOPMENT PREVIEW"
    if "comparison" in item:
        model_label = {"baseline":"BASELINE MLP", "travel_weighted":"WEIGHTED MLP + HIP SPEED",
                       "A_original":"A   /   ORIGINAL TIMING", "B_candidate":"B   /   REVISED TIMING"}
        mode = "VALIDATION   /   " + model_label.get(item["comparison"], item["comparison"].upper()[:22])
    text(d, 44, 40, "MOTION  /  FOLEY", 23, WHITE, True)
    text(d, 823, 40, mode, 17, MINT, True, True)
    text(d, 1234, 40, f"{counter:02d}   /   {total:02d}", 19, MUTED, True, True)
    im = ImageOps.contain(image, (780, 476))
    canvas.paste(im, (44+(780-im.width)//2, 77+(476-im.height)//2))
    left, right = 867, 1234
    prob = item["probs"][idx]
    pred, truth = item["label"], item["truth"]
    wrong = truth and truth != pred
    text(d, left, 91, "MANUAL PILOT" if item["pilot"] else "CLIP PREDICTION", 17, MUTED, True)
    if not item["pilot"]:
        text(d, right, 91, f'{item["confidence"]:.0%}', 18, RED if wrong else MINT, True, True)
    text(d, left, 140, pred, 36, RED if wrong else WHITE, True)
    text(d, left, 186, ("Reference    " + truth) if truth else "Unscored clip",
         21, RED if wrong else MUTED)
    d.line((left, 225, right, 225), fill=LINE, width=2)
    text(d, left, 263, "FRAME SCORES" if not item["pilot"] else "CONTACT CHECK", 17, MUTED, True)
    if item["pilot"]:
        text(d, left, 316, "Manual action label", 21, WHITE)
        text(d, left, 353, "No classifier scores", 21, MUTED)
    else:
        for j, (name, p) in enumerate(zip(LABELS, prob)):
            y = 308 + 47*j
            col = MINT if name == title(prob) else MUTED
            text(d, left, y, name, 18, col, name == title(prob))
            d.line((1028,y,1155,y), fill=LINE, width=7)
            if p > 0:
                d.line((1028,y,1028+int(p*127),y), fill=col, width=7)
            text(d, right, y, f"{p:.0%}" if prob.sum() else "-", 18, col, right=True)
    if "comparison" in item:
        text(d, 823, 582, item["clip_id"], 17, MUTED, False, True)
    if item["video"] is None:
        text(d, 205, 582, "Faint joints indicate low visibility", 16, MUTED)
    cue = ""
    for e in item["events"]:
        start = float(e["onset_sec"])
        stop = float(e["offset_sec"]) if e["offset_sec"] else start + .2
        if start <= now < stop:
            cue = e["event_type"].replace("step_left","left step").replace("step_right","right step")
    text(d, 44, 582, f"{now:05.2f} s", 20, WHITE, True)
    text(d, right, 582, cue.upper(), 21, AMBER, True, True)
    x0, x1 = 195, 1234
    def x(t):
        return x0 + round((x1-x0) * np.clip(float(t)/item["duration"], 0, 1))
    for y, name, rows, color in ((625,"Reference",item.get("step_marks", item["reference"]),BLUE),
                                  (670,"Sound",item["events"],AMBER)):
        ai = name == "Reference" and item.get("comparison") in ("A_original", "B_candidate")
        text(d, 44, y, "AI marks" if ai else name, 19, color, True)
        d.line((x0,y,x1,y), LINE, 2)
        if name == "Reference" and "step_marks" in item:
            text(d, 44, y+19, "Pooled steps", 13, MUTED)
            left_edge, right_edge = item["mark_window"]
            d.line((x(left_edge),y,x(right_edge),y), BLUE, 2)
        if any(str(e.get("uncertain","")).lower() in ("true","1","yes","y") for e in rows):
            text(d, 44, y+19, "Partial marks", 13, MUTED)
        if not rows and name == "Reference":
            text(d, 44, y+19, "Unmarked", 13, MUTED)
        for e in rows:
            if str(e.get("uncertain", "")).lower() in ("true","1","yes","y"):
                continue
            a = x(e["onset_sec"])
            if e.get("offset_sec"):
                d.line((a, y, x(e["offset_sec"]), y), color, 10)
            else:
                d.line((a,y-12,a,y+12), color, 5)
    d.line((x(now),604,x(now),690), WHITE, 2)
    return canvas


def prepare(run, cid, row, refs, video, demo, use_skeleton):
    f = run / "foley" / cid
    meta = json.loads((f / "metadata.json").read_text())
    pilot = meta["mode"] == "pilot"
    if demo and (pilot or row.get("split") != "test" or use_skeleton):
        raise ValueError("Use unseen originals with classifier output for --demo")
    pose_path = ROOT / "data/processed" / (cid + ".npz")
    if sha256(pose_path) != meta["pose_sha256"]:
        raise ValueError(f"{cid}: pose changed. Run p4 and p5 again.")
    with np.load(pose_path) as z:
        pose = {k: z[k] for k in ("time", "xy", "width", "height", "reliable", "duration", "video_sha256")}
    if not use_skeleton:
        video = video or ROOT / "data/raw_videos" / row.get("local_filename", "")
        if not video.is_file() or sha256(video) != str(pose["video_sha256"]):
            raise ValueError(f"{cid}: original video missing or changed. Supply --video or use --skeleton.")
    if pilot:
        probs, pred = np.zeros((len(pose["time"]), 5)), meta["pilot_action"]
    else:
        path = run / "predictions" / (cid + ".npz")
        if sha256(path) != meta["prediction_sha256"]:
            raise ValueError(f"{cid}: re-run p5 after p4")
        with np.load(path) as npz:
            probs, pred = npz["probs"], title(npz["video_probs"])
            confidence = float(npz["video_probs"].max())
            if demo:
                freeze = json.loads((run.parent / "freeze.json").read_text())
                if freeze.get(run.name) != str(npz["model_signature"]):
                    raise ValueError("Predictions do not match frozen model")
                lock = json.loads((run.parent / "test_inputs.json").read_text())
                if (lock["split_map"].get(cid) != [row["action"], "test", row["source_group_id"]]
                        or lock["identities"][cid]["video_sha256"] != str(pose["video_sha256"])):
                    raise ValueError("Clip outside saved test evaluation")
    rate, pcm = wavfile.read(f / "audio.wav")
    duration = float(pose["duration"])
    if rate != SR or pcm.ndim != 1 or abs(len(pcm)-round(duration*SR)) > 1:
        raise ValueError(f"{cid}: inconsistent audio")
    reference = annotations([r for r in refs if r["clip_id"] == cid], pose["time"], duration)
    return dict(clip_id=cid, pose=pose, pcm=pcm, probs=probs, label=pred, pilot=pilot,
                confidence=None if pilot else confidence,
                truth=row.get("action", ""), reference=reference, events=read_csv(f / "events.csv"),
                duration=duration, video=None if use_skeleton else video, frames=round(duration*FPS))


def check_demo(items):
    n = sum(i["frames"] for i in items)
    if not 60*FPS <= n <= 180*FPS:
        raise ValueError(f"{n/FPS:.2f} s outside 60-180 s. Select different --clip IDs.")
    if set(i["truth"] for i in items) != set(LABELS):
        raise ValueError("Demo must show every class")
    if not any(i["label"] in LABELS and i["label"] != i["truth"] for i in items):
        raise ValueError("No genuine classification error. Preserve these results. Report any new challenge set separately.")


def images(item):
    t, src = item["pose"]["time"], item["video"]
    stream = rgb_frames(src, probe(src)["transfer"]) if src else None
    previous = -1
    try:
        for j in range(item["frames"]):
            now = j / FPS
            # Nearest displayed sample on the original time axis, including VFR.
            idx = int(np.argmin(abs(t-now)))
            if stream:
                while previous < idx:
                    image = Image.fromarray(next(stream))
                    previous += 1
            else:
                image = skeleton(item["pose"], idx)
            yield idx, now, image
    finally:
        if stream:
            stream.close()


def export(items, output, demo=False):
    from utils.decoded import verify
    output.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.zeros(sum(i["frames"] for i in items) * (SR//FPS), dtype=np.int16)
    offset = 0
    for item in items:
        item["start_sample"] = offset
        n = item["frames"] * (SR//FPS)
        take = min(n, len(item["pcm"]))
        pcm[offset:offset+take] = item["pcm"][:take]
        offset += n
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        wav = Path(temp) / "mix.wav"
        mp4 = Path(temp) / "movie.mp4"
        wavfile.write(wav, SR, pcm)
        command = ["ffmpeg","-v","error","-nostdin","-f","rawvideo","-pix_fmt","rgb24",
                   "-s",f"{W}x{H}","-r",str(FPS),"-i","-","-i",str(wav),"-map","0:v",
                   "-map","1:a","-c:v","libx264","-preset","veryfast","-crf","17","-pix_fmt",
                   "yuv420p","-c:a","aac","-b:a","192k","-movflags","+faststart",str(mp4)]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
            for k, item in enumerate(items, 1):
                shot = round(item["frames"]/2)
                if item["events"]:
                    shot = min(item["frames"]-1, round(float(item["events"][0]["onset_sec"])*FPS+.5))
                for j, (idx, now, image) in enumerate(images(item)):
                    im = frame(item, idx, now, image, k, len(items), demo)
                    proc.stdin.write(im.tobytes())
                    if j == shot:
                        suffix = item.get("comparison","") + "_" + item["clip_id"]
                        im.save(output.with_name(output.stem + "_" + suffix.lstrip("_") + ".png"))
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("FFmpeg export failed")
        if "comparison" in items[0]:
            # A repeated validation clip never counts twice for an overall metric.
            info = {"comparisons": {}}
            for key in dict.fromkeys(i["comparison"] for i in items):
                info["comparisons"][key] = verify(mp4, [i for i in items if i["comparison"] == key])
            info["summary"] = {k:v["summary"] for k,v in info["comparisons"].items()}
        else:
            info = verify(mp4, items)
        info["duration_sec"] = len(pcm)/SR
        info["demo"] = demo
        mp4.replace(output)
        output.with_suffix(".json").write_text(json.dumps(info, indent=2, allow_nan=False)+"\n")
    print(output, f'{len(pcm)/SR:.2f} s', info["summary"])


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--run", required=True)
    a.add_argument("--clip", nargs="+")
    a.add_argument("--video", type=Path, help="Original video of one pilot")
    a.add_argument("--skeleton", action="store_true")
    a.add_argument("--demo", action="store_true", help="Use test clips with submission checks")
    a.add_argument("--name", help="Output stem, written in renders/")
    a.add_argument("--compare-to", help="Pair all validation clips with another run (preview only)")
    a.add_argument("--step-review", type=Path, help="Display provisional pooled step marks in a validation comparison")
    args = a.parse_args()
    if args.compare_to and (args.demo or args.clip or args.video or args.compare_to == args.run):
        a.error("Compare two distinct runs on the full validation split only")
    if args.step_review and not args.compare_to:
        a.error("Provisional step marks are for validation comparisons only")
    if args.video and (not args.clip or len(args.clip) != 1 or args.demo or args.skeleton):
        a.error("--video needs one development --clip and no --skeleton")
    rows = {r["clip_id"]:r for r in get_rows(SPLITS)}
    ids = args.clip or [k for k,v in rows.items() if args.demo and v["split"] == "test"]
    if args.compare_to:
        ids = [k for k,v in rows.items() if v["split"] == "val"]
    if not ids or len(ids) != len(set(ids)):
        a.error("Provide distinct --clip IDs or --demo with ready test clips")
    run = ROOT / "runs" / safe_id(args.run)
    refs = read_csv(ROOT / "planning/events.csv")
    items = [prepare(run, safe_id(cid), rows.get(cid, {}), refs, args.video,
                     args.demo, args.skeleton) for cid in ids]
    if args.compare_to:
        before = ROOT / "runs" / safe_id(args.compare_to)
        pairs = []
        for cid, item in zip(ids, items):
            first = prepare(before, cid, rows[cid], refs, None, False, args.skeleton)
            pairs.extend([dict(first, comparison=before.name), dict(item, comparison=run.name)])
        items = pairs
    if args.step_review:
        # Display only. Never substitute pooled estimates for side-specific annotations.
        bounds = {r["clip_id"]: (int(r["first_inclusive"]), int(r["last_inclusive"]))
                  for r in read_csv(args.step_review/"step_windows.csv")}
        marks = read_csv(args.step_review/"steps.csv")
        for item in items:
            cid = item["clip_id"]
            if cid not in bounds:
                continue
            lo, hi = bounds[cid]
            pts = item["pose"]["time"]
            item["mark_window"] = pts[lo], pts[hi]
            item["step_marks"] = [dict(onset_sec=pts[int(r["frame"])]) for r in marks
                                  if r["clip_id"] == cid and r["uncertain"] == "0"
                                  and lo <= int(r["frame"]) <= hi]
    if args.demo:
        check_demo(items)
    name = safe_id(args.name or ("demo" if args.demo else "preview"))
    export(items, ROOT / "renders" / run.name / (name+".mp4"), args.demo)


if __name__ == "__main__":
    main()
