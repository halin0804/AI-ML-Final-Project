"""Render paired test-only passes, preserving the decisions and source timestamps."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scripts import p6_render as p6
from scripts.p6_render import text, MINT, RED, MUTED, BLUE, AMBER, BG, WHITE, LINE, BONES
from utils.manifest import ROOT, LABELS, get_rows, read_csv


def display(item, idx, now, image, counter, total, demo):
    dimg = Image.new("RGB",(1280,720),BG)
    draw=ImageDraw.Draw(dimg)
    def t(x,y,s,n=18,color=WHITE,bold=False,right=False):
        text(draw,x,y,s,n,color,bold,right)
    cid=item["clip_id"]
    p=item["probs"][idx]
    has=p.sum()>0
    track=item["pose"]
    good=track["reliable"][idx]
    label=item["label"]
    valid=label in LABELS
    col=(MINT if label==item["truth"] else RED) if valid else AMBER
    t(34,37,"MOTION   /   FOLEY",24,WHITE,True)
    t(335,37,item["pass_title"],18,MINT,True)
    t(1245,37,f'{cid}     /     {counter:02d}  of  {total:02d}',17,MUTED,True,True)
    draw.line((34,70,1246,70),LINE,2)
    size=(792,480)
    # T04 and both gait retakes already have chair-free model inputs.
    # For the two upper-body shots, reframe only the displayed image.
    bounds = item.get('display_bounds') if item['video'] is not None else None
    if bounds:
        x0, y0, x1, y1 = bounds
        image = image.crop((round(x0*image.width),round(y0*image.height),
                            round(x1*image.width),round(y1*image.height)))
    im=ImageOps.contain(image,size)
    xx=34+(size[0]-im.width)//2
    yy=84+(size[1]-im.height)//2
    if item["video"] is not None and item.get("overlay"):
        pen=ImageDraw.Draw(im,"RGBA")
        pts=track["xy"][idx]*im.size
        if bounds:
            pts = (track["xy"][idx] - (x0,y0)) / (x1-x0,y1-y0) * im.size
        good=good & np.all((pts>=0) & (pts<im.size),axis=1)
        for a,b in BONES:
            if good[a] and good[b]:
                pen.line([tuple(pts[a]),tuple(pts[b])],fill=(13,32,56,120),width=5)
                pen.line([tuple(pts[a]),tuple(pts[b])],fill=(95,251,203,202),width=2)
        for j in range(11,33):
            if good[j]:
                x,y=pts[j]
                pen.ellipse((x-3,y-3,x+3,y+3),fill="white",outline=BG)
    dimg.paste(im,(xx,yy))
    x=856
    t(x,106,"CLIP PREDICTION",16,MUTED,True)
    t(1245,106,f'{item["confidence"]:.1%}' if valid else 'NO WINDOW',17,col,True,True)
    t(x,151,label,34,col,True)
    t(x,199,"Reference     "+item["truth"],21,WHITE)
    t(x,237,("Correct" if col==MINT else "Misclassified") if valid else "No valid 1 s sequence",18,col,True)
    draw.line((x,265,1246,265),LINE,2)
    t(x,296,"FRAME SCORES",16,MUTED,True)
    for k,(kind,value) in enumerate(zip(LABELS,p)):
        y=338+k*43
        color=MINT if has and k==p.argmax() else MUTED
        t(x,y,kind,18,color,True)
        draw.line((1020,y,1168,y),LINE,7)
        if value>0:draw.line((1020,y,1020+round(148*value),y),color,7)
        t(1246,y,f"{value:.0%}" if has else "–",18,color,False,True)
    t(34,590,f"{now:05.2f} s",18,WHITE,True)
    t(221,590,("Frame prediction     "+LABELS[p.argmax()]) if has else "No frame prediction",17,MUTED)
    if item["video"] is not None:
        t(818,590,f"Visible joints    {good.sum()} / 33",16,MUTED,False,True)
    cue=""
    for row in item["events"]:
        a=float(row["onset_sec"])
        b=float(row["offset_sec"]) if row.get("offset_sec") else a+.19
        if a<=now<b:cue=row["event_type"]
    if cue=="step":cue="footstep"
    t(1246,590,cue.upper() if cue else ("No scheduled sound" if not item["events"] else ""),18,AMBER,True,True)
    def loc(s):
        return 220+round(1025*float(s)/item["duration"])
    for y,title,rows,color in [(633,"Visual marks",item["reference"],BLUE),(678,"Foley",item["events"],AMBER)]:
        t(34,y,"Flow Foley" if title=="Foley" and item.get("flow") else title,18,color,True)
        draw.line((220,y,1245,y),LINE,2)
        if title=="Visual marks" and not rows:t(232,y-13,"Unscored",13,MUTED)
        for row in rows:
            a=loc(row["onset_sec"])
            if row.get("offset_sec"):draw.line((a,y,loc(row["offset_sec"]),y),color,9)
            else: draw.line((a,y-12,a,y+12),color,4)
    draw.line((loc(now),615,loc(now),697),WHITE,2)
    return dimg


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--skeleton",action="store_true")
    p.add_argument("--out",type=Path,default=ROOT/"renders"/"Foley_Demo.mp4")
    p.add_argument("--recovery",type=Path)
    args=p.parse_args()
    refs=read_csv(ROOT/"planning/events.csv")
    rows={r["clip_id"]:r for r in get_rows("test")}
    order=[cid for cid in ("T03","T01","T02","T05","T04") if cid in rows]
    order.extend(cid for cid in rows if cid not in order)
    items=[]
    for cid in order:
        for k in range(2):
            if args.recovery:
                root = args.recovery if k else ROOT
                run="travel_weighted"
                title=["TEST   /   A     Original tracking","REPLAY   /   B     Pose recovery"][k]
            else:
                root=ROOT
                run=["baseline","travel_weighted"][k]
                title=["TEST   /   A     Baseline MLP","REPLAY   /   B     Weighted MLP"][k]
            # Both analyses display the same unseen original. All inputs must match the lock.
            p6.ROOT=root
            video=ROOT/"data/raw_videos"/rows[cid]["local_filename"]
            item=p6.prepare(root/"runs"/run,cid,rows[cid],refs,video,not args.skeleton,args.skeleton)
            items.append(dict(item, comparison=("B" if k else "A"), pass_title=title,overlay=k==1))
    p6.ROOT=ROOT
    p6.check_demo(items)
    p6.frame=display
    p6.export(items,args.out,demo=not args.skeleton)


if __name__=="__main__":
    main()
