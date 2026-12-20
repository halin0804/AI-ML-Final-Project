"""Exploratory coverage study. Store rescued tracks apart from the original test."""
from pathlib import Path
import argparse
from scripts import p1_create_raw_keypoints as p1
from utils.manifest import get_rows, ROOT

def relaxed(complexity,smooth,allow_model_download):
    import mediapipe as mp
    return mp.solutions.pose.Pose(static_image_mode=False,model_complexity=complexity,
        smooth_landmarks=smooth,enable_segmentation=False,min_detection_confidence=0.15,
        min_tracking_confidence=0.5)

if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    dest=parser.parse_args().out.resolve()
    if dest == ROOT.resolve():
        parser.error('Choose an independent output directory')
    p1.create_pose=relaxed
    for r in get_rows('test'):
        p1.extract_3d_keypoints(ROOT/'data/raw_videos'/r['local_filename'],
                              dest/'data/raw_keypoints'/(r['clip_id']+'.npz'),complexity=2)

