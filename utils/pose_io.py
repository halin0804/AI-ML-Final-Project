"""Shared selection and file handling for the two pose stages."""
from __future__ import annotations

import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from utils.manifest import ROOT, get_rows

RAW_VIDEO_DIR = ROOT / 'data' / 'raw_videos'
RAW_KEYPOINT_DIR = ROOT / 'data' / 'raw_keypoints'
PROCESSED_DIR = ROOT / 'data' / 'processed'
SPLITS = {'dev': ('train', 'val'), 'train': ('train',), 'val': ('val',),
          'test': ('test',), 'all': ('train', 'val', 'test')}


def add_selection(parser):
    parser.add_argument('--clip-id', help='Single clip ID, bypass manifest (pilot only)')
    parser.add_argument('--manifest', type=Path, default=ROOT / 'planning' / 'manifest.csv')
    parser.add_argument('--split', choices=SPLITS, default='dev', help='dev = train and val')


def ready_rows(manifest: Path, split: str) -> list[dict]:
    rows = get_rows(SPLITS[split], path=manifest)
    if not rows:
        raise ValueError(f'No ready rows for {split} in {manifest}. '
                         'Record and register clips, or use --clip-id for a pilot.')
    return rows


def save_npz(path: Path, **arrays):
    """Replace a generated NPZ only after a successful write."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            np.savez_compressed(f, **arrays)
            f.close()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
