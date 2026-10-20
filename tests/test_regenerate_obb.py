"""Oriented (8-corner) labels through Regenerate_annotations' conversion and recrop.

The label-space conversion (--relabel merge|split) and the crop rebuild
(--recrop) were written for 5-field lines; an oriented line carries 8 corner
values, and truncating it to 4 would silently corrupt the dataset. These tests
pin that both shapes come back intact and that oriented crops are re-cut from
the rotated box.
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import Regenerate_annotations as RA

STATIC = ['Graze', 'Rest']
OBB_LINE = "0 0.100000 0.100000 0.300000 0.100000 0.300000 0.200000 0.100000 0.200000"
MOTION_OBB = "1 0.500000 0.500000 0.700000 0.500000 0.700000 0.600000 0.500000 0.600000"


def _write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        f.write(text)


def _read(path):
    with open(path) as f:
        return [l.split() for l in f.read().splitlines() if l.strip()]


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _write(os.path.join('annot_static', 'labels', 'train', 'clip_7.txt'), OBB_LINE + "\n")
    _write(os.path.join('annot_motion', 'labels', 'train', 'clip_7.txt'), MOTION_OBB + "\n")
    return tmp_path


def test_oriented_lines_survive_merge_and_split(project):
    RA.relabel_datasets('merge', n_static=len(STATIC), save_empty_frames='false')
    merged = _read(os.path.join('annot_motion', 'labels', 'train', 'clip_7.txt'))
    assert sorted(merged) == sorted([OBB_LINE.split(), ['3'] + MOTION_OBB.split()[1:]])
    assert all(len(row) == 9 for row in merged)

    RA.relabel_datasets('split', n_static=len(STATIC), save_empty_frames='false')
    assert _read(os.path.join('annot_static', 'labels', 'train', 'clip_7.txt')) == [OBB_LINE.split()]
    assert _read(os.path.join('annot_motion', 'labels', 'train', 'clip_7.txt')) == [MOTION_OBB.split()]


def test_boxes_from_oriented_labels_carry_corners(project):
    params = {'primary_both_streams': False, 'n_static': len(STATIC)}
    boxes = RA.boxes_from_labels('clip_7', {'annot_static': 'train', 'annot_motion': 'train'}, params, 100, 100)
    by_cls = {b[0]: b for b in boxes}
    gidx, x1, y1, x2, y2, corners = by_cls[0]
    assert (x1, y1, x2, y2) == (10, 10, 30, 20)
    assert len(corners) == 4
    assert by_cls[3][1:5] == (50, 50, 70, 60)      # motion index lifted to the global space


def test_recrop_cuts_the_masked_oriented_box(project):
    params = {'secondary_both_streams': False, 'n_static': len(STATIC)}
    img = np.full((100, 100, 3), 200, np.uint8)
    corners = [(10.0, 10.0), (30.0, 10.0), (30.0, 20.0), (10.0, 20.0)]
    n = RA.recrop_frame('clip_7', [(0, 10, 10, 30, 20, corners)], {(10, 10): 'Head_up'}, img, img, params)
    assert n == 1
    assert os.path.exists(os.path.join('annot_static_crop', 'Head_up', 'clip_7_10_10.jpg'))
