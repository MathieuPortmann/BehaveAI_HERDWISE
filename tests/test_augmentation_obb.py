"""Flipping an oriented label must keep box_geometry's corner convention.

Runnable two ways:
    python tests/test_augmentation_obb.py
    pytest tests/test_augmentation_obb.py
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import box_geometry as bg
from BehaveAI_augmentation import transform_labels


def _flip(line, param):
    with tempfile.NamedTemporaryFile('w', suffix='.txt', delete=False) as f:
        f.write(line + "\n")
        path = f.name
    try:
        return transform_labels(path, param, True).strip()
    finally:
        os.remove(path)


def _head_tail(line):
    parsed = bg.read_label_line(line, oriented=True)
    head, tail, width = bg.head_tail_width_from_corners(parsed['corners_n'])
    return head, tail, width


def test_flip_h_mirrors_head_and_tail():
    # head at x=0.6, tail at x=0.2 (facing right), width 0.1
    line = bg.write_label_line({'cls': 3, 'corners_n': bg.corners_from_head_tail_width((0.6, 0.5), (0.2, 0.5), 0.1)},
                               oriented=True).strip()
    head, tail, width = _head_tail(_flip(line, 'flip_h'))
    assert abs(head[0] - 0.4) < 1e-4 and abs(tail[0] - 0.8) < 1e-4   # now facing left
    assert abs(width - 0.1) < 1e-4


def test_flip_v_mirrors_vertically():
    line = bg.write_label_line({'cls': 0, 'corners_n': bg.corners_from_head_tail_width((0.5, 0.2), (0.5, 0.6), 0.1)},
                               oriented=True).strip()
    head, tail, _ = _head_tail(_flip(line, 'flip_v'))
    assert abs(head[1] - 0.8) < 1e-4 and abs(tail[1] - 0.4) < 1e-4


def test_axis_aligned_flip_unchanged():
    assert _flip("1 0.250000 0.500000 0.100000 0.200000", 'flip_h') == "1 0.750000 0.500000 0.100000 0.200000"


if __name__ == '__main__':
    for name, fn in sorted(globals().items()):
        if name.startswith('test_') and callable(fn):
            fn()
            print('ok', name)
