#!/usr/bin/env python3
"""Box-shape accessors shared by the annotation tool and the dataset inspector.

Runnable two ways, so nobody needs a test runner installed to check a change:
    python tests/test_annotation_box_shapes.py
    pytest tests/test_annotation_box_shapes.py

Both tools hold axis-aligned boxes as tuples and oriented boxes as dicts. Their
save and selection code go through box_geometry.box_* for both shapes, so one
set of rules (pending filter, pooled crops, species/age, cross-stream blocking)
applies to oriented projects too.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import box_geometry as bg


def _obb(**extra):
	b = {'head': (60.0, 50.0), 'tail': (20.0, 50.0), 'width': 20.0, 'cls': 2, 'conf': -1}
	b.update(extra)
	return b


def test_tuple_and_dict_fields():
	t = (10, 20, 30, 40, 3, 1, -1, -1, 0, -1.0, 1, -1.0)
	assert bg.box_cls(t) == 3 and bg.box_sec(t, True) == 1 and bg.box_sec(t, False) == -1
	assert bg.box_species_age(t) == (0, 1)
	assert bg.box_species_age((10, 20, 30, 40, 3, -1, -1, -1)) == (-1, -1)   # pre-species tuple
	d = _obb(sec_cls=4, sp_cls=1, age_cls=0)
	assert bg.box_cls(d) == 2 and bg.box_sec(d, True) == 4
	assert bg.box_species_age(d) == (1, 0)


def test_oriented_label_line_round_trips():
	parsed = bg.read_label_line(bg.box_label_line(_obb(), 2, 100, 100), oriented=True)
	assert parsed['cls'] == 2
	head, tail, width = bg.head_tail_width_from_corners(bg.denorm_corners(parsed['corners_n'], 100, 100))
	assert abs(width - 20.0) < 0.5
	assert abs(np.hypot(head[0] - tail[0], head[1] - tail[1]) - 40.0) < 0.5


def test_axis_aligned_label_line_unchanged():
	assert bg.box_label_line((10, 20, 30, 60, 0), 0, 100, 100) == "0 0.200000 0.400000 0.200000 0.400000\n"


def test_contains_crop_and_block():
	d = _obb()
	assert bg.box_contains(d, 40, 50) and not bg.box_contains(d, 40, 75)
	img = np.full((100, 100, 3), 255, np.uint8)
	crop = bg.box_crop(img, d)
	assert crop is not None and crop.size > 0
	assert bg.box_crop(img, (10, 20, 30, 60, 0)).shape[:2] == (40, 20)
	assert bg.box_topleft(d) == (20, 40)
	bg.box_block(img, d)
	assert tuple(img[50, 40]) == (128, 128, 128) and tuple(img[5, 5]) == (255, 255, 255)


if __name__ == '__main__':
	for name, fn in sorted(globals().items()):
		if name.startswith('test_') and callable(fn):
			fn()
			print('ok', name)
