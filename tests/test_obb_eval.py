#!/usr/bin/env python3
"""Oriented-box evaluation: polygon IoU, angle/length errors, oriented TrackEval.

Runnable two ways, so nobody needs a test runner installed to check a change:
    python tests/test_obb_eval.py
    pytest tests/test_obb_eval.py

The point of the oriented metrics is that an oblique animal's axis-aligned
envelope is much bigger than its body. These tests pin that the polygon IoU
sees the difference the envelope IoU hides, and that the tracking variant
scores identical oriented tracks perfectly.
"""

import csv
import math
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import box_geometry as bg
import behaveai_eval_common as ec


def _obb(cx, cy, angle_deg, length, width, W=1.0, H=1.0):
	"""Flat 8-tuple of normalised corners, head side first."""
	r = math.radians(angle_deg)
	head = (cx + math.cos(r) * length / 2, cy + math.sin(r) * length / 2)
	tail = (cx - math.cos(r) * length / 2, cy - math.sin(r) * length / 2)
	c = bg.corners_from_head_tail_width(head, tail, width)
	return tuple(v for x, y in c for v in (x / W, y / H))


def test_polygon_iou_identity_and_disjoint():
	a = _obb(100, 100, 30, 80, 20)
	assert abs(ec.iou_polygon(a, a) - 1.0) < 1e-4
	b = _obb(400, 400, 30, 80, 20)
	assert ec.iou_polygon(a, b) == 0.0


def test_polygon_iou_matches_axis_aligned():
	# an unrotated OBB must give exactly the plain box IoU
	a, b = (0.1, 0.1, 0.3, 0.2), (0.2, 0.1, 0.4, 0.2)
	assert abs(ec.iou_polygon(a, b) - ec.iou_xyxy(a, b)) < 1e-4


def test_envelope_hides_crossed_bodies():
	# two thin bodies crossing at 90 degrees: envelopes coincide, bodies barely overlap
	a = _obb(100, 100, 45, 100, 10)
	b = _obb(100, 100, -45, 100, 10)
	assert ec.iou_envelope(a, b) > 0.99
	assert ec.iou_polygon(a, b) < 0.1


def test_normalised_coordinates_do_not_change_iou():
	W, H = 3840, 2160
	a_px, b_px = _obb(500, 400, 20, 90, 30), _obb(510, 405, 35, 85, 28)
	a_n, b_n = _obb(500, 400, 20, 90, 30, W, H), _obb(510, 405, 35, 85, 28, W, H)
	assert abs(ec.iou_polygon(a_px, b_px) - ec.iou_polygon(a_n, b_n)) < 1e-3


def test_angle_error_periods():
	W, H = 3840, 2160
	a = _obb(500, 400, 10, 90, 30, W, H)
	flipped = _obb(500, 400, 190, 90, 30, W, H)
	assert ec.angle_error_deg(a, flipped, (W, H), period=180) < 1e-3
	assert abs(ec.angle_error_deg(a, flipped, (W, H), period=360) - 180) < 1e-3
	b = _obb(500, 400, 25, 90, 30, W, H)
	assert abs(ec.angle_error_deg(a, b, (W, H)) - 15) < 1e-3


def test_length_error():
	W, H = 3840, 2160
	g = _obb(500, 400, 10, 100, 30, W, H)
	p = _obb(500, 400, 10, 110, 30, W, H)
	assert abs(ec.length_error_rel(g, p, (W, H)) - 0.10) < 1e-3


def test_oriented_tracking_perfect():
	import BehaveAI_evaluate_tracking as et
	d = tempfile.mkdtemp(prefix='obb_trk_')
	rows = []
	with open(os.path.join(d, 'gt.txt'), 'w') as g:
		for fr in range(1, 11):
			for tid, (cx, cy, a) in enumerate([(100 + fr * 3, 200, 30), (160 + fr * 3, 230, -40)], 1):
				v = _obb(cx, cy, a, 80, 20)
				g.write(f"{fr},{tid}," + ",".join(f"{x:.2f}" for x in v) + "\n")
				rows.append(dict(frame=fr, id=tid, x=cx, y=cy, primary_static_conf=0.9,
								 angle_deg=a, width=20, length=80))
	with open(os.path.join(d, 'pred.csv'), 'w', newline='') as f:
		w = csv.DictWriter(f, fieldnames=list(rows[0]))
		w.writeheader()
		w.writerows(rows)
	res = et.evaluate([('s', os.path.join(d, 'gt.txt'), os.path.join(d, 'pred.csv'))],
					  verbose=False, oriented=True)
	assert res['s']['HOTA'] > 0.99
	assert res['s']['IDSW'] == 0


if __name__ == '__main__':
	for name, fn in list(globals().items()):
		if name.startswith('test_'):
			fn()
			print('ok', name)
