#!/usr/bin/env python3
"""Tests for the shared static/motion merge (box_geometry.merge_source_detections).

Runnable two ways, so nobody needs a test runner installed to check a change:
    python tests/test_merge_source_detections.py
    pytest tests/test_merge_source_detections.py

classify_track relies on the on_match/on_new hooks to keep each stream's own
verdict for the per-stream CSV columns, and on oriented geometry surviving the
merge, so both are pinned here.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import box_geometry as bg


def _det(x1, y1, x2, y2, cls, conf, source, **extra):
	d = {'coords': (x1, y1, x2, y2), 'primary_class': cls, 'primary_conf': conf, 'source': source}
	d.update(extra)
	return d


def test_hooks_see_every_raw_detection():
	seen_new, seen_match = [], []
	dets = [_det(0, 0, 100, 100, 'Graze', 0.9, 'static'),
			_det(5, 5, 105, 105, 'Walk', 0.6, 'motion'),
			_det(500, 500, 600, 600, 'Stand', 0.8, 'static')]
	merged = bg.merge_source_detections(
		dets, 0.7, 0.5, 'confidence',
		on_match=lambda md, d: seen_match.append((md['primary_class'], d['primary_class'])),
		on_new=lambda md, d: seen_new.append(d['primary_class']))
	assert len(merged) == 2
	assert seen_new == ['Graze', 'Stand']
	# on_match runs before arbitration: the merged object still carries the old winner
	assert seen_match == [('Graze', 'Walk')]


def test_per_stream_verdicts_survive_winner_takes_all():
	def on_new(md, d):
		md.update({'static_class': '', 'motion_class': ''})
		on_match(md, d)

	def on_match(md, d):
		md['static_class' if d['source'] == 'static' else 'motion_class'] = d['primary_class']

	dets = [_det(0, 0, 100, 100, 'Graze', 0.5, 'static'),
			_det(2, 2, 102, 102, 'Walk', 0.9, 'motion')]
	(m,) = bg.merge_source_detections(dets, 0.7, 0.5, 'confidence', on_match=on_match, on_new=on_new)
	assert m['primary_class'] == 'Walk'          # higher confidence wins
	assert m['static_class'] == 'Graze'          # the loser's stream verdict is kept
	assert m['motion_class'] == 'Walk'


def test_no_hooks_is_upstream_behaviour():
	dets = [_det(0, 0, 100, 100, 'Graze', 0.5, 'static'),
			_det(2, 2, 102, 102, 'Walk', 0.9, 'motion')]
	(m,) = bg.merge_source_detections(dets, 0.7, 0.5, 'static')
	assert m['primary_class'] == 'Graze'         # dominant_source='static' wins regardless
	assert m['primary_class_combined'] == ''


def test_oriented_geometry_follows_the_winner():
	dets = [_det(0, 0, 100, 40, 'Graze', 0.5, 'static', head=(0, 20), tail=(100, 20), width=40),
			_det(2, 0, 102, 40, 'Walk', 0.9, 'motion', head=(102, 20), tail=(2, 20), width=38)]
	(m,) = bg.merge_source_detections(dets, 0.7, 0.5, 'confidence')
	assert m['head'] == (102, 20) and m['tail'] == (2, 20) and m['width'] == 38


if __name__ == '__main__':
	for name, fn in sorted(globals().items()):
		if name.startswith('test_') and callable(fn):
			fn()
			print('ok', name)
