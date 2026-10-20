#!/usr/bin/env python3
"""BoT-SORT/ByteTrack fed with oriented detections through bot_track_update.

Runnable two ways, so nobody needs a test runner installed to check a change:
    python tests/test_obb_tracking.py
    pytest tests/test_obb_tracking.py

Importing BehaveAI_classify_track runs the whole pipeline, so the adapter class
and function are lifted out of the source with ast and run on their own against
the real Ultralytics trackers. Oriented input changes the tracker's output row
layout (an angle column is inserted), which is exactly what these tests pin.
"""

import ast
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def _load_adapter():
	src = open(os.path.join(ROOT, 'BehaveAI_classify_track.py'), encoding='utf-8').read()
	tree = ast.parse(src)
	keep = [n for n in tree.body
			if isinstance(n, (ast.ClassDef, ast.FunctionDef))
			and n.name in ('_DetResultsForTracker', 'bot_track_update')]
	ns = {'np': np}
	exec(compile(ast.Module(body=keep, type_ignores=[]), 'adapter', 'exec'), ns)
	return ns['bot_track_update']


def _tracker(kind):
	from ultralytics.trackers.bot_sort import BOTSORT
	from ultralytics.trackers.byte_tracker import BYTETracker
	from ultralytics.utils import IterableSimpleNamespace, YAML
	from ultralytics.utils.checks import check_yaml
	cfg = IterableSimpleNamespace(**YAML.load(check_yaml(f'{kind}.yaml')))
	if kind == 'botsort':
		cfg.gmc_method = 'none'   # no camera-motion estimation on a blank frame
		return BOTSORT(args=cfg, frame_rate=30)
	return BYTETracker(args=cfg, frame_rate=30)


def _horse(cx, cy, angle, length=120.0, width=40.0, conf=0.9):
	ux, uy = np.cos(angle), np.sin(angle)
	head = (cx + ux * length / 2, cy + uy * length / 2)
	tail = (cx - ux * length / 2, cy - uy * length / 2)
	r = length / 2 + width / 2
	return {'coords': (int(cx - r), int(cy - r), int(cx + r), int(cy + r)),
			'primary_conf': conf, 'head': head, 'tail': tail, 'width': width}


def _run(kind, frames):
	update = _load_adapter()
	tracker = _tracker(kind)
	img = np.zeros((720, 1280, 3), np.uint8)
	return [update(tracker, dets, img) for dets in frames]


def test_oriented_tracks_keep_their_ids():
	frames = [[_horse(300, 300, 0.3), _horse(900, 400, 1.2)],
			  [_horse(306, 303, 0.32), _horse(895, 410, 1.18)],
			  [_horse(312, 306, 0.35), _horse(890, 420, 1.15)]]
	for kind in ('botsort', 'bytetrack'):
		out = _run(kind, frames)
		assert out[-1], (kind, out)
		# the detection index maps back to a track id, and each horse keeps its id
		assert set(out[-1]) == {0, 1}, (kind, out)
		assert out[-1][0] != out[-1][1]
		assert out[1] == out[2], (kind, out)


def test_axis_aligned_input_unchanged():
	frames = [[{'coords': (100, 100, 200, 160), 'primary_conf': 0.9}],
			  [{'coords': (104, 102, 204, 162), 'primary_conf': 0.9}]]
	out = _run('botsort', frames)
	assert list(out[-1]) == [0]


if __name__ == '__main__':
	for name, fn in sorted(globals().items()):
		if name.startswith('test_') and callable(fn):
			fn()
			print('ok', name)
