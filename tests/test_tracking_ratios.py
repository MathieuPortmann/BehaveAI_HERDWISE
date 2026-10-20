#!/usr/bin/env python3
"""Regression tests for the legacy pixel -> body-scale ratio conversion.

Runnable two ways, so nobody needs a test runner installed to check a change:
    python tests/test_tracking_ratios.py
    pytest tests/test_tracking_ratios.py

v1.4.0 replaced absolute-pixel tracking thresholds with ratios of each object's
size. A project tuned in pixels must keep its behaviour, not silently drop to
upstream's defaults, so the converter divides the old threshold by the median
annotated body size. Each test pins one part of that contract.
"""

import configparser
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PIL import Image

from behaveai_config import (
	TRACKING_RATIO_DEFAULTS, median_annotated_body_scale, resolve_tracking_ratios,
)


def _config(default=None, kalman=None):
	c = configparser.ConfigParser()
	c.optionxform = str
	c['DEFAULT'] = default or {}
	if kalman is not None:
		c['kalman'] = kalman
	return c


def _project(boxes_px, size=(1000, 500), oriented=False):
	"""A project dir with one annotated static frame holding `boxes_px` (w, h)."""
	root = tempfile.mkdtemp()
	for sub in ('images', 'labels'):
		os.makedirs(os.path.join(root, 'annot_static', sub, 'train'))
	Image.new('RGB', size).save(os.path.join(root, 'annot_static', 'images', 'train', 'v_1.jpg'))
	w, h = size
	lines = []
	for bw, bh in boxes_px:
		if oriented:
			# axis-aligned rectangle written as 4 normalised corners
			x0, y0, x1, y1 = 0.1, 0.1, 0.1 + bw / w, 0.1 + bh / h
			lines.append(f"0 {x0} {y0} {x1} {y0} {x1} {y1} {x0} {y1}")
		else:
			lines.append(f"0 0.5 0.5 {bw / w} {bh / h}")
	with open(os.path.join(root, 'annot_static', 'labels', 'train', 'v_1.txt'), 'w') as f:
		f.write('\n'.join(lines))
	return root


def _silent(_msg):
	pass


def test_defaults_when_nothing_is_set():
	got = resolve_tracking_ratios(_config(), tempfile.mkdtemp(), log=_silent)
	assert got == TRACKING_RATIO_DEFAULTS


def test_ratio_key_wins_over_legacy_pixels():
	cfg = _config({'match_distance_ratio': '3.0', 'match_distance_thresh': '400'})
	got = resolve_tracking_ratios(cfg, _project([(100, 100)]), log=_silent)
	assert got['match_distance_ratio'] == 3.0


def test_legacy_pixels_divided_by_median_body_scale():
	# body scale = 0.5*(w+h): 80, 100, 120 -> median 100
	root = _project([(80, 80), (100, 100), (120, 120)])
	cfg = _config({'match_distance_thresh': '400', 'centroid_merge_thresh': '10'})
	got = resolve_tracking_ratios(cfg, root, log=_silent)
	assert abs(got['match_distance_ratio'] - 4.0) < 1e-9
	assert abs(got['centroid_merge_ratio'] - 0.1) < 1e-9


def test_oriented_labels_use_corner_extent():
	root = _project([(60, 40)], oriented=True)
	assert abs(median_annotated_body_scale(root) - 50.0) < 1e-6


def test_unconvertible_pixels_fall_back_and_say_so():
	msgs = []
	got = resolve_tracking_ratios(_config({'match_distance_thresh': '400'}),
								  tempfile.mkdtemp(), log=msgs.append)
	assert got['match_distance_ratio'] == TRACKING_RATIO_DEFAULTS['match_distance_ratio']
	assert any('could not be converted' in m for m in msgs)


def test_legacy_noise_is_reported_not_converted():
	msgs = []
	cfg = _config(kalman={'process_noise_pos': '0.01'})
	got = resolve_tracking_ratios(cfg, tempfile.mkdtemp(), log=msgs.append)
	assert got['process_noise_pos_ratio'] == TRACKING_RATIO_DEFAULTS['process_noise_pos_ratio']
	assert any('process_noise_pos' in m for m in msgs)


def test_kalman_ratio_key_is_read():
	cfg = _config(kalman={'process_noise_vel_ratio': '0.3'})
	got = resolve_tracking_ratios(cfg, tempfile.mkdtemp(), log=_silent)
	assert got['process_noise_vel_ratio'] == 0.3


if __name__ == '__main__':
	for name, fn in sorted(globals().items()):
		if name.startswith('test_') and callable(fn):
			fn()
			print('ok', name)
