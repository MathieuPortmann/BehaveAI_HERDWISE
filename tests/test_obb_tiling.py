#!/usr/bin/env python3
"""Oriented tiling: E-a training remap/masking and I-b tiled inference merge.

    python tests/test_obb_tiling.py   or   pytest tests/test_obb_tiling.py
"""

import os
import sys
from types import SimpleNamespace

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import BehaveAI_tiling as bt


def _lab(cls, pts, W, H):
	return (cls,) + tuple(v for x, y in pts for v in (x / W, y / H))


def test_remap_keeps_whole_and_reports_cut():
	W, H = 200, 100
	whole = [(10, 10), (40, 10), (40, 20), (10, 20)]
	cut = [(90, 10), (130, 10), (130, 20), (90, 20)]     # crosses x=100
	lines, c, k = bt._remap_obb([_lab(0, whole, W, H), _lab(1, cut, W, H)],
								W, H, 0, 0, 100, 100)
	assert len(lines) == 1 and lines[0].startswith('0 ')
	assert len(c) == 1 and len(k) == 1


def test_mask_greys_cut_animal_only():
	tile = np.zeros((100, 100, 3), np.uint8)
	cut = [np.array([(80, 40), (100, 40), (100, 60), (80, 60)], np.float32)]
	kept = [np.array([(10, 10), (30, 10), (30, 30), (10, 30)], np.float32)]
	out = bt._mask_cut_animals(tile, cut, kept)
	assert (out[50, 90] == bt.MASK_GREY).all()
	assert (out[20, 20] == 0).all()
	assert (tile == 0).all()   # input untouched


class _FakeModel:
	"""Returns one OBB per tile at a fixed full-frame position, in tile coords."""
	def __init__(self, box_ff):
		self.box_ff = box_ff
		self.origins = None

	def predict(self, tiles, **kw):
		out = []
		for (x0, y0), t in zip(self.origins, tiles):
			pts = [(x - x0, y - y0) for x, y in self.box_ff]
			th, tw = t.shape[:2]
			if max(p[0] for p in pts) < 0 or max(p[1] for p in pts) < 0 \
					or min(p[0] for p in pts) > tw or min(p[1] for p in pts) > th:
				out.append(SimpleNamespace(obb=None))
				continue
			# a cut copy is clipped to the tile, like a real detector would see it
			pts = [(min(max(x, 0), tw), min(max(y, 0), th)) for x, y in pts]
			out.append(SimpleNamespace(obb=[SimpleNamespace(
				cls=[0], conf=[0.9], xyxyxyxy=np.array([pts], np.float32))]))
		return out


def test_tiled_predict_drops_cut_copies_and_dedups():
	ct = bt
	img = np.zeros((200, 400, 3), np.uint8)
	box = [(180, 80), (220, 80), (220, 100), (180, 100)]   # inside the overlap
	m = _FakeModel(box)
	m.origins = [(x0, y0) for y0 in bt._slice_origins(200, 200, 0.5)
				 for x0 in bt._slice_origins(400, 200, 0.5)]
	items = ct.obb_tiled_predict(m, img, 200, 200, 0.5, 0.5, 0.25, 0.5)
	assert len(items) == 1
	xs = [p[0] for p in items[0][2]]
	assert min(xs) == 180 and max(xs) == 220   # whole, full-frame box


if __name__ == '__main__':
	for name, fn in list(globals().items()):
		if name.startswith('test_'):
			fn(); print('ok', name)
