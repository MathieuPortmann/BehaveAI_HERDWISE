#!/usr/bin/env python3
"""BehaveAI tracking evaluation (HOTA / DetA / AssA / IDF1 / MOTA / IDSW)

An article that *evaluates a tracking pipeline* has to report standard MOT
metrics against a hand-annotated ground truth. This wraps TrackEval (the HOTA
reference implementation, which also gives CLEAR/MOTA and Identity/IDF1 in one
run) so you can score any BehaveAI tracking CSV.

Crucially it reports DetA and AssA SEPARATELY (HOTA = sqrt(DetA x AssA)): the
detection/SAHI work moves DetA, the tracker/stitching work moves AssA, so an
ablation can only *attribute* a gain if the two are split.

What you provide: a per-sequence ground-truth file in MOT-Challenge format
(frame,id,bb_left,bb_top,w,h,conf,class,vis), made in an external tool
(CVAT/DarkLabel) and annotated at 1-2 fps (TrackEval scores only the frames
present in the GT -- ~360 boxes for 3 min x 10 horses, not 54,000). Point this
script at those GT files and the matching BehaveAI CSVs.

Usage:
  # one sequence
  python BehaveAI_evaluate_tracking.py --seq clipA \
      --gt clipA_gt.txt --pred output/clipA_tracking_stitched.csv
  # several (repeat --seq/--gt/--pred as triples, same order)

Oriented variant (--oriented): the GT is then one line per box,
  frame,id,x1,y1,x2,y2,x3,y3,x4,y4[,conf]
(pixel corners, head side first, as in box_geometry), and the prediction CSV
must carry the oriented columns angle_deg,width,length written by
BehaveAI_classify_track in OBB mode. TrackEval's HOTA/CLEAR/Identity are then
computed on the EXACT polygon IoU instead of the axis-aligned box IoU: an
oblique horse has a much larger envelope than body, so two neighbours' envelopes
overlap where their bodies do not, and the box IoU would credit or penalise
associations for overlap that is only background.
"""

import os
import csv
import glob
import tempfile
import argparse

import behaveai_eval_common as ec

# TrackEval 1.0.dev1 still uses the numpy aliases np.float/np.int/... that numpy
# 1.24+ removed. Restore them before TrackEval runs (harmless no-op on old numpy).
import numpy as _np
for _alias, _t in (('float', float), ('int', int), ('bool', bool),
				   ('object', object), ('str', str)):
	if not hasattr(_np, _alias):
		setattr(_np, _alias, _t)

# BehaveAI tracking CSV -> MOT-Challenge lines ------------------------------

def csv_to_mot(csv_path, out_txt):
	"""Convert a BehaveAI *_tracking(_corrected/_stitched/_metric).csv to a
	MOT-Challenge results file: frame,id,bb_left,bb_top,w,h,conf,-1,-1,-1.
	Uses the x1,y1,x2,y2 box columns. Rows without a usable box are skipped."""
	n = 0
	with open(csv_path, newline='', encoding='utf-8', errors='replace') as f, \
		 open(out_txt, 'w', encoding='utf-8') as o:
		reader = csv.DictReader(f)
		for r in reader:
			try:
				fr = int(r['frame']); tid = int(float(r['id']))
				x1 = float(r['x1']); y1 = float(r['y1'])
				x2 = float(r['x2']); y2 = float(r['y2'])
			except (ValueError, KeyError, TypeError):
				continue
			w = x2 - x1; h = y2 - y1
			if w <= 0 or h <= 0:
				continue
			conf = r.get('primary_static_conf') or r.get('primary_motion_conf') or '1'
			try:
				conf = float(conf)
			except ValueError:
				conf = 1.0
			o.write(f"{fr},{tid},{x1:.2f},{y1:.2f},{w:.2f},{h:.2f},{conf:.3f},-1,-1,-1\n")
			n += 1
	return n


def _poly_from_row(r):
	"""Pixel corners [hl, hr, tr, tl] rebuilt from an oriented CSV row
	(centroid x,y + angle_deg + width + length), or None."""
	import math
	try:
		cx = float(r['x']); cy = float(r['y'])
		ang = math.radians(float(r['angle_deg']))
		width = float(r['width']); length = float(r['length'])
	except (ValueError, KeyError, TypeError):
		return None
	if width <= 0 or length <= 0:
		return None
	ux, uy = math.cos(ang), math.sin(ang)
	half = length / 2.0
	head = (cx + ux * half, cy + uy * half)
	tail = (cx - ux * half, cy - uy * half)
	import box_geometry as bg
	return bg.corners_from_head_tail_width(head, tail, width)


def _write_pair(o, op, fr, tid, corners, conf):
	"""One envelope MOT line (o) + the matching corner line (op), same order."""
	xs = [c[0] for c in corners]; ys = [c[1] for c in corners]
	x1, y1 = min(xs), min(ys)
	w, h = max(xs) - x1, max(ys) - y1
	o.write(f"{fr},{tid},{x1:.2f},{y1:.2f},{w:.2f},{h:.2f},{conf:.3f},-1,-1,-1\n")
	op.write(f"{fr}," + ",".join(f"{c[0]:.2f},{c[1]:.2f}" for c in corners) + "\n")


def csv_to_mot_oriented(csv_path, out_txt, out_poly):
	"""Oriented counterpart of csv_to_mot: writes the envelope MOT file TrackEval
	loads (ids, frames, confidences) and a parallel corner file, line for line,
	whose polygons replace the envelopes before similarities are computed."""
	n = 0
	with open(csv_path, newline='', encoding='utf-8', errors='replace') as f, \
		 open(out_txt, 'w', encoding='utf-8') as o, open(out_poly, 'w', encoding='utf-8') as op:
		for r in csv.DictReader(f):
			try:
				fr = int(r['frame']); tid = int(float(r['id']))
			except (ValueError, KeyError, TypeError):
				continue
			corners = _poly_from_row(r)
			if corners is None:
				continue
			conf = r.get('primary_static_conf') or r.get('primary_motion_conf') or '1'
			try:
				conf = float(conf)
			except ValueError:
				conf = 1.0
			_write_pair(o, op, fr, tid, corners, conf)
			n += 1
	return n


def gt_oriented_to_mot(gt_txt, out_txt, out_poly):
	"""Oriented GT (frame,id,x1,y1,...,x4,y4[,conf]) -> envelope MOT GT + corners."""
	n = 0
	with open(gt_txt, encoding='utf-8', errors='replace') as f, \
		 open(out_txt, 'w', encoding='utf-8') as o, open(out_poly, 'w', encoding='utf-8') as op:
		for line in f:
			p = [v.strip() for v in line.split(',')]
			if len(p) < 10:
				continue
			try:
				fr = int(float(p[0])); tid = int(float(p[1]))
				v = [float(x) for x in p[2:10]]
			except ValueError:
				continue
			corners = [(v[0], v[1]), (v[2], v[3]), (v[4], v[5]), (v[6], v[7])]
			# GT lines: conf column = 1 (scored), class 1, visibility 1
			xs = v[0::2]; ys = v[1::2]
			x1, y1 = min(xs), min(ys)
			o.write(f"{fr},{tid},{x1:.2f},{y1:.2f},{max(xs) - x1:.2f},{max(ys) - y1:.2f},1,1,1\n")
			op.write(f"{fr}," + ",".join(f"{c[0]:.2f},{c[1]:.2f}" for c in corners) + "\n")
			n += 1
	return n


def _read_poly_file(path):
	"""Corner file -> {frame: [8-value rows in file order]}."""
	out = {}
	with open(path, encoding='utf-8') as f:
		for line in f:
			p = line.strip().split(',')
			if len(p) < 9:
				continue
			out.setdefault(int(p[0]), []).append([float(x) for x in p[1:9]])
	return out


def _oriented_dataset_class():
	"""MotChallenge2DBox whose detections are polygons scored by exact IoU.

	TrackEval groups each file's rows by frame in file order; the corner file is
	written line for line alongside, so the i-th box of frame t in one is the
	i-th polygon of frame t in the other."""
	import numpy as np
	import trackeval
	import behaveai_eval_common as _ec

	class MotChallengeOriented(trackeval.datasets.MotChallenge2DBox):
		poly_files = {}   # (is_gt, seq) -> corner file path

		def _load_raw_file(self, tracker, seq, is_gt):
			raw = super()._load_raw_file(tracker, seq, is_gt)
			polys = _read_poly_file(self.poly_files[(is_gt, seq)])
			key = 'gt_dets' if is_gt else 'tracker_dets'
			for t in range(len(raw[key])):
				rows = polys.get(t + 1, [])
				n = len(raw[key][t])
				if n != len(rows):
					raise ValueError(f"{seq} frame {t + 1}: {n} boxes but {len(rows)} polygons")
				raw[key][t] = np.asarray(rows, dtype=float).reshape(-1, 8)
			return raw

		def _calculate_similarities(self, gt_dets_t, tracker_dets_t):
			sim = np.zeros((len(gt_dets_t), len(tracker_dets_t)))
			for i, g in enumerate(gt_dets_t):
				for j, d in enumerate(tracker_dets_t):
					sim[i, j] = _ec.iou_polygon(tuple(g), tuple(d))
			return sim

	return MotChallengeOriented


def _seq_length(mot_txt):
	m = 0
	with open(mot_txt, encoding='utf-8', errors='replace') as f:
		for line in f:
			p = line.split(',')
			if p and p[0].strip().isdigit():
				m = max(m, int(p[0]))
	return m


# TrackEval driver ----------------------------------------------------------

def evaluate(seqs, work_dir=None, verbose=True, oriented=False):
	"""seqs: list of (name, gt_txt, pred_source). pred_source is a MOT .txt or a
	BehaveAI CSV (auto-converted). Returns a dict name -> metrics; also a
	'COMBINED_SEQ' entry. Prints a compact table.

	oriented=True: GT in the oriented line format and pred a BehaveAI OBB CSV;
	similarities become exact polygon IoU (see module docstring)."""
	import trackeval

	cleanup = work_dir is None
	work_dir = work_dir or tempfile.mkdtemp(prefix='behaveai_eval_')
	gt_root = os.path.join(work_dir, 'gt', 'mot_challenge')
	tr_root = os.path.join(work_dir, 'trackers', 'mot_challenge')
	seq_info = {}
	poly_files = {}
	for name, gt_txt, pred in seqs:
		gt_dir = os.path.join(gt_root, name, 'gt')
		os.makedirs(gt_dir, exist_ok=True)
		if oriented:
			data_dir = os.path.join(tr_root, 'behaveai', 'data')
			os.makedirs(data_dir, exist_ok=True)
			poly_dir = os.path.join(work_dir, 'polys')
			os.makedirs(poly_dir, exist_ok=True)
			gt_out = os.path.join(gt_dir, 'gt.txt')
			pred_txt = os.path.join(data_dir, name + '.txt')
			poly_files[(True, name)] = os.path.join(poly_dir, name + '_gt.txt')
			poly_files[(False, name)] = os.path.join(poly_dir, name + '_pred.txt')
			gt_oriented_to_mot(gt_txt, gt_out, poly_files[(True, name)])
			if not pred.lower().endswith('.csv'):
				raise ValueError("--oriented needs a BehaveAI OBB tracking CSV as prediction")
			csv_to_mot_oriented(pred, pred_txt, poly_files[(False, name)])
			seq_info[name] = max(_seq_length(gt_out), _seq_length(pred_txt))
			continue
		# copy GT verbatim (already MOT format)
		with open(gt_txt, encoding='utf-8', errors='replace') as s, \
			 open(os.path.join(gt_dir, 'gt.txt'), 'w', encoding='utf-8') as d:
			d.write(s.read())
		# predictions: convert CSV or copy MOT txt
		data_dir = os.path.join(tr_root, 'behaveai', 'data')
		os.makedirs(data_dir, exist_ok=True)
		pred_txt = os.path.join(data_dir, name + '.txt')
		if pred.lower().endswith('.csv'):
			csv_to_mot(pred, pred_txt)
		else:
			with open(pred, encoding='utf-8', errors='replace') as s, \
				 open(pred_txt, 'w', encoding='utf-8') as d:
				d.write(s.read())
		seq_info[name] = max(_seq_length(os.path.join(gt_dir, 'gt.txt')),
							  _seq_length(pred_txt))

	eval_config = trackeval.Evaluator.get_default_eval_config()
	for k in ('PRINT_CONFIG', 'PRINT_RESULTS', 'OUTPUT_SUMMARY',
			  'OUTPUT_DETAILED', 'PLOT_CURVES', 'TIME_PROGRESS', 'DISPLAY_LESS_PROGRESS'):
		if k in eval_config:
			eval_config[k] = False
	ds = trackeval.datasets.MotChallenge2DBox.get_default_dataset_config()
	ds.update({
		'GT_FOLDER': gt_root, 'TRACKERS_FOLDER': tr_root,
		'BENCHMARK': 'BehaveAI', 'SPLIT_TO_EVAL': 'all',
		'DO_PREPROC': False, 'SKIP_SPLIT_FOL': True,
		'TRACKERS_TO_EVAL': ['behaveai'], 'CLASSES_TO_EVAL': ['pedestrian'],
		'SEQ_INFO': seq_info, 'PRINT_CONFIG': False,
	})
	evaluator = trackeval.Evaluator(eval_config)
	if oriented:
		cls = _oriented_dataset_class()
		cls.poly_files = poly_files
		dataset = cls(ds)
	else:
		dataset = trackeval.datasets.MotChallenge2DBox(ds)
	metrics = [trackeval.metrics.HOTA(), trackeval.metrics.CLEAR(), trackeval.metrics.Identity()]
	output, _ = evaluator.evaluate([dataset], metrics)

	res = output[dataset.get_name()]['behaveai']
	summary = {}
	for name, per_seq in res.items():
		ped = per_seq.get('pedestrian', {})
		import numpy as np
		hota = ped.get('HOTA', {})
		clear = ped.get('CLEAR', {})
		ident = ped.get('Identity', {})

		def _mean(x):
			return float(np.mean(x)) if hasattr(x, '__len__') else float(x)
		summary[name] = {
			'HOTA': _mean(hota.get('HOTA', 0.0)),
			'DetA': _mean(hota.get('DetA', 0.0)),
			'AssA': _mean(hota.get('AssA', 0.0)),
			'MOTA': _mean(clear.get('MOTA', 0.0)),
			'IDF1': _mean(ident.get('IDF1', 0.0)),
			'IDSW': int(clear.get('IDSW', 0)),
			'Frag': int(clear.get('Frag', 0)),
		}
	if verbose:
		cols = ['HOTA', 'DetA', 'AssA', 'IDF1', 'MOTA', 'IDSW', 'Frag']
		print(f"{'sequence':<24} " + ' '.join(f"{c:>7}" for c in cols))
		for name in sorted(summary):
			s = summary[name]
			print(f"{name:<24} " + ' '.join(
				(f"{s[c]:7.3f}" if c in ('HOTA', 'DetA', 'AssA', 'IDF1', 'MOTA')
				 else f"{s[c]:7d}") for c in cols))
	if cleanup:
		import shutil
		shutil.rmtree(work_dir, ignore_errors=True)
	return summary


# Prediction discovery -------------------------------------------------------

# Most-processed tracking CSV wins (same precedence as the activity budget /
# metric geometry: metric > stitched > corrected > raw).
_PRED_SUFFIXES = ('_tracking_metric.csv', '_tracking_stitched.csv',
				  '_tracking_corrected.csv', '_tracking.csv')


def _find_pred(output_dir, stem):
	"""Best available prediction CSV for a sequence stem, or None."""
	for suf in _PRED_SUFFIXES:
		p = os.path.join(output_dir, stem + suf)
		if os.path.exists(p):
			return p
	return None


def _discover_triples(project, gt_dir):
	"""Match every <stem>.txt GT file in gt_dir to the best output/<stem>_tracking*.csv
	of the project. Returns (triples, missing_stems)."""
	config_path = ec.resolve_config_path(project)
	project_dir = os.path.dirname(config_path)
	config = ec.load_config(config_path)
	output_dir = ec.resolve_dir(project_dir, config, 'output_dir', 'output')
	triples, missing = [], []
	for gt in sorted(glob.glob(os.path.join(gt_dir, '*.txt'))):
		stem = os.path.splitext(os.path.basename(gt))[0]
		pred = _find_pred(output_dir, stem)
		if pred:
			triples.append((stem, gt, pred))
		else:
			missing.append(stem)
	return triples, missing


def _main():
	ap = argparse.ArgumentParser(description="Evaluate BehaveAI tracking against MOT-format GT.")
	ap.add_argument('--seq', action='append', default=[], help="sequence name (repeatable)")
	ap.add_argument('--gt', action='append', default=[], help="GT MOT .txt (repeatable, same order)")
	ap.add_argument('--pred', action='append', default=[], help="BehaveAI CSV or MOT .txt (same order)")
	ap.add_argument('--project', default=None,
					help="project dir or INI: auto-match GT files to output/*_tracking*.csv")
	ap.add_argument('--gt-dir', default=None,
					help="directory of <stem>.txt MOT GT files (used with --project)")
	ap.add_argument('--work-dir', default=None, help="keep the built layout here instead of a temp dir")
	ap.add_argument('--oriented', action='store_true',
					help="oriented GT (frame,id,x1,y1..x4,y4) vs an OBB CSV, scored on polygon IoU")
	a = ap.parse_args()

	if a.project or a.gt_dir:
		if not (a.project and a.gt_dir):
			ap.error("--project and --gt-dir must be given together")
		triples, missing = _discover_triples(a.project, a.gt_dir)
		if missing:
			print("No prediction CSV found for: " + ", ".join(missing))
		if not triples:
			ap.error("no GT/prediction pairs found under the project output")
		print(f"Matched {len(triples)} sequence(s): " + ", ".join(t[0] for t in triples))
		evaluate(triples, work_dir=a.work_dir, oriented=a.oriented)
		return

	if not (len(a.seq) == len(a.gt) == len(a.pred)) or not a.seq:
		ap.error("give equal numbers of --seq/--gt/--pred (at least one each), "
				 "or use --project with --gt-dir")
	evaluate(list(zip(a.seq, a.gt, a.pred)), work_dir=a.work_dir, oriented=a.oriented)


if __name__ == '__main__':
	_main()
