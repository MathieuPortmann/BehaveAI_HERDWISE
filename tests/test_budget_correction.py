#!/usr/bin/env python3
"""Regression tests for the confusion-matrix correction of activity budgets.

Runnable two ways, so nobody needs a test runner installed to check a change:
    python tests/test_budget_correction.py
    pytest tests/test_budget_correction.py

The correction solves o = R^T t for the true seconds t. Each test pins one part
of that contract: exact recovery, pass-through of unsupported classes, the
missed-animal variant, and reading the evaluation's long-format file.
"""

import csv
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

import behaveai_budget_correction as bc


def _counts():
	# 100 true Stand: 60 read Stand, 30 read Graze, 10 missed.
	# 100 true Graze: 5 read Stand, 90 read Graze, 5 missed.
	return {('Stand', 'Stand'): 60, ('Stand', 'Graze'): 30, ('Stand', bc.MISSED): 10,
			('Graze', 'Stand'): 5, ('Graze', 'Graze'): 90, ('Graze', bc.MISSED): 5}


def test_response_matrix_rows():
	classes, R, support = bc.response_matrix(_counts(), include_missed=True, min_support=1)
	assert classes == ['Graze', 'Stand']
	assert support == {'Graze': 100, 'Stand': 100}
	assert np.allclose(R, [[0.90, 0.05], [0.30, 0.60]])
	# Classification only: rows renormalised over matched detections.
	_, R2, support2 = bc.response_matrix(_counts(), include_missed=False, min_support=1)
	assert support2 == {'Graze': 95, 'Stand': 90}
	assert np.allclose(R2.sum(axis=1), 1.0)


def test_exact_recovery():
	classes, R, _ = bc.response_matrix(_counts(), include_missed=True, min_support=1)
	true = np.array([400.0, 600.0])          # Graze, Stand
	o = R.T @ true
	reported = dict(zip(classes, o))
	corrected, is_corr, residual = bc.correct_budget(reported, classes, R)
	assert np.allclose([corrected['Graze'], corrected['Stand']], true)
	assert all(is_corr.values())
	assert residual < 1e-6


def test_unsupported_class_passes_through():
	classes, R, _ = bc.response_matrix(_counts())
	reported = {'Graze': 100.0, 'Stand': 50.0, 'Walk': 12.5}
	corrected, is_corr, _ = bc.correct_budget(reported, classes, R)
	assert corrected['Walk'] == 12.5
	assert is_corr['Walk'] is False
	assert is_corr['Graze'] and is_corr['Stand']


def test_never_negative():
	classes, R, _ = bc.response_matrix(_counts())
	# Graze reported far below what any true budget could produce for this Stand.
	corrected, _, _ = bc.correct_budget({'Graze': 1.0, 'Stand': 500.0}, classes, R)
	assert min(corrected.values()) >= 0.0


def test_empty_budget_is_unchanged():
	classes, R, _ = bc.response_matrix(_counts())
	corrected, is_corr, residual = bc.correct_budget({'Graze': 0.0, 'Stand': 0.0}, classes, R)
	assert corrected == {'Graze': 0.0, 'Stand': 0.0}
	assert not any(is_corr.values()) and residual == 0.0


def test_load_long_format_by_stream():
	with tempfile.TemporaryDirectory() as tmp:
		p = os.path.join(tmp, 'behaviour_confusion.csv')
		with open(p, 'w', newline='', encoding='utf-8') as f:
			w = csv.writer(f)
			w.writerow(['stream', 'gt_class', 'pred_class', 'count'])
			for (g, pc), n in _counts().items():
				w.writerow(['merged', g, pc, n])
			w.writerow(['static', 'Graze', 'Graze', 999])
		assert bc.load_confusion_counts(p, 'merged') == _counts()
		assert bc.load_confusion_counts(p, 'static') == {('Graze', 'Graze'): 999}


def test_min_support_excludes_rare_classes():
	counts = dict(_counts())
	counts[('Excrete', 'Graze')] = 16          # rare and never read correctly
	classes, R, support = bc.response_matrix(counts, min_support=30)
	assert classes == ['Graze', 'Stand'] and 'Excrete' not in support
	corrected, is_corr, _ = bc.correct_budget({'Graze': 100.0, 'Stand': 50.0, 'Excrete': 3.0},
											  classes, R)
	assert corrected['Excrete'] == 3.0 and is_corr['Excrete'] is False


def test_weakest_classes():
	classes, R, _ = bc.response_matrix(_counts())
	assert bc.weakest_classes(classes, R, threshold=0.7) == ['Stand']


if __name__ == '__main__':
	tests = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
	for t in tests:
		t()
		print(f"ok  {t.__name__}")
	print(f"{len(tests)} passed")
