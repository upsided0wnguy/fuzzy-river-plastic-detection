"""Sanity checks for the detection metrics.   Run:  python tests/test_metrics.py"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from fuzzyplastic.fuzzy_system import INPUTS, RULES, MamdaniFIS
from fuzzyplastic.metrics import EvalSet, box_iou


def test_iou():
    a = np.array([[0, 0, 10, 10]])
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]])
    np.testing.assert_allclose(box_iou(a, b)[0], [1.0, 50 / 150, 0.0])


def test_perfect_and_duplicates():
    gt = {"a.jpg": np.array([[0, 0, 10, 10], [20, 20, 30, 30]]), "b.jpg": np.zeros((0, 4))}
    dets = np.array([[0, 0, 10, 10], [20, 20, 30, 30], [0, 0, 10, 10], [50, 50, 60, 60]])
    names = ["a.jpg", "a.jpg", "a.jpg", "b.jpg"]
    es = EvalSet(names, dets, gt, ["a.jpg", "b.jpg"])
    scores = np.array([0.9, 0.8, 0.7, 0.6])          # duplicate and background box ranked last
    assert abs(es.average_precision(scores) - 1.0) < 1e-9
    r = es.at_threshold(scores, 0.75)
    assert (r["TP"], r["FP"], r["FN"]) == (2, 0, 0) and r["F1"] == 1.0
    r = es.at_threshold(scores, 0.0)
    assert (r["TP"], r["FP"]) == (2, 2) and abs(r["FPPI"] - 1.0) < 1e-9
    f1, tau = es.best_f1(scores)
    assert f1 == 1.0 and tau == 0.8
    bad = np.array([0.1, 0.2, 0.9, 0.95])            # duplicate + background ranked first
    assert es.average_precision(bad) < 1.0


def test_rule_coverage():
    """Every input combination must fire at least one rule (no undefined centroid)."""
    grid = np.linspace(0, 1, 6)
    mesh = np.meshgrid(*[grid] * len(INPUTS), indexing="ij")
    X = {v: m.ravel() for v, m in zip(INPUTS, mesh)}
    fis = MamdaniFIS()
    W = fis.rule_strengths(X)
    assert (W.max(axis=1) >= 0.5 - 1e-9).all(), "some inputs fire no rule"
    for drop in INPUTS:
        if drop == "c":
            continue
        W = MamdaniFIS(drop=(drop,)).rule_strengths(X)
        assert (W.max(axis=1) > 0).all()
    assert len(RULES) == 14


if __name__ == "__main__":
    test_iou()
    test_perfect_and_duplicates()
    test_rule_coverage()
    print("OK: metric and rule-coverage tests passed.")
