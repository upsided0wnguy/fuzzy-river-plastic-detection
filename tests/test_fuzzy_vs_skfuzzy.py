"""Cross-check the vectorised Mamdani FIS against scikit-fuzzy's ControlSystem.

Run:  python tests/test_fuzzy_vs_skfuzzy.py
Both use the same membership functions, min/max operators and centroid defuzzification;
small differences come only from scikit-fuzzy's discretised input universes.
"""

from __future__ import annotations

import sys
from functools import reduce
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from fuzzyplastic.fuzzy_system import (DEFAULT_PARAMS, INPUTS, OUTPUT_MF, RULES, MamdaniFIS,
                                       term_corners)


def build_skfuzzy(params):
    import skfuzzy as fuzz
    from skfuzzy import control as ctrl

    xin = np.linspace(0, 1, 2001)
    ants = {}
    for var, (_, _terms) in INPUTS.items():
        a = ctrl.Antecedent(xin, var)
        for term, abcd in term_corners(var, params[var]).items():
            a[term] = fuzz.trapmf(xin, list(abcd))
        ants[var] = a
    yout = np.linspace(0, 1, 101)
    p = ctrl.Consequent(yout, "p", defuzzify_method="centroid")
    for term, abcd in OUTPUT_MF.items():
        p[term] = fuzz.trapmf(yout, list(abcd))
    rules = [ctrl.Rule(reduce(lambda x, y: x & y, [ants[v][t] for v, t in r.antecedent]), p[r.consequent])
             for r in RULES]
    return ctrl.ControlSystemSimulation(ctrl.ControlSystem(rules))


def main(n: int = 300, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    X = {v: rng.random(n) for v in INPUTS}
    ours = MamdaniFIS(DEFAULT_PARAMS).infer(X)
    sim = build_skfuzzy(MamdaniFIS(DEFAULT_PARAMS).params)
    theirs = np.empty(n)
    for i in range(n):
        for v in INPUTS:
            sim.input[v] = float(X[v][i])
        sim.compute()
        theirs[i] = sim.output["p"]
    diff = np.abs(ours - theirs)
    print(f"{n} random inputs: max |ours - skfuzzy| = {diff.max():.4f}, mean = {diff.mean():.4f}")
    assert diff.max() < 0.02, "Implementations disagree"
    print("OK: the NumPy Mamdani FIS matches scikit-fuzzy.")
    return float(diff.max())


if __name__ == "__main__":
    main()
