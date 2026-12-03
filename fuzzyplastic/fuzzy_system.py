"""Mamdani fuzzy inference system (proposal sections 5.3-5.5).

* Inputs: c (confidence), g (glare), t (turbidity), s (size), k (contrast), each in [0, 1].
* Membership functions: trapezoids forming a Ruspini partition (memberships sum to 1).
  Two-term inputs are set by a breakpoint b and a half-width w:
      Low  = trap(0, 0, b-w, b+w)        High = trap(b-w, b+w, 1, 1)
  Three-term inputs are set by two breakpoints b1 < b2 and a half-width w:
      Low  = trap(0, 0, b1-w, b1+w)
      Mid  = trap(b1-w, b1+w, b2-w, b2+w)
      High = trap(b2-w, b2+w, 1, 1)
* Output p (plastic likelihood) on [0, 1]: Low = tri(0, 0, 0.5), Medium = tri(0, 0.5, 1),
  High = tri(0.5, 1, 1).
* Inference: AND = min, implication = min (clipping), aggregation = max, centroid defuzzification.

The implementation is vectorised in NumPy so it scores ~100k detections per second, which makes
membership tuning (section 5.6) practical. tests/test_fuzzy_vs_skfuzzy.py checks it against
scikit-fuzzy's ControlSystem on random inputs.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# ----------------------------------------------------------------------------- variables
INPUTS: dict[str, tuple[str, tuple[str, ...]]] = {
    "c": ("Confidence", ("Low", "Medium", "High")),
    "g": ("Glare", ("Low", "High")),
    "t": ("Turbidity", ("Clear", "Murky")),
    "s": ("Size", ("Tiny", "Small", "Large")),
    "k": ("Contrast", ("Low", "High")),
}
OUTPUT_NAME = "Plastic likelihood"
OUTPUT_TERMS = ("Low", "Medium", "High")
OUTPUT_MF = {  # trapezoid corners (a, b, c, d) on the output universe [0, 1]
    "Low": (0.0, 0.0, 0.0, 0.5),
    "Medium": (0.0, 0.5, 0.5, 1.0),
    "High": (0.5, 1.0, 1.0, 1.0),
}


# ----------------------------------------------------------------------------- rules
@dataclass(frozen=True)
class Rule:
    rid: str
    antecedent: tuple[tuple[str, str], ...]   # ((variable, term), ...) joined by AND
    consequent: str                           # output term
    note: str = ""

    def text(self) -> str:
        cond = " AND ".join(f"{INPUTS[v][0]} is {t}" for v, t in self.antecedent)
        return f"{self.rid}: IF {cond} THEN p is {self.consequent}"


def _rule(rid: str, consequent: str, note: str, **antecedent: str) -> Rule:
    return Rule(rid, tuple(antecedent.items()), consequent, note)


# R1-R6 are the example rules printed in the proposal (table in section 5.4).
# R7-R14 complete the rule base so every combination of inputs fires at least one rule.
RULES: tuple[Rule, ...] = (
    _rule("R1", "High", "confident detection without glare", c="High", g="Low"),
    _rule("R2", "High", "bright object that stands out from the water", c="High", g="High", k="High"),
    _rule("R3", "Low", "likely sun glint inside a glare field", c="Medium", g="High", k="Low"),
    _rule("R4", "Medium", "faded item in muddy water", c="Low", t="Murky", s="Small", k="High"),
    _rule("R5", "Low", "weak detection in clear water", c="Low", t="Clear"),
    _rule("R6", "Low", "likely wave crest or noise", s="Tiny", k="Low"),
    _rule("R7", "Medium", "confident, but blends into a bright surface", c="High", g="High", k="Low"),
    _rule("R8", "High", "clear object without glare", c="Medium", g="Low", k="High"),
    _rule("R9", "Medium", "medium score and weak contrast", c="Medium", g="Low", k="Low"),
    _rule("R10", "Medium", "bright and contrasted, medium score", c="Medium", g="High", k="High"),
    _rule("R11", "High", "contrasted object in muddy water", c="Medium", t="Murky", k="High"),
    _rule("R12", "Medium", "large contrasted object in muddy water", c="Low", t="Murky", s="Large", k="High"),
    _rule("R13", "Low", "tiny weak detection in muddy water", c="Low", t="Murky", s="Tiny", k="High"),
    _rule("R14", "Low", "weak, low-contrast detection in muddy water", c="Low", t="Murky", k="Low"),
)


# ----------------------------------------------------------------------------- parameters
DEFAULT_PARAMS: dict[str, dict[str, float]] = {
    "c": {"b1": 0.25, "b2": 0.55, "w": 0.10},
    "g": {"b": 0.10, "w": 0.08},
    "t": {"b": 0.35, "w": 0.10},
    "s": {"b1": 0.45, "b2": 0.65, "w": 0.06},
    "k": {"b": 0.30, "w": 0.10},
}

# Order and search bounds of the 12 tunable numbers (used by scripts/06_tune_membership.py).
PARAM_KEYS: tuple[tuple[str, str], ...] = (
    ("c", "b1"), ("c", "b2"), ("c", "w"),
    ("g", "b"), ("g", "w"),
    ("t", "b"), ("t", "w"),
    ("s", "b1"), ("s", "b2"), ("s", "w"),
    ("k", "b"), ("k", "w"),
)
PARAM_BOUNDS: dict[tuple[str, str], tuple[float, float]] = {
    ("c", "b1"): (0.08, 0.50), ("c", "b2"): (0.30, 0.85), ("c", "w"): (0.01, 0.15),
    ("g", "b"): (0.02, 0.70), ("g", "w"): (0.01, 0.25),
    ("t", "b"): (0.05, 0.90), ("t", "w"): (0.01, 0.30),
    ("s", "b1"): (0.10, 0.70), ("s", "b2"): (0.25, 0.95), ("s", "w"): (0.01, 0.15),
    ("k", "b"): (0.05, 0.85), ("k", "w"): (0.01, 0.30),
}


def n_terms(var: str) -> int:
    return len(INPUTS[var][1])


def sanitize_params(params: dict) -> dict:
    """Return a copy whose breakpoints form a valid Ruspini partition on [0, 1]."""
    out = {}
    for var in INPUTS:
        prm = dict(DEFAULT_PARAMS[var])
        prm.update({k: float(v) for k, v in (params.get(var) or {}).items()})
        if n_terms(var) == 3:
            b1 = float(np.clip(prm["b1"], 0.02, 0.96))
            b2 = float(np.clip(prm["b2"], 0.04, 0.98))
            if b2 < b1:
                b1, b2 = b2, b1
            if b2 - b1 < 0.02:
                mid = (b1 + b2) / 2.0
                b1, b2 = max(0.02, mid - 0.01), min(0.98, mid + 0.01)
            w_max = min(b1, (b2 - b1) / 2.0, 1.0 - b2)
            out[var] = {"b1": b1, "b2": b2, "w": float(np.clip(prm["w"], 0.005, max(0.005, w_max)))}
        else:
            b = float(np.clip(prm["b"], 0.01, 0.99))
            w_max = min(b, 1.0 - b)
            out[var] = {"b": b, "w": float(np.clip(prm["w"], 0.005, max(0.005, w_max)))}
    return out


def term_corners(var: str, prm: dict) -> dict[str, tuple[float, float, float, float]]:
    """Trapezoid corners (a, b, c, d) of every linguistic term of one input."""
    terms = INPUTS[var][1]
    if len(terms) == 3:
        b1, b2, w = prm["b1"], prm["b2"], prm["w"]
        corners = [(0.0, 0.0, b1 - w, b1 + w), (b1 - w, b1 + w, b2 - w, b2 + w), (b2 - w, b2 + w, 1.0, 1.0)]
    else:
        b, w = prm["b"], prm["w"]
        corners = [(0.0, 0.0, b - w, b + w), (b - w, b + w, 1.0, 1.0)]
    return dict(zip(terms, corners))


def params_to_vector(params: dict) -> np.ndarray:
    return np.array([params[v][k] for v, k in PARAM_KEYS], dtype=float)


def vector_to_params(vec) -> dict:
    params: dict[str, dict[str, float]] = {v: {} for v in INPUTS}
    for (v, k), x in zip(PARAM_KEYS, vec):
        params[v][k] = float(x)
    return sanitize_params(params)


def save_params(params: dict, path: str | Path, meta: dict | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"params": sanitize_params(params), "meta": meta or {}}, f, indent=2)


def load_params(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return sanitize_params(data["params"] if "params" in data else data)


def describe_params(params: dict) -> str:
    """Markdown table of every membership function."""
    lines = ["| Input | Term | Trapezoid (a, b, c, d) |", "| --- | --- | --- |"]
    for var, (name, _) in INPUTS.items():
        for term, (a, b, c, d) in term_corners(var, params[var]).items():
            lines.append(f"| {name} ({var}) | {term} | ({a:.3f}, {b:.3f}, {c:.3f}, {d:.3f}) |")
    for term in OUTPUT_TERMS:
        a, b, c, d = OUTPUT_MF[term]
        lines.append(f"| {OUTPUT_NAME} (p) | {term} | ({a:.3f}, {b:.3f}, {c:.3f}, {d:.3f}) |")
    return "\n".join(lines)


def init_params_from_features(train_df, cfg: dict | None = None) -> dict:
    """Hand-designed starting point (P1): breakpoints from training-set feature histograms.

    * Size (3 terms): 33rd and 66th percentiles of training detections.
    * Glare, contrast (2 terms): median of training detections.
    * Turbidity (2 terms): median over training images (one value per image).
    * Confidence: fixed from the config, because a detector's scores on its own training
      images are over-confident and their percentiles would mislead.
    Degenerate percentiles (e.g. most boxes have zero glare) fall back to the defaults.
    """
    p = {v: dict(DEFAULT_PARAMS[v]) for v in INPUTS}
    fz = (cfg or {}).get("fuzzy", {}) or {}
    if "confidence_breakpoints" in fz:
        p["c"]["b1"], p["c"]["b2"] = map(float, fz["confidence_breakpoints"])
    if "confidence_width" in fz:
        p["c"]["w"] = float(fz["confidence_width"])
    if train_df is None or len(train_df) == 0:
        return sanitize_params(p)

    s = train_df["s"].to_numpy(float)
    q33, q66 = np.percentile(s, [33, 66])
    if q66 - q33 > 0.03:
        p["s"] = {"b1": float(q33), "b2": float(q66), "w": float(min(0.08, (q66 - q33) / 3))}

    for var in ("g", "k"):
        med = float(np.median(train_df[var].to_numpy(float)))
        if 0.03 <= med <= 0.9:
            p[var] = {"b": med, "w": float(min(0.10, med / 2, (1 - med) / 2))}

    t_img = train_df.groupby("image")["t"].first().to_numpy(float)
    med = float(np.median(t_img))
    if 0.03 <= med <= 0.9:
        p["t"] = {"b": med, "w": float(min(0.10, med / 2, (1 - med) / 2))}
    return sanitize_params(p)


# ----------------------------------------------------------------------------- inference
def trapmf(x, a: float, b: float, c: float, d: float) -> np.ndarray:
    """Trapezoidal membership, with shoulders when a == b or c == d."""
    x = np.asarray(x, dtype=float)
    y = np.zeros_like(x)
    if b > a:
        m = (x > a) & (x < b)
        y[m] = (x[m] - a) / (b - a)
    m = (x >= b) & (x <= c)
    y[m] = 1.0
    if d > c:
        m = (x > c) & (x < d)
        y[m] = (d - x[m]) / (d - c)
    return y


def _column(X, var: str) -> np.ndarray:
    col = X[var]
    arr = col.to_numpy(dtype=float) if hasattr(col, "to_numpy") else np.asarray(col, dtype=float)
    return np.clip(np.atleast_1d(arr), 0.0, 1.0)


class MamdaniFIS:
    """Vectorised Mamdani inference over the rule base.

    drop: input variables to remove (ablation study). Their clauses are deleted from every rule;
          rules left without any clause are removed and duplicates are merged.
    """

    def __init__(self, params: dict | None = None, rules=RULES, drop=(), n_points: int = 101):
        self.params = sanitize_params(params or DEFAULT_PARAMS)
        self.drop = tuple(drop)
        kept, seen = [], set()
        for r in rules:
            ante = tuple((v, t) for v, t in r.antecedent if v not in self.drop)
            if not ante or (ante, r.consequent) in seen:
                continue
            seen.add((ante, r.consequent))
            kept.append(Rule(r.rid, ante, r.consequent, r.note))
        self.rules = tuple(kept)
        self.used_vars = tuple(v for v in INPUTS if any(v == a for r in self.rules for a, _ in r.antecedent))
        self.y = np.linspace(0.0, 1.0, n_points)
        self.out_mf = {t: trapmf(self.y, *OUTPUT_MF[t]) for t in OUTPUT_TERMS}
        self._by_consequent = {t: [j for j, r in enumerate(self.rules) if r.consequent == t]
                               for t in OUTPUT_TERMS}

    def memberships(self, X) -> dict[str, dict[str, np.ndarray]]:
        out = {}
        for var in self.used_vars:
            x = _column(X, var)
            out[var] = {t: trapmf(x, *abcd) for t, abcd in term_corners(var, self.params[var]).items()}
        return out

    def rule_strengths(self, X) -> np.ndarray:
        """Firing strength of every rule, shape (N, n_rules)."""
        mu = self.memberships(X)
        n = len(_column(X, self.used_vars[0]))
        W = np.empty((n, len(self.rules)))
        for j, r in enumerate(self.rules):
            w = np.ones(n)
            for var, term in r.antecedent:
                w = np.minimum(w, mu[var][term])
            W[:, j] = w
        return W

    def infer(self, X, chunk: int = 20000) -> np.ndarray:
        """Crisp plastic likelihood p in [0, 1] for every row of X (DataFrame or dict of arrays)."""
        n = len(_column(X, self.used_vars[0]))
        p = np.zeros(n)
        for s0 in range(0, n, chunk):
            part = {v: _column(X, v)[s0:s0 + chunk] for v in self.used_vars}
            W = self.rule_strengths(part)
            agg = np.zeros((W.shape[0], self.y.size))
            for term, idx in self._by_consequent.items():
                if idx:
                    level = W[:, idx].max(axis=1)
                    np.maximum(agg, np.minimum(level[:, None], self.out_mf[term][None, :]), out=agg)
            den = agg.sum(axis=1)
            num = agg @ self.y
            p[s0:s0 + chunk] = np.where(den > 0, num / np.maximum(den, 1e-12), 0.0)
        return p

    def score(self, X, tie_break: float = 1e-3) -> np.ndarray:
        """Final detection score: p plus a tiny share of the detector confidence.

        The centroid often gives identical p values for whole groups of boxes; the tie-break
        keeps the detector's order inside such a group, which matters for mAP.
        """
        return self.infer(X) + tie_break * _column(X, "c")

    def explain(self, x_row) -> list[tuple[Rule, float]]:
        """Rules that fire for one detection, strongest first."""
        X = {v: np.atleast_1d(float(x_row[v])) for v in self.used_vars}
        w = self.rule_strengths(X)[0]
        order = np.argsort(-w)
        return [(self.rules[j], float(w[j])) for j in order if w[j] > 0]
