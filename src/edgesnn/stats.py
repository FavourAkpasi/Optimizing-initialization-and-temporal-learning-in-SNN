"""Paired comparison of a challenger with a reference, per dataset-size cell.

Per seed s:   Delta_s = F1(challenger)_s - F1(reference)_s     (Macro-F1)
Per cell:     mean Delta, its standard deviation over seeds, and the 95%
              confidence interval  mean +/- t * sd / sqrt(n_seeds)
              (t = the t-value for n_seeds - 1 degrees of freedom).
Reporting:    each cell's 95% CI is reported as it is ("in every cell the CI
              lies within [a, b]"). `non_inferior` (CI lower bound above
              -delta) is kept for the proposal's margin delta = 0.02, which
              is an open question for the supervisors.

No multiple-comparison correction (Holm) is applied: it corrects yes/no
decisions, and the results are reported as per-cell intervals (decided
2026-12-02).

Positive Delta = the challenger did better on that seed.
"""

import numpy as np
import pandas as pd
from scipy import stats as _st

KEYS = ["dataset", "n"]


def paired_deltas(results, challenger, reference, metric="test_macro_f1"):
    """One row per (dataset, n, seed) with both scores and their difference.

    Only seeds present for BOTH methods are kept (the pairing).
    """
    a = results[results["method"] == challenger].set_index(KEYS + ["seed"])[metric]
    b = results[results["method"] == reference].set_index(KEYS + ["seed"])[metric]
    paired = pd.concat({challenger: a, reference: b}, axis=1).dropna()
    paired["delta"] = paired[challenger] - paired[reference]
    return paired.reset_index()


def t_value(num_seeds, confidence=0.95):
    """Two-sided t-value for `num_seeds` paired values (e.g. 2.05 at 30)."""
    return float(_st.t.ppf(0.5 + confidence / 2, df=num_seeds - 1))


def summarize(deltas, delta_margin=0.02, confidence=0.95, planned_seeds=30):
    """Per cell: mean, sd, CI, verdict, and the CI half-width projected to
    `planned_seeds` seeds if the spread stays the same."""
    out = []
    for (dataset, n), g in deltas.groupby(KEYS):
        d = g["delta"].to_numpy()
        k = len(d)
        mean, sd = d.mean(), d.std(ddof=1)
        half = t_value(k, confidence) * sd / np.sqrt(k)
        planned_half = t_value(planned_seeds, confidence) * sd / np.sqrt(planned_seeds)
        out.append({
            "dataset": dataset, "n": n, "seeds": k,
            "mean_delta": mean, "sd_delta": sd,
            "ci_low": mean - half, "ci_high": mean + half, "ci_half_width": half,
            "non_inferior": bool(mean - half > -delta_margin),
            f"half_width_at_{planned_seeds}": planned_half,
        })
    return pd.DataFrame(out)


def seeds_needed(sd, target_half_width, confidence=0.95, max_seeds=1000):
    """Smallest number of seeds whose CI half-width is <= target, given sd."""
    for k in range(3, max_seeds + 1):
        if t_value(k, confidence) * sd / np.sqrt(k) <= target_half_width:
            return k
    return np.nan
