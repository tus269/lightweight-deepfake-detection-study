"""Session-aware pooled estimate of the registered distillation gain (KD - E0, 3-OOD video AUROC).

Post hoc. Reads the frozen result files of the sessions that trained E0 and KD with the registered
recipe in the same session: the confirmatory session (S1), the new-seed session (S6), and the
same-code rerun (S7). Prints each session's seed-paired gain, the mean over all seed pairs with a
t-interval, and the mean over the session means with a t-interval over sessions, which carries the
between-session variance.
"""
import json
from pathlib import Path

import numpy as np
from scipy import stats

WORK = Path(__file__).resolve().parents[4] / "work"
A7 = json.loads((WORK / "BAKD_addendum7/results/addendum7_results.json").read_text())
A8 = json.loads((WORK / "BAKD_addendum8/results/addendum8_results.json").read_text())


def vals(d):
    return list(d.values()) if isinstance(d, dict) else list(d)


def t90(x):
    x = np.asarray(x, float)
    h = stats.t.ppf(0.95, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return round(x.mean(), 2), round(x.mean() - h, 2), round(x.mean() + h, 2), len(x)


sessions = {
    "S1 confirmatory": vals(A7["contrasts_3ood"]["KD - E0"]["confirmatory"]["per_seed"]),
    "S6 new seeds": vals(A7["contrasts_3ood"]["KD - E0"]["new"]["per_seed"]),
    "S7 same-code rerun": vals(A8["kd_gain_by_checkpoint_3ood"]["KD-W - E0-W @best"]["per_seed"]),
}
for name, d in sessions.items():
    print(name, np.round(d, 2), t90(d))
pairs = [v for d in sessions.values() for v in d]
print("all seed pairs", t90(pairs))
print("over session means", t90([np.mean(d) for d in sessions.values()]))
