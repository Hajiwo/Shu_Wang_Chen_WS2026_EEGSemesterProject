"""
Replacement for the M2 linear mixed model (feedback: keep it simple; the LMM was not maximal).

One contrast per subject (after - before; ignored - attended; name - control) and an exact two-sided
sign-flip permutation test over all 2^n sign patterns (Wilcoxon for comparison). With one value per
subject the subject-specific effect is in the test, i.e. the maximal model. Needs the group table of the
main branch (results/tables/group_subject_measures.csv). A repeated-measures ANOVA is printed as a check
if statsmodels is installed. 

Run: uv run python notebooks/05_tracking_contrasts.py

"""
import itertools
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, ".")
from src import config as cfg  # noqa: E402

d = pd.read_csv(cfg.TABLE_ROOT / "group_subject_measures.csv", dtype={"subject": str})
n = len(d)
signs = np.array(list(itertools.product([1, -1], repeat=n)), dtype=np.int8)  # all 2^21 sign flips (exact test)


def signflip(x):
    x = np.asarray(x, float)
    null = (signs @ x) / n
    p = np.mean(np.abs(null) >= abs(x.mean()) - 1e-15)
    w = stats.wilcoxon(x)
    return f"mean {x.mean()*1e3:+.2f}e-3, {np.sum(x > 0)}/{n} subjects > 0, sign-flip p = {p:.4f} (Wilcoxon p = {w.pvalue:.4f})"


c = lambda ev, s: d[f"{ev}_all_{s}_delta"]  # after - before  # noqa: E731
tests = {
    "names: ignored after > before (dIgn)": c("name", "ign"),
    "names: attended after vs before (dAtt)": c("name", "att"),
    "names: dIgn - dAtt (window x stream)": c("name", "ign") - c("name", "att"),
    "control words: dIgn - dAtt": c("control", "ign") - c("control", "att"),
    "dIgn: name - control": c("name", "ign") - c("control", "ign"),
    "dAtt: name - control": c("name", "att") - c("control", "att"),
    "(dIgn - dAtt): name - control (3-way)": (c("name", "ign") - c("name", "att")) - (c("control", "ign") - c("control", "att")),
}
for k, x in tests.items():
    print(f"{k:42s} {signflip(x)}")

# check: repeated-measures ANOVA window x stream x event, one value per cell and subject
try:
    from statsmodels.stats.anova import AnovaRM
except ImportError:
    sys.exit(0)
long = [dict(subject=r.subject, event=ev, stream=s, window=w, y=getattr(r, f"{ev}_all_{s}_{w}"))
        for r in d.itertuples() for ev in ("name", "control") for s in ("att", "ign") for w in ("before", "after")]
print(AnovaRM(pd.DataFrame(long), "y", "subject", within=["event", "stream", "window"]).fit().anova_table.round(4))
