# ---
# jupyter:
#   jupytext:
#     formats: py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # P3 robustness: which of our pipeline changes moves the P3 statistics?
#
# The P3 statistics that depend on single-subject amplitude/latency (H2, H3
# latency, H6) are sensitive to three steps: ICA (ours vs the authors'
# hand-picked ICs), reference (nose vs average) and epoch rejection (TBT
# +-150 uV vs local autoreject). Each variant changes one step:
#
# | variant | ICA | reference | rejection |
# |---|---|---|---|
# | A ours (pipeline) | ours | nose | TBT |
# | B | ours | average | TBT |
# | F | ours | nose | autoreject |
# | C | authors' | average | TBT |
# | D authors | authors' | nose | TBT |
# | E | authors' | nose | autoreject |
#
# Cache: rows are recomputed when this notebook's NB_VERSION or (for the
# variants that use our ICA) the subject's pipeline_version changes.
#
# Filtering and epoching come first here and the spatial steps (ICA,
# reference, interpolation) after; both are linear, so this equals the
# pipeline order (checked: Pz ERPs differ by < 0.01 uV).

# %%
import json
import warnings

import mne
import numpy as np
import pandas as pd

from src import config as cfg, dataio, erp, group, preprocessing

mne.set_log_level("error")
warnings.filterwarnings("ignore", message=".*encountered in (matmul|slogdet|det)", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning, module="autoreject")
OUT = cfg.TABLE_ROOT / "p3_robustness_subjects.csv"
CONDS = ("name", "control", "name/omni", "name/beam")
NB_VERSION = "2026-12-14b"  # ERP 0.1-40 Hz, -1 s epochs (authors' variants are cached too)
ALL_VARIANTS = ("B", "C", "D", "E", "F")
USES_OUR_PIPELINE = {"B", "F"}  # depend on our ICA / bad channels


def cache_key(s, variant):
    up = "authors"
    if variant in USES_OUR_PIPELINE:
        up = json.load(open(cfg.TABLE_ROOT / f"sub-{s}_results.json"))["pipeline_version"]
    return f"{NB_VERSION}|{up}"


def p3_rows(subject, variant, ep, info):
    rows = []
    for k in CONDS:
        m = erp.p3_measures(ep[k].average())
        rows.append(dict(subject=subject, variant=variant, cond=k, n_epochs=len(ep[k]), **m, **info,
                         cache_key=cache_key(subject, variant)))
    return rows


def run_subject(s, variants=("B", "C", "D", "E", "F")):
    r = json.load(open(cfg.TABLE_ROOT / f"sub-{s}_results.json"))
    raw = dataio.read_raw(s)
    starts = dataio.block_onsets(raw)
    ev = dataio.make_event_table(raw, s)
    raw = preprocessing.crop_to_task(raw, starts)
    base = erp.make_epochs(erp.filter_for_erp(raw), ev)  # nose reference, not cleaned, 49 ch
    del raw
    rows = []
    ica = mne.preprocessing.read_ica(cfg.DERIV_ROOT / f"sub-{s}_ica.fif")
    auth_nose = preprocessing.apply_authors_ica(base, dataio.load_authors_ica(s))
    ours_nose = lambda: preprocessing.clean_raw_nose(base, ica, r["ica_excluded"], r["bad_channels"],
                                                     np.asarray(r["ica_ref_weights"]))
    spec = {  # variant: (cleaned epochs, rejection)
        "B": (lambda: preprocessing.clean_raw(base, ica, r["ica_excluded"], r["bad_channels"]), "tbt"),
        "F": (ours_nose, "autoreject"),
        "C": (lambda: auth_nose.copy().set_eeg_reference("average", verbose="error"), "tbt"),
        "D": (lambda: auth_nose, "tbt"),
        "E": (lambda: auth_nose, "autoreject"),
    }
    for variant in variants:
        make, method = spec[variant]
        clean, info = erp.reject_epochs(make(), method)
        rows += p3_rows(s, variant, clean, dict(n_dropped=info["n_dropped"], n_interp=info["n_interp"]))
    return rows


# %%
cols = ["subject", "variant", "cache_key"]
done = pd.read_csv(OUT, dtype={"subject": str}) if OUT.exists() else pd.DataFrame(columns=cols)
if "cache_key" not in done:
    done["cache_key"] = ""
for s in cfg.subject_list():
    have = done.loc[done["subject"] == s].drop_duplicates("variant").set_index("variant")["cache_key"]
    missing = [v for v in ALL_VARIANTS if have.get(v) != cache_key(s, v)]
    if not missing:
        continue
    new = pd.DataFrame(run_subject(s, missing))
    stale = (done["subject"] == s) & done["variant"].isin(missing)
    done = pd.concat([done[~stale], new], ignore_index=True)
    done.to_csv(OUT, index=False)
    print(f"sub-{s} done", flush=True)

# %% [markdown]
# ## Statistics per variant (A = our saved pipeline)

# %%
g = group.load_group()
df = g["df"]
rob = pd.read_csv(OUT, dtype={"subject": str})


P3_COLS = ["p3_mean_name", "p3_mean_control", "p3_amp_name", "p3_amp_omni", "p3_amp_beam",
           "p3_lat_omni", "p3_lat_beam"]


def wide(variant):
    """Per-subject P3 measures of one variant in the column names of group.load_group()."""
    if variant == "A":
        return df[P3_COLS]
    v = rob[rob.variant == variant].pivot(index="subject", columns="cond")
    return pd.DataFrame({
        "p3_mean_name": v["mean_amp_uV"]["name"], "p3_mean_control": v["mean_amp_uV"]["control"],
        "p3_amp_name": v["peak_amp_uV"]["name"], "p3_amp_omni": v["peak_amp_uV"]["name/omni"],
        "p3_amp_beam": v["peak_amp_uV"]["name/beam"], "p3_lat_omni": v["peak_lat_s"]["name/omni"],
        "p3_lat_beam": v["peak_lat_s"]["name/beam"],
    }).loc[df.index]


stats_rows = []
for variant in ("A", "B", "F", "C", "D", "E"):
    w = wide(variant)
    tests = {
        "H1 name > control (paper Z = 3.79)": group.signrank(w.p3_mean_name, w.p3_mean_control, "right"),
        "H2 P3 vs detections (paper rho = .37, p = .052)": group.spearman(df.det_mean, w.p3_amp_name, "right"),
        "H3 amplitude omni > beam (paper Z = 3.27)": group.signrank(w.p3_amp_omni, w.p3_amp_beam, "right"),
        "H3 latency omni < beam (paper Z = -2.62)": group.signrank(w.p3_lat_omni, w.p3_lat_beam, "left"),
        "H6 P3 vs delta att (paper r = .48, p = .03)": group.pearson(w.p3_amp_name, df.name_all_att_delta),
        "H6 P3 vs delta ign (paper r = .54, p = .01)": group.pearson(w.p3_amp_name, df.name_all_ign_delta),
    }
    for name, t in tests.items():
        stat = t.get("z", t.get("r"))
        stats_rows.append(dict(test=name, variant=variant, stat=round(stat, 2), p=round(t["p"], 3)))
    stats_rows.append(dict(test="mean name P3 amplitude (uV)", variant=variant, stat=round(w.p3_amp_name.mean(), 2), p=np.nan))
stats = pd.DataFrame(stats_rows)
table = stats.pivot(index="test", columns="variant", values=["stat", "p"]).swaplevel(axis=1).sort_index(axis=1)
pd.set_option("display.width", 250)
print(table.to_string())
counts = rob.drop_duplicates(["subject", "variant"]).groupby("variant")[["n_dropped", "n_interp"]].sum()
print("\nepochs dropped / channel-epochs interpolated, summed over subjects:\n", counts.to_string())
table.to_csv(cfg.TABLE_ROOT / "p3_robustness_stats.csv")
