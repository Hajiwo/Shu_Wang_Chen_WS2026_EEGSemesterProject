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
# # Tracking robustness: name-locked change (H5, H6) under the authors' choices
#
# Our tracking branch deviates from the authors in: ICA (ours vs their
# hand-picked ICs), sampling rate (100 vs 500 Hz) and the channel set of the
# GFP (47 EEG vs their 49 = EEG + 2 EOG, see bjh_09_plot_xcorr_cond_pool.m).
#
# | variant | ICA | rate | channels |
# |---|---|---|---|
# | A ours | ours | 100 Hz | 47 |
# | B | ours | 500 Hz | 47 |
# | C | authors' | 100 Hz | 47 |
# | E | authors' | 500 Hz | 47 |
# | D authors | authors' | 500 Hz | 49 |
#
# Cache: rows are recomputed when NB_VERSION or (variant B, our ICA) the
# subject's pipeline_version changes.

# %%
import json
import warnings

import mne
import numpy as np
import pandas as pd

from src import config as cfg, dataio, group, preprocessing, tracking

mne.set_log_level("error")
warnings.filterwarnings("ignore", message=".*encountered in (matmul|slogdet|det)", category=RuntimeWarning)
OUT = cfg.TABLE_ROOT / "tracking_robustness_subjects.csv"
I_B, I_A = cfg.N_SEG_AROUND_NAME - 1, cfg.N_SEG_AROUND_NAME
NB_VERSION = "2026-12-14"
ALL_VARIANTS = ("B", "C", "D", "E")
USES_OUR_PIPELINE = {"B"}


def cache_key(s, variant):
    up = "authors"
    if variant in USES_OUR_PIPELINE:
        up = json.load(open(cfg.TABLE_ROOT / f"sub-{s}_results.json"))["pipeline_version"]
    return f"{NB_VERSION}|{up}"


def name_locked_rows(s, variant, raw_clean, starts, ev, att_story, sfreq):
    blocks = tracking.load_blocks(tracking.prepare_tracking_raw(raw_clean), starts, att_story, sfreq=sfreq)
    res = tracking.name_locked_xcorr(blocks, ev, att_story, kind="name")
    row = dict(subject=s, variant=variant, n_ch=blocks[0].eeg.shape[0], sfreq=sfreq, cache_key=cache_key(s, variant))
    for c in ("all", "omni", "beam"):
        for k in ("att", "ign"):
            row[f"{c}_{k}_before"], row[f"{c}_{k}_after"] = res[c][k][I_B], res[c][k][I_A]
    return row


def run_subject(s, variants=ALL_VARIANTS):
    r = json.load(open(cfg.TABLE_ROOT / f"sub-{s}_results.json"))
    att_story = int(dataio.load_participants().loc[s, "att_story"])
    raw = dataio.read_raw(s)
    starts = dataio.block_onsets(raw)
    ev = dataio.make_event_table(raw, s)
    raw = preprocessing.crop_to_task(raw, starts)
    rows = []
    if "B" in variants:
        ours = preprocessing.clean_raw(raw, mne.preprocessing.read_ica(cfg.DERIV_ROOT / f"sub-{s}_ica.fif"),
                                       r["ica_excluded"], r["bad_channels"])
        rows.append(name_locked_rows(s, "B", ours, starts, ev, att_story, 500.0))
        del ours
    if not set(variants) & {"C", "D", "E"}:
        return rows
    auth = preprocessing.apply_authors_ica(raw, dataio.load_authors_ica(s))
    del raw
    auth47 = auth.copy().set_eeg_reference("average", verbose="error")
    for v, sf in (("C", 100.0), ("E", 500.0)):
        if v in variants:
            rows.append(name_locked_rows(s, v, auth47, starts, ev, att_story, sf))
    del auth47
    if "D" in variants:
        auth.set_channel_types({ch: "eeg" for ch in cfg.EOG_CHANNELS})  # authors: CAR + GFP over all 49
        auth.set_eeg_reference("average", verbose="error")
        rows.append(name_locked_rows(s, "D", auth, starts, ev, att_story, 500.0))
    return rows


# %%
done = pd.read_csv(OUT, dtype={"subject": str}) if OUT.exists() else pd.DataFrame(columns=["subject", "variant"])
if "cache_key" not in done:
    done["cache_key"] = ""
for s in cfg.subject_list():
    have = done.loc[done["subject"] == s].drop_duplicates("variant").set_index("variant")["cache_key"]
    missing = [v for v in ALL_VARIANTS if have.get(v) != cache_key(s, v)]
    if not missing:
        continue
    stale = (done["subject"] == s) & done["variant"].isin(missing)
    done = pd.concat([done[~stale], pd.DataFrame(run_subject(s, missing))], ignore_index=True)
    done.to_csv(OUT, index=False)
    print(f"sub-{s} done", flush=True)

# %% [markdown]
# ## Statistics per variant

# %%
g = group.load_group()
df = g["df"]
rob = pd.read_csv(OUT, dtype={"subject": str})
p3_rob = pd.read_csv(cfg.TABLE_ROOT / "p3_robustness_subjects.csv", dtype={"subject": str})
p3_auth = p3_rob.query("variant == 'D' and cond == 'name'").set_index("subject")["peak_amp_uV"].loc[df.index]


def deltas(variant):
    if variant == "A":
        cols = {f"{c}_{k}_{t}": df[f"name_{c}_{k}_{t}"] for c in ("all", "omni", "beam")
                for k in ("att", "ign") for t in ("before", "after")}
        return pd.DataFrame(cols)
    return rob[rob.variant == variant].set_index("subject").loc[df.index]


rows = []
for v in "ABCED":
    d = deltas(v)
    da, di = d.all_att_after - d.all_att_before, d.all_ign_after - d.all_ign_before
    tests = {
        "H5 ignored after > before (paper Z = 3.67)": group.signrank(d.all_ign_after, d.all_ign_before),
        "H5 attended after vs before (paper Z = 2.69)": group.signrank(d.all_att_after, d.all_att_before),
        "H5 delta ign vs delta att (paper Z = 1.58, p = .114)": group.signrank(di, da),
        "H6 delta att vs delta ign (paper r = .41, p = .06)": group.pearson(da, di),
        "H6 P3 (ours) vs delta att (paper r = .48)": group.pearson(df.p3_amp_name, da),
        "H6 P3 (authors' pipeline) vs delta att (paper r = .48)": group.pearson(p3_auth, da),
        "H6 P3 (authors' pipeline) vs delta ign (paper r = .54)": group.pearson(p3_auth, di),
        "H7 delta att omni vs beam (paper n.s.)": group.signrank(d.omni_att_after - d.omni_att_before,
                                                               d.beam_att_after - d.beam_att_before),
        "H7 delta ign omni vs beam (paper n.s.)": group.signrank(d.omni_ign_after - d.omni_ign_before,
                                                               d.beam_ign_after - d.beam_ign_before),
    }
    for name, t in tests.items():
        rows.append(dict(test=name, variant=v, stat=round(t.get("z", t.get("r")), 2), p=round(t["p"], 3)))
table = pd.DataFrame(rows).pivot(index="test", columns="variant", values=["stat", "p"]).swaplevel(axis=1).sort_index(axis=1)
pd.set_option("display.width", 250)
print(table.to_string())
table.to_csv(cfg.TABLE_ROOT / "tracking_robustness_stats.csv")
