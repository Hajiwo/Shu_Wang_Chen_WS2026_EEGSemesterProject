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
# # Milestone 3 - first subject analysed (sub-001)
#
# Re-analysis of Holtze et al. (2021), *Are they calling my name?* (OpenNeuro ds003516).
#
# This notebook runs the complete single-subject pipeline:
#
# 1. load + sanity-check the data (events, montage, filters, envelopes)
# 2. preprocessing: bad channels -> ICA (extended Infomax) -> automatic IC labelling (ICLabel + EOG)
# 3. ERP to the own name vs control words, P3 measures, cluster permutation test
# 4. speech-envelope tracking: cross-correlation GFP (replication) + name-locked + TRF (extension)
#
# Run as a script with `uv run python notebooks/01_first_subject.py` or open it as a
# notebook (jupytext). Figures go to `results/figures/sub-001/`, numbers to `results/tables/`.

# %%
import json
import sys
import warnings

import matplotlib

if "ipykernel" not in sys.modules:  # running as a plain script -> no GUI windows
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd

from src import checks, config as cfg, dataio, erp, plotting, preprocessing, tracking

SUBJECT = "001"
mne.set_log_level("error")
# Apple M4 + Accelerate BLAS emit spurious "encountered in matmul/slogdet"
# warnings; checks.check_blas_numerics() verifies the results are correct.
warnings.filterwarnings("ignore", message=".*encountered in (matmul|slogdet|det)", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning, module="autoreject")
cfg.DERIV_ROOT.mkdir(exist_ok=True)
cfg.TABLE_ROOT.mkdir(parents=True, exist_ok=True)
results = {"subject": SUBJECT, "mne_version": mne.__version__}


slide = plotting.SlideSet(plotting.M3Slide("overview"))
# ^ the results figure of the Milestone 3 slides (slide 2), filled below


def done(fig, name):
    """Save a figure and close it when running as a script."""
    print("saved", plotting.save(fig, SUBJECT, name))
    if "ipykernel" not in sys.modules:
        plt.close(fig)


# %% [markdown]
# ## 1. Load data and sanity checks

# %%
part = dataio.load_participants().loc[SUBJECT]
att_story = int(part["att_story"])
print(part[["gender", "age", "attended_ch", "cond_order", "incl"]].to_dict())

raw = dataio.read_raw(SUBJECT)
starts = dataio.block_onsets(raw)
events_df = dataio.make_event_table(raw, SUBJECT)  # asserts names == BIDS events
print("block onsets (s):", starts)
print(events_df.groupby(["kind", "cond"]).size())

print(checks.check_blas_numerics())
print(checks.check_montage(raw))
print("filter orders (MNE auto == paper):", checks.check_filter_orders())
print(checks.check_xcorr_against_numpy())
print(checks.check_block_alignment())

# %%
# Envelope sanity: extract_envelope.m uses a very short (order-4) FIR for the
# "15 Hz" low-pass - do the shipped envelopes really carry no power above 15 Hz?
env1, _ = dataio.load_envelopes(2)
f, p = mne.time_frequency.psd_array_welch(env1, cfg.SFREQ, n_fft=4096, verbose="error")
results["envelope_power_above_15Hz_pct"] = float(100 * p[f > 15].sum() / p.sum())
print(f"envelope power > 15 Hz: {results['envelope_power_above_15Hz_pct']:.1f} %")

# %%
# Keep only the audiobook blocks (calibration / beeps are not analysed).
raw = preprocessing.crop_to_task(raw, starts)

# %% [markdown]
# ## 2. Preprocessing
# ### 2a. Bad channels

# %%
bads, badch_df = preprocessing.detect_bad_channels(raw)
raw.info["bads"] = bads
results["bad_channels"] = bads
print("bad channels:", bads)
done(plotting.plot_bad_channel_z(badch_df), "01_bad_channel_screen")

# %% [markdown]
# ### 2b. ICA on 1-100 Hz, average-referenced, 1-s epochs

# %%
ica_epochs, ica_info = preprocessing.make_ica_epochs(raw)
results["ica_training"] = ica_info
print(ica_info)
ica = preprocessing.fit_ica(ica_epochs)
exclude, ic_df = preprocessing.label_ica(ica, ica_epochs)
results["ica_excluded"] = exclude
print(ic_df.loc[ic_df["exclude"]])

authors_ica = dataio.load_authors_ica(SUBJECT)
results["ica_vs_authors"] = checks.check_ica_matches_authors(ica, exclude, authors_ica, raw.ch_names)
print("removed ICs, ours vs authors:", json.dumps(results["ica_vs_authors"], indent=1))

ica.save(cfg.DERIV_ROOT / f"sub-{SUBJECT}_ica.fif", overwrite=True)
ic_df.to_csv(cfg.TABLE_ROOT / f"sub-{SUBJECT}_ica_labels.csv", index=False)
done(plotting.plot_excluded_ics(ica, ic_df, exclude), "02_ica_removed_components")
slide.ica(ica, ic_df, exclude, results["ica_vs_authors"])
del ica_epochs

# %% [markdown]
# ### 2c. Cleaned data in two references
# ERP / P3 branch: **nose reference**, as the authors. Tracking: average
# reference, as the authors. The ICA is fit on average-referenced data (ICLabel
# needs it), so the channel mean (= what the average reference removes) is
# cleaned separately: it is regressed on the IC time courses and the artefact
# ICs' share is removed (`preprocessing.clean_raw_nose`).

# %%
ref_w, results["ica_ref_weights_r2"] = preprocessing.ic_reference_weights(raw, ica)
print(f"channel mean explained by the ICs: R^2 = {results['ica_ref_weights_r2']:.2f}")
print(checks.check_nose_cleaning(raw, ica, exclude, bads, ref_w))
raw_nose = preprocessing.clean_raw_nose(raw, ica, exclude, bads, ref_w)
done(plotting.plot_blink_before_after(raw, raw_nose), "03_blinks_before_after_ica")
slide.blinks(raw, raw_nose)
raw_clean = preprocessing.clean_raw(raw, ica, exclude, bads)  # average reference, for tracking

# %% [markdown]
# ## 3. ERP: own name vs control word (nose reference, 0.1-40 Hz, epochs -1 ... 1.5 s)

# %%
raw_erp = erp.filter_for_erp(raw_nose)
done(plotting.plot_psd_before_after(raw, raw_erp), "10_psd_before_after")
slide.psd(raw, raw_erp)
del raw_nose
epochs = erp.make_epochs(raw_erp, events_df)
print("epochs per type:", checks.check_epochs(epochs))
del raw_erp

# The authors' TBT rejection (cfg.ERP_REJECTION): |x| > 150 uV marks a channel,
# <= 2 bad channels are interpolated, otherwise the epoch is dropped.
epochs_clean, rej = erp.reject_epochs(epochs)
results["erp_epochs_kept"] = {k: len(epochs_clean[k]) for k in ("name", "control")}
results["erp_epochs_interpolated_channels"] = rej["n_interp"]
print("epochs kept:", results["erp_epochs_kept"], "| interpolated channel-epochs:", rej["n_interp"])

p3 = {
    k: erp.p3_measures(epochs_clean[k].average())
    for k in ("name", "control", "name/omni", "name/beam")
}
results["p3"] = p3
print(json.dumps(p3, indent=1))
done(plotting.plot_erp_pz(epochs_clean, p3=p3["name"]), "04_erp_pz_name_vs_control")
done(plotting.plot_p3_topo(epochs_clean, p3["name"]["peak_lat_s"]), "05_p3_topographies")
done(plotting.plot_erp_butterfly(epochs_clean, "name"), "11_erp_butterfly_name")
slide.butterfly(epochs_clean, "name")
slide.erp(epochs_clean, p3["name"])

# %%
t_obs, clusters, p_vals, c_times = erp.cluster_test_name_vs_control(epochs_clean)  # one-sided t
results["cluster_min_p"] = float(min(p_vals, default=np.nan))
results["cluster_sig"] = [
    dict(p=float(p), t_start=float(c_times[c.any(1)].min()), t_end=float(c_times[c.any(1)].max()),
         n_channels=int(c.any(0).sum()))
    for c, p in zip(clusters, p_vals) if p < 0.05
]
print("significant clusters:", results["cluster_sig"])
done(plotting.plot_cluster_result(t_obs, clusters, p_vals, c_times, epochs_clean.info), "06_cluster_test")
slide.cluster(t_obs, clusters, p_vals, c_times, epochs_clean.info)
epochs_clean.save(cfg.DERIV_ROOT / f"sub-{SUBJECT}_erp-epo.fif", overwrite=True)

# %% [markdown]
# ## 4. Speech-envelope tracking
# ### 4a. Consecutive 5-s segments (blocks 2-5): replication of Fig. 4

# %%
raw_t = tracking.prepare_tracking_raw(raw_clean)
blocks = tracking.load_blocks(raw_t, starts, att_story)
subj_idx = cfg.subject_list().index(SUBJECT)  # row in the authors' control order
ctrl_order = dataio.load_control_order()[subj_idx]
xres = tracking.consecutive_xcorr(blocks, control_order=ctrl_order)
lags = xres["lags"]
peak = {k: float(lags[(lags >= 0) & (lags <= 0.5)][np.argmax(xres["gfp"][k][(lags >= 0) & (lags <= 0.5)])])
        for k in ("att", "ign")}
results["xcorr_summary_0_500ms"] = xres["summary"]
results["xcorr_peak_lag_s"] = peak
for k in ("att", "ign"):  # each stream against its own permutation null
    null = xres["null_summary"][k]
    results[f"xcorr_{k}_vs_null_p"] = float((np.sum(null >= xres["summary"][k]) + 1) / (len(null) + 1))
print(results["xcorr_summary_0_500ms"], peak, results["xcorr_att_vs_null_p"], results["xcorr_ign_vs_null_p"])
done(plotting.plot_xcorr_gfp(xres), "07_xcorr_gfp")
slide.xcorr(xres)

# %% [markdown]
# ### 4b. Segments relative to the name onset (Fig. 5 for one subject)
# Our addition: the identical analysis locked to the **control words**. The
# ignored story was muted for 700 ms from each name onset (the name replaces a
# sentence-final verb and plays in that gap), so the "after" segment
# starts with speech resuming after silence (a strong acoustic onset), and it
# overlaps the P3. Control words share the sentence-final position but have
# neither the inserted name nor the muting.

# %%
i_before, i_after = cfg.N_SEG_AROUND_NAME - 1, cfg.N_SEG_AROUND_NAME
# Control words with a name in -6.5...+5.6 s would carry the name's P3 / muting
# onset into their before/after segments -> excluded (only the two segments
# next to the word are guaranteed name-free; outer segments may contain names).
ctrl_clean = tracking.clean_control_words(events_df)
results["control_words_used"] = int(len(ctrl_clean))
print(f"control words used: {len(ctrl_clean)} / 40")
nres_ctrl = tracking.name_locked_xcorr(blocks, pd.concat([events_df.query("kind == 'name'"), ctrl_clean]),
                                       att_story, kind="control")
# Names: all 40 (replication) and subsampled to the control-word count, because
# the GFP of an average has a noise floor ~ 1/sqrt(n events).
n_ctrl = {"all": len(ctrl_clean), **ctrl_clean["cond"].value_counts().reindex(["omni", "beam"], fill_value=0).to_dict()}
nres = tracking.name_locked_xcorr(blocks, events_df, att_story, kind="name", match_n=n_ctrl)
for key, res in (("name_locked", nres), ("name_locked_matched", nres["matched"]), ("control_locked", nres_ctrl)):
    results[key] = {
        cond: {k: dict(before=float(v[i_before]), after=float(v[i_after])) for k, v in res[cond].items()}
        for cond in ("all", "omni", "beam")
    }
print(json.dumps({k: results[k]["all"] for k in ("name_locked", "name_locked_matched", "control_locked")}, indent=1))
done(plotting.plot_name_locked(nres, nres_ctrl), "08_name_locked_tracking")
slide.name_locked(nres, nres_ctrl)

# %% [markdown]
# ### 4c. Extension: forward TRF with both envelopes

# %%
trf = tracking.fit_trf(blocks)
results["trf"] = dict(
    alpha=trf["alpha"],
    alpha_rel=trf["alpha_rel"],  # alpha / n_samples, chosen by leave-one-block-out CV
    alpha_at_floor=bool(trf["alpha_at_floor"]),
    alpha_at_upper_edge=bool(trf["alpha_at_upper_edge"]),
    hf_power_pct=trf["hf_power_pct"],  # QA: TRF power > 20 Hz (should be small)
    cv_r_by_alpha_rel={f"{a:g}": v for a, v in trf["cv_r_by_alpha"].items()},
    r_joint_mean=float(trf["r_joint"].mean()),
    r_att_only_mean=float(trf["r_att_only"].mean()),
    r_ign_only_mean=float(trf["r_ign_only"].mean()),
    gfp_peak_lag_att_s=float(trf["times"][np.argmax(trf["gfp_att"])]),
    gfp_peak_lag_ign_s=float(trf["times"][np.argmax(trf["gfp_ign"])]),
)
print(json.dumps(results["trf"], indent=1))
done(plotting.plot_trf(trf), "09_trf")
slide.trf(trf)

# %% [markdown]
# ## 5. Results figures for the Milestone 3 slides

# %%
print("saved", slide.save(SUBJECT))
# The batch pipeline (src/run_all.py) owns sub-XXX_results.json; this notebook
# writes its own file, which also holds the single-subject cluster test.
out_json = cfg.TABLE_ROOT / f"sub-{SUBJECT}_walkthrough.json"
with open(out_json, "w") as fh:
    json.dump(results, fh, indent=1, default=float)
print("wrote", out_json)
