"""Milestone 3, sub-001 with the Milestone-2 choices; only the changes the M2 feedback asked for.

M2 choices: PyPREP bad channels (flat / deviation / correlation), ICA copy 1-100 Hz with autoreject
on 1-s segments, Picard (extended), ICLabel eye / heart / muscle, common average for both analyses,
baseline -200 ... 0 ms, autoreject for the ERP epochs, posterior ROI (E04, E24, E29, E30) without
smoothing, TFCE. From the feedback: ICLabel p >= 0.5, epochs from -1000 ms, tracking 1-15 Hz,
TRF with both envelopes and a temporal-smoothness term (cross-correlation in the authors' windows).
Writes results/figures/sub-001/m3_slide_overview_m2.png and results/tables/sub-001_walkthrough_m2.json.
Run from the repository root: uv run python notebooks/01_first_subject_m2.py
"""
import json
import sys
import time
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from autoreject import AutoReject
from mne.preprocessing import ICA
from mne.stats import permutation_cluster_test, ttest_ind_no_p
from mne_icalabel import label_components
from pyprep.find_noisy_channels import NoisyChannels

sys.path.insert(0, ".")
from src import checks, config as cfg, dataio, erp, preprocessing, tracking  # noqa: E402

FIG_OUT = cfg.FIG_ROOT / "sub-001" / "m3_slide_overview_m2.png"
JSON_OUT = cfg.TABLE_ROOT / "sub-001_walkthrough_m2.json"

S = "001"
ROI = ["E04", "E24", "E29", "E30"]
T0 = time.time()
res = {}


def log(*a):
    print(f"[{time.time() - T0:5.0f} s]", *a, flush=True)


def tfce(epochs, n_perm=1000):
    ep = epochs.copy().pick("eeg").crop(0.0, None).decimate(cfg.CLUSTER_DECIM)
    adj, _ = mne.channels.find_ch_adjacency(ep.info, ch_type="eeg")
    X = [ep["name"].get_data().transpose(0, 2, 1), ep["control"].get_data().transpose(0, 2, 1)]
    t_obs, _, p, _ = permutation_cluster_test(
        X, threshold=dict(start=0, step=0.2), stat_fun=ttest_ind_no_p, n_permutations=n_perm,
        tail=1, adjacency=adj, seed=cfg.RANDOM_STATE, out_type="mask", verbose="error")
    p = p.reshape(t_obs.shape)
    sig = p < 0.05
    d = dict(min_p=float(p.min()), n_sig_points=int(sig.sum()))
    if sig.any():
        d.update(t_start=float(ep.times[sig.any(1)].min()), t_end=float(ep.times[sig.any(1)].max()),
                 n_channels=int(sig.any(0).sum()))
    return d


def cluster(epochs):
    t_obs, cl, p, times = erp.cluster_test_name_vs_control(epochs)
    return dict(min_p=float(min(p, default=np.nan)),
                sig=[dict(p=float(pp), t_start=float(times[c.any(1)].min()), t_end=float(times[c.any(1)].max()),
                          n_channels=int(c.any(0).sum())) for c, pp in zip(cl, p) if pp < 0.05])


def p3_all(ep):
    out = {}
    for k in ("name", "control", "name/omni", "name/beam"):
        ev = ep[k].average()
        win = (ev.times >= cfg.P3_WINDOW[0]) & (ev.times <= cfg.P3_WINDOW[1])
        out[k] = dict(roi_mean_raw_uV=float(ev.copy().pick(ROI).data.mean(0)[win].mean() * 1e6),
                      **erp.p3_measures(ev))
    return out


# ---- data ------------------------------------------------------------------
part = dataio.load_participants().loc[S]
att_story = int(part["att_story"])
raw = dataio.read_raw(S)
starts = dataio.block_onsets(raw)
events_df = dataio.make_event_table(raw, S)
raw = preprocessing.crop_to_task(raw, starts)

# ---- bad channels: PyPREP flat / deviation / correlation (M2) ---------------
eeg = raw.copy().pick("eeg")
eeg.notch_filter(np.arange(50, 250, 50), verbose="error")
nc = NoisyChannels(eeg, do_detrend=True, random_state=cfg.RANDOM_STATE)
nc.find_bad_by_nan_flat()
nc.find_bad_by_deviation()
nc.find_bad_by_correlation()
bads = sorted(nc.get_bads())
del eeg, nc
raw.info["bads"] = bads
res["bad_channels"] = bads
log("PyPREP bads:", bads)

# ---- ICA training epochs: 1-100 Hz, avg ref, autoreject on the raw copy (M2) -
tmp = raw.copy()
tmp.set_eeg_reference("average", verbose="error")
tmp.filter(cfg.ICA_L_FREQ, cfg.ICA_H_FREQ, picks=["eeg", "eog"], verbose="error")
edges = tmp.annotations.onset[tmp.annotations.description == "EDGE boundary"]
if edges.size:
    tmp.annotations.append(edges - 0.5, 1.0, "BAD_boundary")
ica_ep = mne.make_fixed_length_epochs(tmp, duration=1.0, preload=True, verbose="error")
del tmp
rng = np.random.default_rng(cfg.RANDOM_STATE)
fit_idx = np.sort(rng.choice(len(ica_ep), min(cfg.ICA_AR_N_FIT, len(ica_ep)), replace=False))
judge = ica_ep.copy().pick("eeg", exclude="bads")
ar = AutoReject(n_interpolate=np.array([1, 4, 8]), cv=5, random_state=cfg.RANDOM_STATE, n_jobs=1, verbose=False)
ar.fit(judge[fit_idx])
bad_ep = ar.get_reject_log(judge).bad_epochs
del judge
n0 = len(ica_ep)
ica_ep = ica_ep[~bad_ep]
res["ica_training"] = dict(n_epochs_before=n0, n_epochs_kept=len(ica_ep), pct_dropped=100 * (1 - len(ica_ep) / n0))
log("ICA epochs:", res["ica_training"])

# ---- ICA: Picard extended (M2) ----------------------------------------------
n_comp = len(mne.pick_types(ica_ep.info, eeg=True, exclude="bads")) - 1
try:
    ica = ICA(n_components=n_comp, method="picard", fit_params=dict(ortho=False, extended=True),
              max_iter="auto", random_state=cfg.RANDOM_STATE)
    with np.errstate(all="ignore"):
        ica.fit(ica_ep, picks="eeg", decim=2, verbose="error")
    res["ica_method"] = "picard (extended)"
except Exception as e:  # noqa: BLE001
    log("Picard failed:", repr(e)[:300])
    ica = ICA(n_components=n_comp, method="infomax", fit_params=dict(extended=True),
              max_iter="auto", random_state=cfg.RANDOM_STATE)
    ica.fit(ica_ep, picks="eeg", decim=2, verbose="error")
    res["ica_method"] = f"infomax (extended), Picard failed: {type(e).__name__}"
log("ICA fitted:", res["ica_method"])

# ---- artefact ICs: ICLabel eye / heart / muscle, p >= .5; no EOG rule (M2 + feedback) ----
lab = label_components(ica_ep, ica, method="iclabel")
df = pd.DataFrame(dict(ic=np.arange(ica.n_components_), iclabel=lab["labels"], proba=lab["y_pred_proba"]))
excl_df = df[df["iclabel"].isin(["eye blink", "heart beat", "muscle artifact"]) & (df["proba"] >= 0.5)]
exclude = excl_df["ic"].tolist()
res["ica_excluded"] = exclude
res["ica_excluded_labels"] = excl_df[["ic", "iclabel", "proba"]].round(2).to_dict("records")
res["ica_vs_authors"] = checks.check_ica_matches_authors(ica, exclude, dataio.load_authors_ica(S), raw.ch_names)
del ica_ep
log("excluded ICs:", res["ica_excluded_labels"])

# ---- average reference for both analyses (M2) --------------------------------
raw_clean = preprocessing.clean_raw(raw, ica, exclude, bads)



# ---- slide figure (same layout as the current one) ---------------------------
import matplotlib
matplotlib.use("Agg")
from src import plotting  # noqa: E402
from src.plotting import COL, SLIDE_RC, M3Slide, plot_erp_pz  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

ic_df = df.assign(exclude=df["ic"].isin(exclude))
slide = M3Slide("overview")
slide.TITLES = dict(M3Slide.TITLES, erp="E  P3: name vs. control (ROI)")
raw_avg = raw.copy().set_eeg_reference("average", verbose="error")
slide.blinks(raw_avg, raw_clean)
slide.ica(ica, ic_df, exclude, res["ica_vs_authors"])
for t in slide.fig.texts:
    if t.get_text().startswith("removed by us"):
        t.set_text("removed by us (ICLabel eye / heart / muscle, p ≥ 0.5)")
cfg.ERP_BASELINE = (-0.2, 0.0)
raw_erp = erp.filter_for_erp(raw_clean)
slide.psd(raw_avg, raw_erp)
del raw_avg
epochs = erp.make_epochs(raw_erp, events_df)
del raw_erp
ep, _ = erp.clean_epochs(epochs)
slide.butterfly(ep, "name")
roi = mne.channels.combine_channels(ep, {"ROI": [ep.ch_names.index(c) for c in ROI]}, method="mean")
p3 = erp.p3_measures(roi["name"].average(picks="all"), ch="ROI")
win = (roi.times >= cfg.P3_WINDOW[0]) & (roi.times <= cfg.P3_WINDOW[1])
res["p3_roi_name"] = float(roi["name"].average(picks="all").data[0][win].mean() * 1e6)
res["p3_roi_control"] = float(roi["control"].average(picks="all").data[0][win].mean() * 1e6)
res["p3_roi_peak_s"] = p3["peak_lat_s"]
res["erp_kept"] = {k: len(ep[k]) for k in ("name", "control")}
with plt.rc_context(SLIDE_RC):
    ax = slide._ax("erp")
    plot_erp_pz(roi, ch="ROI", ax=ax, p3=p3)
    ax.set_ylabel("ROI amplitude (uV)")
    ax.set_ylim(top=ax.get_ylim()[1] * 1.35)
    ax.legend(frameon=False, loc="upper right")
    ax_in = ax.inset_axes([0.08, 0.54, 0.28, 0.36])
    ep["name"].average(picks="eeg").plot_topomap(times=[p3["peak_lat_s"]], average=0.1, axes=ax_in, show=False,
                                                 colorbar=False, sensors=False)
    ax_in.set_title(f"name, {p3['peak_lat_s'] * 1e3:.0f} ms", fontsize=SLIDE_RC["legend.fontsize"], pad=1)
    slide._finish(ax, "erp")
res["tfce"] = tfce(ep)
res["cluster"] = cluster(ep)
log("TFCE:", res["tfce"], "| cluster:", res["cluster"])
del epochs, ep, roi
raw_t = tracking.prepare_tracking_raw(raw_clean)
del raw_clean
blocks = tracking.load_blocks(raw_t, starts, att_story)
ctrl_order = dataio.load_control_order()[cfg.subject_list().index(S)]
xres = tracking.consecutive_xcorr(blocks, control_order=ctrl_order)
lags = xres["lags"]
w = (lags >= 0) & (lags <= 0.5)
res["xcorr_summary_0_500ms"] = xres["summary"]
res["xcorr_peak_lag_s"] = {k: float(lags[w][np.argmax(xres["gfp"][k][w])]) for k in ("att", "ign")}
for k in ("att", "ign"):
    null = xres["null_summary"][k]
    res[f"xcorr_{k}_vs_null_p"] = float((np.sum(null >= xres["summary"][k]) + 1) / (len(null) + 1))
log("xcorr:", res["xcorr_summary_0_500ms"], res["xcorr_peak_lag_s"])
ctrl_clean = tracking.clean_control_words(events_df)
nres_ctrl = tracking.name_locked_xcorr(blocks, pd.concat([events_df.query("kind == 'name'"), ctrl_clean]),
                                       att_story, kind="control")
n_ctrl = {"all": len(ctrl_clean), **ctrl_clean["cond"].value_counts().reindex(["omni", "beam"], fill_value=0).to_dict()}
nres = tracking.name_locked_xcorr(blocks, events_df, att_story, kind="name", match_n=n_ctrl)
slide.name_locked(nres, nres_ctrl)
trf = tracking.fit_trf(blocks)
slide.trf(trf)
res["trf_r"] = [float(trf["r_joint"].mean()), float(trf["r_att_only"].mean()), float(trf["r_ign_only"].mean())]
FIG_OUT.parent.mkdir(parents=True, exist_ok=True)
slide.fig.savefig(FIG_OUT, dpi=250)
json.dump(res, open(JSON_OUT, "w"), indent=1, default=float)
log("saved figure;", {k: res[k] for k in ("bad_channels", "ica_excluded", "p3_roi_name", "p3_roi_control", "p3_roi_peak_s", "erp_kept", "trf_r")})
