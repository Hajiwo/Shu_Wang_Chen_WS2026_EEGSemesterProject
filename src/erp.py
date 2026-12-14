"""Name / control-word ERPs: epoching, epoch cleaning, P3 measures, cluster test."""

from __future__ import annotations

import mne
import numpy as np
import pandas as pd
from autoreject import AutoReject
from mne.stats import permutation_cluster_test, ttest_ind_no_p
from scipy import stats

from . import config as cfg
from .dataio import abs_to_index

EVENT_ID = {"name/omni": 1, "name/beam": 2, "control/omni": 3, "control/beam": 4}


def filter_for_erp(raw_clean: mne.io.BaseRaw) -> mne.io.BaseRaw:
    """0.1-40 Hz zero-phase FIR (Hamming, MNE 'auto' transition bands), cfg.ERP_L_FREQ / ERP_H_FREQ."""
    return raw_clean.copy().filter(
        cfg.ERP_L_FREQ,
        cfg.ERP_H_FREQ,
        picks=["eeg", "eog"],
        fir_design="firwin",
        verbose="error",
    )


def make_epochs(raw_erp: mne.io.BaseRaw, events_df: pd.DataFrame) -> mne.Epochs:
    """Epoch -500 ... 1500 ms around names and control words, baseline -500 ... 0 ms."""
    idx = abs_to_index(raw_erp, events_df["onset"]) + raw_erp.first_samp
    codes = [EVENT_ID[f"{k}/{c}"] for k, c in zip(events_df["kind"], events_df["cond"])]
    events = np.c_[idx, np.zeros_like(idx), codes].astype(int)
    epochs = mne.Epochs(
        raw_erp,
        events,
        EVENT_ID,
        tmin=cfg.ERP_TMIN,
        tmax=cfg.ERP_TMAX,
        baseline=cfg.ERP_BASELINE,
        picks=["eeg", "eog"],
        preload=True,
        reject_by_annotation=False,
        metadata=events_df.reset_index(drop=True),
        verbose="error",
    )
    assert len(epochs) == len(events_df), "some name/control epochs fell off the data"
    return epochs


def reject_epochs(epochs: mne.Epochs, method: str = cfg.ERP_REJECTION):
    """Epoch cleaning of the ERP branch. Returns (clean EEG epochs, info dict)."""
    if method == "tbt":
        return tbt_reject(epochs)
    if method == "autoreject":
        clean, log = clean_epochs(epochs)
        return clean, dict(global_interp=[], n_dropped=int(log.bad_epochs.sum()),
                           n_interp=int((log.labels[~log.bad_epochs] == 2).sum()))
    raise ValueError(method)


def clean_epochs(epochs: mne.Epochs):
    """Local autoreject: per-channel thresholds, interpolate or drop epochs.

    Alternative to the authors' TBT (robustness check, cfg.ERP_REJECTION).
    Same logic (interpolate few bad channels, else reject) but the thresholds
    are learned from the data by cross-validation.
    Returns (clean epochs, RejectLog).
    """
    ar = AutoReject(
        n_interpolate=np.array([1, 2, 4]),
        random_state=cfg.RANDOM_STATE,
        n_jobs=1,
        verbose=False,
    )
    clean, log = ar.fit_transform(epochs.copy().pick("eeg"), return_log=True)
    return clean, log


def moving_average(x: np.ndarray, sfreq: float, win: float = cfg.P3_SMOOTH_WIN):
    """Centred moving average along the last axis, MATLAB ``movmean`` equivalent.

    Same window placement as movmean (even n: n/2 samples before, n/2 - 1
    after) and, like movmean, the window shrinks at the ends instead of
    padding with zeros (zero padding bent the first / last 50 ms down).
    """
    n = int(round(win * sfreq))
    kernel = np.ones(n)
    total = np.apply_along_axis(lambda v: np.convolve(v, kernel, mode="same"), -1, x)
    count = np.convolve(np.ones(x.shape[-1]), kernel, mode="same")
    return total / count


def p3_measures(evoked: mne.Evoked, ch: str = cfg.PZ_CHANNEL) -> dict:
    """P3 amplitude / latency at one channel.

    * ``mean_amp_uV``: authors' presence measure - mean of the 100-ms
      moving-averaged ERP over 500-1200 ms (bjh_09_plot_name_erp_cond_pool.m)
    * ``mean_amp_raw_uV``: the same window on the unsmoothed ERP
    * ``peak_lat_s`` / ``peak_amp_uV``: authors' method - 100 ms moving average,
      max in 500-1200 ms, amplitude = mean of peak +- 50 ms
    * ``frac_area_lat_s``: our addition - 50 % fractional-area latency of the
      positive area in the window (less sensitive to noise than a peak).
    """
    sf = evoked.info["sfreq"]
    t = evoked.times
    x = evoked.copy().pick([ch]).data[0] * 1e6
    win = (t >= cfg.P3_WINDOW[0]) & (t <= cfg.P3_WINDOW[1])

    xs = moving_average(x, sf)
    i_peak = np.flatnonzero(win)[np.argmax(xs[win])]
    lat = t[i_peak]
    amp_win = np.abs(t - lat) <= cfg.P3_AMP_WIN / 2

    pos = np.clip(x[win], 0, None)
    cum = np.cumsum(pos)
    frac_lat = t[win][np.searchsorted(cum, 0.5 * cum[-1])] if cum[-1] > 0 else np.nan
    return dict(
        mean_amp_uV=float(xs[win].mean()),
        mean_amp_raw_uV=float(x[win].mean()),
        peak_lat_s=float(lat),
        peak_amp_uV=float(xs[amp_win].mean()),
        frac_area_lat_s=float(frac_lat),
    )


def cluster_test_name_vs_control(epochs: mne.Epochs, n_perm: int = cfg.CLUSTER_N_PERM):
    """Single-subject cluster permutation test, name > control trials (sensors x time).

    Signed independent-samples t-test between trials, one-sided (name >
    control), cluster-forming threshold t at p = .05 one-sided. Decision: a
    signed t instead of MNE's default F (= t^2): F would merge a positive P3
    with a neighbouring negative deflection into one cluster and test both
    directions at once. Data are decimated to 100 Hz first.
    Returns (t_obs [time x ch], clusters, cluster p-values, times).
    """
    ep = epochs.copy().pick("eeg").crop(0.0, None).decimate(cfg.CLUSTER_DECIM)
    adjacency, _ = mne.channels.find_ch_adjacency(ep.info, ch_type="eeg")
    X = [ep["name"].get_data().transpose(0, 2, 1), ep["control"].get_data().transpose(0, 2, 1)]
    dof = len(X[0]) + len(X[1]) - 2
    t_obs, clusters, p_vals, _ = permutation_cluster_test(
        X,
        threshold=float(stats.t.ppf(0.95, dof)),
        stat_fun=ttest_ind_no_p,
        n_permutations=n_perm,
        tail=1,
        adjacency=adjacency,
        seed=cfg.RANDOM_STATE,
        out_type="mask",
        verbose="error",
    )
    return t_obs, clusters, p_vals, ep.times


def tbt_reject(epochs: mne.Epochs, thresh: float = 150e-6, max_bad_ch: int = 2, max_bad_frac: float = 0.3):
    """The authors' epoch rejection (EEGLAB TBT plugin), used for the ERP branch.

    A channel is bad in an epoch if |x| > thresh anywhere from cfg.TBT_TMIN
    (the authors' epoch start) to the epoch end. Channels bad
    in > max_bad_frac of the epochs are interpolated everywhere; in each
    remaining epoch <= max_bad_ch bad channels are interpolated, else the
    epoch is dropped. Returns (clean EEG epochs, info dict).
    """
    ep = epochs.copy().pick("eeg")
    judged = ep.times >= cfg.TBT_TMIN

    def find_bad():
        return np.abs(ep.get_data()[..., judged]).max(-1) > thresh  # (n_ep, n_ch)

    bad = find_bad()
    global_bads = [ep.ch_names[c] for c in np.flatnonzero(bad.mean(0) > max_bad_frac)]
    if global_bads:
        ep.info["bads"] = global_bads
        ep.interpolate_bads(reset_bads=True, verbose="error")
        bad = find_bad()
    n_bad = bad.sum(1)
    drop = n_bad > max_bad_ch
    x = ep.get_data()
    for e in np.flatnonzero((n_bad > 0) & ~drop):
        one = ep[e].copy()
        one.info["bads"] = [ep.ch_names[c] for c in np.flatnonzero(bad[e])]
        one.interpolate_bads(reset_bads=True, verbose="error")
        x[e] = one.get_data()[0]
    ep._data[:] = x
    ep.drop(np.flatnonzero(drop), verbose="error")
    info = dict(global_interp=global_bads, n_dropped=int(drop.sum()),
                n_interp=int(n_bad[~drop].sum()))
    return ep, info
