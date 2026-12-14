"""Bad channels, ICA fitting / automatic labelling, and the cleaned continuous data."""

from __future__ import annotations

import mne
import numpy as np
import pandas as pd
from autoreject import AutoReject
from mne.preprocessing import ICA
from mne_icalabel import label_components

from . import config as cfg


def crop_to_task(raw: mne.io.BaseRaw, block_onsets: np.ndarray) -> mne.io.BaseRaw:
    """Keep only the five audiobook blocks (drop calibration + beep periods).

    Decision: those periods are not used by any analysis in the paper and only
    add very short boundary-delimited pieces that cannot be filtered properly.
    """
    tmin = float(block_onsets[0])
    raw.crop(tmin=tmin)
    assert raw.first_samp == int(round(tmin * raw.info["sfreq"]))
    return raw


def _mad(x: np.ndarray, axis=-1) -> np.ndarray:
    """Median absolute deviation, scaled to equal the SD for Gaussian data."""
    med = np.median(x, axis=axis, keepdims=True)
    return np.median(np.abs(x - med), axis=axis) * 1.4826


def regress_out_eog(x: np.ndarray, eog: np.ndarray) -> np.ndarray:
    """Remove the least-squares contribution of the EOG channels from every row of x.

    x: (n_ch, n_t) or (n_ep, n_ch, n_t); eog likewise with n_eog rows. One set
    of weights for all epochs (normal equations, no large copies). Used only to
    *judge* data quality (bad channels, ICA training epochs): eye activity is
    ICA's job, so it must not make channels or epochs look unusable.
    """
    x3, e3 = (x[None], eog[None]) if x.ndim == 2 else (x, eog)
    b = np.linalg.solve(np.einsum("eat,ebt->ab", e3, e3), np.einsum("eat,ect->ac", e3, x3))
    out = x3 - np.einsum("ac,eat->ect", b, e3)
    return out[0] if x.ndim == 2 else out


def detect_bad_channels(raw: mne.io.BaseRaw, z_thresh: float = cfg.BADCH_Z_THRESH):
    """Flag channels whose typical (MAD) amplitude is a robust outlier.

    Per channel: MAD over time of the 1-15 Hz signal (the band all analyses
    use), EOG regressed out (:func:`regress_out_eog`), average reference
    (channels next to the nose reference are naturally quiet in the nose
    reference). Across channels: robust z-score of the log-MAD, |z| > z_thresh.
    Dead channels (MAD < 0.5 uV in the nose reference) are always flagged.
    The z without EOG regression is reported for comparison.
    Returns (list of bad channel names, DataFrame with per-channel values).
    """
    tmp = raw.copy().pick(["eeg", "eog"])
    tmp.filter(cfg.BADCH_L_FREQ, cfg.BADCH_H_FREQ, picks=["eeg", "eog"], verbose="error")
    eeg = mne.pick_types(tmp.info, eeg=True, exclude=[])
    eog = mne.pick_types(tmp.info, eog=True, exclude=[])
    data = tmp.get_data()
    flat = _mad(data[eeg]) < 0.5e-6  # dead channel, judged in the nose reference

    def robust_z(v):
        return (v - np.median(v)) / _mad(v)

    def log_mad_avg_ref(x):
        return np.log(_mad(x - x.mean(axis=0, keepdims=True)))

    z_no_reg = robust_z(log_mad_avg_ref(data[eeg]))
    log_mad = log_mad_avg_ref(regress_out_eog(data[eeg], data[eog]))
    del data
    df = pd.DataFrame(
        {
            "channel": [tmp.ch_names[i] for i in eeg],
            "mad_uV": np.exp(log_mad) * 1e6,
            "robust_z": robust_z(log_mad),
            "robust_z_no_eog_regression": z_no_reg,
            "flat": flat,
        }
    )
    bads = df.loc[(df["robust_z"].abs() > z_thresh) | flat, "channel"].tolist()
    return bads, df


def make_ica_epochs(raw: mne.io.BaseRaw) -> tuple[mne.Epochs, dict]:
    """Filtered, average-referenced, consecutive 1-s epochs for ICA training.

    Unusable 1-s epochs are dropped with local autoreject (fit on a random
    subset; an epoch is dropped if too many channels are bad to interpolate).
    Autoreject judges an EOG-regressed copy, so eye artefacts - which ICA has to
    learn - do not get epochs dropped; ICA is trained on the unregressed epochs.
    The epochs themselves are *not* interpolated. Decision: replaces EEGLAB
    pop_jointprob (2 SD). A global p2p threshold (tried first: 98 uV) dropped
    41 % of the data, including the blink epochs ICA needs to learn.
    """
    tmp = raw.copy()
    tmp.set_eeg_reference("average", verbose="error")
    tmp.filter(cfg.ICA_L_FREQ, cfg.ICA_H_FREQ, picks=["eeg", "eog"], verbose="error")
    tmp.notch_filter(cfg.LINE_FREQ, picks=["eeg", "eog"], verbose="error")
    # 1-s epochs must not straddle a recording discontinuity (block boundary).
    edges = tmp.annotations.onset[tmp.annotations.description == "EDGE boundary"]
    if edges.size:
        tmp.annotations.append(edges - 0.5, 1.0, "BAD_boundary")
    epochs = mne.make_fixed_length_epochs(
        tmp, duration=cfg.ICA_EPOCH_LEN, preload=True, verbose="error"
    )
    rng = np.random.default_rng(cfg.RANDOM_STATE)
    fit_idx = np.sort(rng.choice(len(epochs), min(cfg.ICA_AR_N_FIT, len(epochs)), replace=False))
    ar = AutoReject(
        n_interpolate=np.array([1, 4, 8]), cv=5, random_state=cfg.RANDOM_STATE, n_jobs=1, verbose=False
    )
    judge = epochs.copy()
    eeg = mne.pick_types(judge.info, eeg=True, exclude=[])
    eog = mne.pick_types(judge.info, eog=True, exclude=[])
    judge._data[:, eeg] = regress_out_eog(judge._data[:, eeg], judge._data[:, eog])
    judge.pick("eeg")
    ar.fit(judge[fit_idx])
    log = ar.get_reject_log(judge)
    del judge
    n_before = len(epochs)
    epochs = epochs[~log.bad_epochs]
    info = dict(
        n_epochs_before=n_before,
        n_epochs_kept=len(epochs),
        pct_dropped=100 * (1 - len(epochs) / n_before),
    )
    return epochs, info


def fit_ica(epochs: mne.Epochs) -> ICA:
    """Fit extended Infomax ICA on the good EEG channels.

    n_components = n_good_eeg - 1 because the average reference removes one
    dimension of the data (avoids a degenerate component).
    """
    n_eeg = len(mne.pick_types(epochs.info, eeg=True, exclude="bads"))
    ica = ICA(
        n_components=n_eeg - 1,
        method=cfg.ICA_METHOD,
        fit_params=cfg.ICA_FIT_PARAMS,
        max_iter="auto",
        random_state=cfg.RANDOM_STATE,
    )
    ica.fit(epochs, picks="eeg", decim=2, verbose="error")
    return ica


def label_ica(ica: ICA, epochs: mne.Epochs) -> tuple[list[int], pd.DataFrame]:
    """Choose artefact components automatically: ICLabel + EOG correlation.

    A component is excluded if ICLabel's most likely class is 'eye blink' or
    'heart beat' (p >= ICLABEL_MIN_PROBA) or if it correlates with an EOG
    channel (|r| > EOG_R_THRESH, 1-10 Hz; MNE's rule). Returns (exclude indices, table of all ICs).
    """
    lab = label_components(epochs, ica, method="iclabel")
    eog_idx, eog_scores = ica.find_bads_eog(
        epochs, ch_name=cfg.EOG_CHANNELS, threshold=cfg.EOG_R_THRESH, measure="correlation",
        verbose="error",
    )
    eog_scores = np.atleast_2d(eog_scores)
    df = pd.DataFrame(
        {
            "ic": np.arange(ica.n_components_),
            "iclabel": lab["labels"],
            "proba": lab["y_pred_proba"],
            "eog_r_max": np.abs(eog_scores).max(axis=0),
        }
    )
    by_iclabel = df["iclabel"].isin(cfg.ICLABEL_REJECT_LABELS) & (
        df["proba"] >= cfg.ICLABEL_MIN_PROBA
    )
    df["by_iclabel"] = by_iclabel
    df["by_eog"] = df["ic"].isin(eog_idx)
    df["exclude"] = df["by_iclabel"] | df["by_eog"]
    return df.loc[df["exclude"], "ic"].tolist(), df


def clean_raw(
    raw: mne.io.BaseRaw, ica: ICA, exclude: list[int], bads: list[str]
) -> mne.io.BaseRaw:
    """Average-reference the *unfiltered* data, remove ICs, interpolate bad channels.

    As in the paper, the ICA weights (fit on filtered data) are applied to the
    unfiltered data. Decision: average reference for all analyses - ICA/ICLabel
    need it, and it is what the authors used for the tracking analysis.
    """
    out = raw.copy()
    out.info["bads"] = list(bads)
    out.set_eeg_reference("average", verbose="error")
    ica.apply(out, exclude=exclude, verbose="error")
    if bads:
        out.interpolate_bads(reset_bads=True, verbose="error")
        out.set_eeg_reference("average", verbose="error")
    return out


def apply_authors_ica(inst, authors: dict):
    """Remove the authors' manually chosen ICs using *their* ICA (robustness check).

    Their ICA was fit in EEGLAB on all 49 channels (EEG + EOG, nose reference).
    Cleaning is the spatial projection X - A[:, bad] @ W[bad, :] @ X with
    W = icaweights @ icasphere and A = icawinv. Works on Raw or preloaded
    Epochs that hold all 49 channels in the original order.
    """
    chans = np.atleast_1d(authors["icachansind"]).astype(int) - 1
    assert len(inst.ch_names) == chans.size, "needs all channels the authors' ICA was fit on"
    W = np.asarray(authors["icaweights"]) @ np.asarray(authors["icasphere"])
    A = np.asarray(authors["icawinv"])
    bad = np.atleast_1d(authors["badcomps"]).astype(int) - 1
    P = np.eye(A.shape[0]) - A[:, bad] @ W[bad, :]
    out = inst.copy()
    # _data is (n_ch, n_t) for Raw and (n_ep, n_ch, n_t) for Epochs
    out._data[..., chans, :] = np.einsum("ij,...jt->...it", P, out._data[..., chans, :])
    return out


def ic_reference_weights(raw: mne.io.BaseRaw, ica: ICA) -> tuple[np.ndarray, float]:
    """Common-mode (nose-reference) weight of every IC.

    The ICA is fit on average-referenced data, so its topographies lack the
    part every channel shares: the channel mean m(t) of the nose-referenced
    data. Under the ICA model m(t) = sum_k beta_k s_k(t) + rest, so beta is
    found by regressing m on the IC time courses, on 1-40 Hz data (spatial
    weights do not depend on the band). The filter runs at the native rate
    (pieces between EDGE boundaries separately) and every 5th sample is kept,
    so no resampling filter smears a discontinuity. Ordinary least squares on
    purpose: the large-amplitude samples that dominate it are the blinks whose
    weights we need. The part of m that no IC explains (1 - R^2: reference
    and brain activity common to all channels) stays in the cleaned data.
    Returns (beta, R^2 of m).
    """
    r = raw.copy().pick(ica.ch_names)  # good EEG channels, nose reference
    r.filter(1.0, 40.0, fir_design="firwin", verbose="error")
    step = max(1, int(round(r.info["sfreq"] / 100.0)))
    m = r.get_data().mean(axis=0)[::step]
    r.set_eeg_reference("average", verbose="error")
    s = ica.get_sources(r).get_data()[:, ::step]  # (n_ic, n_t)
    del r
    beta, *_ = np.linalg.lstsq(s.T, m, rcond=None)
    r2 = 1.0 - np.var(m - beta @ s) / np.var(m)
    return beta, float(r2)


def clean_raw_nose(inst, ica: ICA, exclude: list[int], bads: list[str], ref_weights: np.ndarray):
    """Like :func:`clean_raw` but returns **nose-referenced** data (ERP / P3 branch).

    Cleaned nose data = cleaned average-reference data + cleaned channel mean,
    where the channel mean loses the artefact ICs' share
    (``ref_weights[exclude] @ sources[exclude]``). Re-referencing the result to
    the average gives exactly :func:`clean_raw` (checks.check_nose_cleaning).
    Works on Raw and preloaded Epochs.
    """
    out = inst.copy()
    out.info["bads"] = list(bads)
    m = out.get_data(picks=ica.ch_names).mean(axis=-2)  # nose reference signal
    out.set_eeg_reference("average", verbose="error")
    if exclude:
        s_bad = ica.get_sources(out).get_data(picks=list(exclude))
        m = m - np.einsum("k,...kt->...t", np.asarray(ref_weights)[list(exclude)], s_bad)
    ica.apply(out, exclude=exclude, verbose="error")
    eeg = mne.pick_types(out.info, eeg=True, exclude=[])
    out._data[..., eeg, :] += m[..., None, :]  # back to the nose reference
    if bads:
        out.interpolate_bads(reset_bads=True, verbose="error")
    return out
