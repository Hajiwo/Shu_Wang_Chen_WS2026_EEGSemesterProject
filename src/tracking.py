"""Speech-envelope tracking.

1. Replication: per-channel normalised cross-correlation of 5-s EEG segments
   with the attended / ignored envelope, averaged over segments; the SD over
   channels (global field power, GFP) is the "cross-correlation magnitude".
2. Name-locked version: 5-s segments before (-5...0 s) / after (0.6...5.6 s)
   each name, six of each.
3. Extension: forward temporal response function (TRF) of both envelopes.

Conventions: positive lag = EEG lags the envelope (MATLAB ``xcorr(eeg, env)``).
"""

from __future__ import annotations

from dataclasses import dataclass

import mne
import numpy as np
import pandas as pd
from mne.decoding import ReceptiveField, TimeDelayingRidge
from scipy.signal import resample_poly

from . import config as cfg
from .dataio import abs_to_index, load_envelopes


# --------------------------------------------------------------------------- #
# Data preparation
# --------------------------------------------------------------------------- #
def prepare_tracking_raw(raw_clean: mne.io.BaseRaw) -> mne.io.BaseRaw:
    """EEG for tracking: (already average-referenced) 1-15 Hz FIR, still at 500 Hz.

    Downsampling happens per block in :func:`load_blocks`, together with the
    envelopes, so both share an exact block-relative time base. (MNE's
    Raw.resample rounds first_samp: 100.106 s became 100.110 s, a 4 ms shift.)
    """
    out = raw_clean.copy().pick("eeg")
    out.filter(cfg.TRACK_L_FREQ, cfg.TRACK_H_FREQ, fir_design="firwin", verbose="error")
    return out


def downsample(x: np.ndarray, sfreq: float = cfg.TRACK_SFREQ) -> np.ndarray:
    """500 Hz -> sfreq along the last axis (polyphase, anti-aliased, delay-free)."""
    down = int(round(cfg.SFREQ / sfreq))
    if down == 1:
        return np.array(x, copy=True)
    return resample_poly(x, up=1, down=down, axis=-1)


@dataclass
class Block:
    """One 10-min block at TRACK_SFREQ; sample 0 = block onset (StartTrigger)."""

    number: int
    eeg: np.ndarray  # (n_ch, 600 s)
    att: np.ndarray  # (600 s,)
    ign: np.ndarray
    eeg_full: np.ndarray  # (n_ch, 600 s + BLOCK_EXTRA) for name-locked windows
    env_full: dict  # story number -> whole envelope (611 s)
    sfreq: float = cfg.TRACK_SFREQ


BLOCK_EXTRA = 20.0  # s of EEG kept after a block; name-locked windows reach 600.6 s


def load_blocks(
    raw_f: mne.io.BaseRaw, block_onsets: np.ndarray, att_story: int, sfreq: float = cfg.TRACK_SFREQ
) -> list[Block]:
    """Cut each block out of the 500-Hz tracking EEG at its exact onset sample,
    then downsample EEG and envelopes with the same filter."""
    assert raw_f.info["sfreq"] == cfg.SFREQ, "load_blocks expects 500 Hz data"
    n_in = int(round((cfg.BLOCK_DURATION + BLOCK_EXTRA) * cfg.SFREQ))
    n = int(round(cfg.BLOCK_DURATION * sfreq))
    data = raw_f.get_data()
    blocks = []
    for b in range(1, cfg.N_BLOCKS + 1):
        i0 = int(abs_to_index(raw_f, block_onsets[b - 1]))
        assert i0 >= 0 and i0 + n_in <= data.shape[1], "block outside the EEG data"
        eeg_full = downsample(data[:, i0 : i0 + n_in], sfreq)
        envs = {k + 1: downsample(e, sfreq) for k, e in enumerate(load_envelopes(b))}
        assert all(e.size >= n for e in envs.values()), "envelope shorter than block"
        blocks.append(
            Block(
                number=b,
                eeg=eeg_full[:, :n],
                att=envs[att_story][:n],
                ign=envs[3 - att_story][:n],
                eeg_full=eeg_full,
                env_full=envs,
                sfreq=sfreq,
            )
        )
    return blocks


# --------------------------------------------------------------------------- #
# Cross-correlation machinery
# --------------------------------------------------------------------------- #
def _nfft(n: int) -> int:
    return int(2 ** np.ceil(np.log2(2 * n - 1)))


def _unit_fft(x: np.ndarray, nfft: int) -> np.ndarray:
    """rfft of x / ||x|| along the last axis (so products give 'coeff' xcorr)."""
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    norm = np.where(norm == 0, 1.0, norm)  # an all-zero (silent) segment stays zero
    return np.fft.rfft(x / norm, n=nfft, axis=-1)


def _lags_from_circular(c: np.ndarray, max_lag: int, nfft: int) -> np.ndarray:
    """Assemble lags -max_lag ... +max_lag from a circular correlation."""
    return np.concatenate([c[..., nfft - max_lag :], c[..., : max_lag + 1]], axis=-1)


def xcorr_coeff(eeg: np.ndarray, env: np.ndarray, max_lag: int) -> np.ndarray:
    """Normalised cross-correlation, like MATLAB ``xcorr(eeg, env, max_lag, 'coeff')``.

    eeg: (..., n_ch, n), env: (..., n) -> (..., n_ch, 2 * max_lag + 1).
    """
    nfft = _nfft(eeg.shape[-1])
    c = np.fft.irfft(
        _unit_fft(eeg, nfft) * np.conj(_unit_fft(env, nfft))[..., None, :],
        n=nfft,
        axis=-1,
    )
    return _lags_from_circular(c, max_lag, nfft)


def mean_xcorr(eeg_f: np.ndarray, env_f: np.ndarray, max_lag: int, nfft: int) -> np.ndarray:
    """Segment-averaged xcorr from precomputed unit FFTs: (n_seg, n_ch, F), (n_seg, F) -> (n_ch, lags)."""
    spec = np.einsum("scf,sf->cf", eeg_f, np.conj(env_f)) / eeg_f.shape[0]
    return _lags_from_circular(np.fft.irfft(spec, n=nfft, axis=-1), max_lag, nfft)


def gfp(xc: np.ndarray) -> np.ndarray:
    """Cross-correlation magnitude: SD over channels (axis -2).

    ddof=0, as the authors' ``std(x, 1, dim)`` (the 1 = normalise by N).
    """
    return xc.std(axis=-2, ddof=0)


def lag_axis(max_lag: int, sfreq: float = cfg.TRACK_SFREQ) -> np.ndarray:
    return np.arange(-max_lag, max_lag + 1) / sfreq


def summary(gfp_curve: np.ndarray, lags: np.ndarray, window=cfg.SUMMARY_LAGS) -> np.ndarray:
    """Mean GFP over the 0-500 ms lag window (the paper's summary score)."""
    m = (lags >= window[0]) & (lags <= window[1])
    return gfp_curve[..., m].mean(axis=-1)


def segment(x: np.ndarray, seg_len: int) -> np.ndarray:
    """(..., n) -> (n_seg, ..., seg_len) consecutive, non-overlapping segments."""
    n_seg = x.shape[-1] // seg_len
    segs = x[..., : n_seg * seg_len].reshape(*x.shape[:-1], n_seg, seg_len)
    return np.moveaxis(segs, -2, 0)


def derangement(rng: np.random.Generator, idx: np.ndarray) -> np.ndarray:
    """Random permutation of ``idx`` in which no element stays in its place."""
    if idx.size < 2:
        raise ValueError("a derangement needs at least two elements")
    while True:  # rejection sampling: ~37 % of permutations qualify
        perm = rng.permutation(idx)
        if not np.any(perm == idx):
            return perm


# --------------------------------------------------------------------------- #
# 1. Consecutive segments (not time-locked to the name)
# --------------------------------------------------------------------------- #
def consecutive_xcorr(
    blocks: list[Block],
    use_blocks=cfg.NAME_BLOCKS,
    control_order: np.ndarray | None = None,
    n_perm: int = cfg.N_PERM,
    seed: int = cfg.RANDOM_STATE,
) -> dict:
    """Attended / ignored / control cross-correlation magnitude over consecutive 5-s segments.

    control_order: authors' (120, 5) 1-based segment permutation for this subject
    (control = attended envelope paired with a non-matching EEG segment). If
    None, a random derangement is used. Additionally null distributions of the
    attended and of the ignored summary score are built from ``n_perm`` random
    within-block derangements of that stream's envelope segments.
    """
    sf = blocks[0].sfreq
    L = int(round(cfg.SEG_LEN * sf))
    max_lag = int(round(cfg.MAX_LAG * sf))
    nfft = _nfft(L)
    rng = np.random.default_rng(seed)

    eeg_s, att_s, ign_s, ctrl_s, blk_of_seg = [], [], [], [], []
    for blk in blocks:
        if blk.number not in use_blocks:
            continue
        e = segment(blk.eeg, L)  # (n_seg, n_ch, L)
        # Decision: demean each 5-s segment. Rationale: the authors only epoch whole
        # blocks (no per-segment baseline); after the 1 Hz high-pass the segment
        # mean is tiny, and removing it keeps slow drift out of the coeff norm.
        e = e - e.mean(axis=-1, keepdims=True)
        a, i = segment(blk.att, L), segment(blk.ign, L)
        if control_order is not None:
            perm = control_order[:, blk.number - 1].astype(int) - 1
        else:
            perm = derangement(rng, np.arange(len(a)))
        eeg_s.append(e), att_s.append(a), ign_s.append(i), ctrl_s.append(a[perm])
        blk_of_seg.append(np.full(len(a), blk.number))
    eeg_s, att_s, ign_s, ctrl_s = map(np.concatenate, (eeg_s, att_s, ign_s, ctrl_s))
    blk_of_seg = np.concatenate(blk_of_seg)

    E = _unit_fft(eeg_s, nfft)
    A, I, C = (_unit_fft(x, nfft) for x in (att_s, ign_s, ctrl_s))
    xc = {k: mean_xcorr(E, F, max_lag, nfft) for k, F in (("att", A), ("ign", I), ("ctrl", C))}
    lags = lag_axis(max_lag, sf)
    out = dict(lags=lags, xcorr=xc, gfp={k: gfp(v) for k, v in xc.items()})
    out["summary"] = {k: float(summary(v, lags)) for k, v in out["gfp"].items()}

    # Permutation nulls, one per stream: pair every EEG segment with another
    # segment of the *same* envelope from the same block (no segment keeps its own).
    out["null_gfp"], out["null_summary"] = {}, {}
    for k, F in (("att", A), ("ign", I)):
        null_gfp = np.empty((n_perm, lags.size))
        for p in range(n_perm):
            perm = np.concatenate(
                [derangement(rng, np.flatnonzero(blk_of_seg == b)) for b in np.unique(blk_of_seg)]
            )
            null_gfp[p] = gfp(mean_xcorr(E, F[perm], max_lag, nfft))
        out["null_gfp"][k], out["null_summary"][k] = null_gfp, summary(null_gfp, lags)
    out["n_segments"] = int(eeg_s.shape[0])
    return out


# --------------------------------------------------------------------------- #
# 2. Segments relative to the name onset
# --------------------------------------------------------------------------- #
def name_locked_edges():
    """Start/stop (s) of the 6 segments before and 6 after the name onset."""
    L = cfg.SEG_LEN
    before = [(-L * (k + 1), -L * k) for k in reversed(range(cfg.N_SEG_AROUND_NAME))]
    after = [(cfg.NAME_CUT + L * k, cfg.NAME_CUT + L * (k + 1)) for k in range(cfg.N_SEG_AROUND_NAME)]
    return before + after


def clean_control_words(events_df: pd.DataFrame, window=cfg.CONTROL_EXCLUDE_WINDOW) -> pd.DataFrame:
    """Drop control words that have a name within ``window`` (s) around them.

    Control words were only placed >= 1.5 s from names, so a name (with its P3
    and the 700 ms muting) can fall into a control word's before/after segment
    (8/40 for sub-001), which would contaminate the control analysis.
    Only the two segments next to the word are protected (they are the only
    ones tested); the outer segments (+-10 ... 30 s) can contain names, for
    name- and control-locked curves alike, so they are descriptive only.
    """
    names = events_df.query("kind == 'name'")["onset"].to_numpy()
    ctrl = events_df.query("kind == 'control'")
    near = [np.any((names - t >= window[0]) & (names - t < window[1])) for t in ctrl["onset"]]
    return ctrl.loc[~np.asarray(near, bool)]


def name_locked_xcorr(
    blocks: list[Block],
    events_df: pd.DataFrame,
    att_story: int,
    kind: str = "name",
    match_n: dict | None = None,
    n_draws: int = 200,
    seed: int = cfg.RANDOM_STATE,
) -> dict:
    """Cross-correlation magnitude per segment position around names (or control words).

    For every event and segment position the EEG segment (demeaned) is
    correlated with the attended and ignored envelope; xcorr functions are
    averaged over events (all / per condition), then GFP and the 0-500 ms mean.
    EEG and envelopes are indexed in the same block-relative time base.

    kind='control' is our addition: control words are sentence-final nouns in
    the same ignored story but without the inserted name and the 700 ms muting.
    If tracking also rises after them, the paper's effect is (partly) acoustic
    / sentence structure rather than attention capture. Pass control words
    through :func:`clean_control_words` first.

    match_n: {'all' | 'omni' | 'beam': n}. The GFP of an event average has a
    noise floor that shrinks with the number of events (~ 1/sqrt(n)), so names
    (40) and cleaned control words (~31) are not comparable as they are. With
    match_n, ``res['matched']`` additionally holds the mean over ``n_draws``
    random subsets of n events per condition.
    """
    sf = blocks[0].sfreq
    L = int(round(cfg.SEG_LEN * sf))
    max_lag = int(round(cfg.MAX_LAG * sf))
    by_num = {b.number: b for b in blocks}
    events = events_df.query("kind == @kind").reset_index(drop=True)
    edges = name_locked_edges()
    n_ch = blocks[0].eeg.shape[0]

    xc_att = np.empty((len(edges), len(events), n_ch, 2 * max_lag + 1))
    xc_ign = np.empty_like(xc_att)
    for j, row in events.iterrows():
        blk = by_num[int(row["block"])]
        for p, (t0, _) in enumerate(edges):
            i = int(round((row["rel_onset"] + t0) * sf))
            assert i >= 0 and i + L <= blk.eeg_full.shape[1], "segment outside block data"
            e = blk.eeg_full[:, i : i + L]
            e = e - e.mean(axis=-1, keepdims=True)
            xc_att[p, j] = xcorr_coeff(e, blk.env_full[att_story][i : i + L], max_lag)
            xc_ign[p, j] = xcorr_coeff(e, blk.env_full[3 - att_story][i : i + L], max_lag)

    lags = lag_axis(max_lag, sf)
    centers = np.array([(a + b) / 2 for a, b in edges])
    res = dict(lags=lags, centers=centers, edges=edges, n_events=len(events))
    rng = np.random.default_rng(seed)
    if match_n is not None:
        res["matched"], res["matched_n"] = {}, dict(match_n)
    for cond in ("all", "omni", "beam"):
        m = np.ones(len(events), bool) if cond == "all" else (events["cond"] == cond).to_numpy()
        res[cond] = {
            "att": summary(gfp(xc_att[:, m].mean(axis=1)), lags),
            "ign": summary(gfp(xc_ign[:, m].mean(axis=1)), lags),
        }
        if match_n is None:
            continue
        idx, n = np.flatnonzero(m), int(match_n[cond])
        if n >= idx.size or n < 1:  # nothing to match (or no control words)
            res["matched"][cond] = dict(res[cond]) if n >= idx.size else {
                k: np.full(len(edges), np.nan) for k in ("att", "ign")}
            continue
        draws = [rng.choice(idx, n, replace=False) for _ in range(n_draws)]
        res["matched"][cond] = {
            k: np.mean([summary(gfp(x[:, d].mean(axis=1)), lags) for d in draws], axis=0)
            for k, x in (("att", xc_att), ("ign", xc_ign))
        }
    return res


# --------------------------------------------------------------------------- #
# 3. Extension: forward TRF of both envelopes
# --------------------------------------------------------------------------- #
def _bandpass_env(env: np.ndarray, sfreq: float = cfg.TRACK_SFREQ) -> np.ndarray:
    """Envelope filtered with the same 1-15 Hz band as the EEG.

    Decision: the EEG is high-passed at 1 Hz, so the envelope's < 1 Hz
    fluctuations (incl. its non-zero mean) cannot be predicted - we remove them
    to give predictor and response the same band (standard for TRFs).
    """
    return mne.filter.filter_data(
        env[None], sfreq, cfg.TRACK_L_FREQ, cfg.TRACK_H_FREQ, verbose="error"
    )[0]


def _zscore_with(train: np.ndarray, *others: np.ndarray) -> list[np.ndarray]:
    """z-score (n_times, n_epochs, n_feat) arrays with the *training* mean / SD per feature."""
    flat = train.reshape(-1, train.shape[-1])
    mu, sd = flat.mean(axis=0), flat.std(axis=0)
    return [(x - mu) / sd for x in (train, *others)]


def trf_hf_power(coef: np.ndarray, sfreq: float, f_lim: float = 20.0) -> float:
    """Share (%) of TRF power above f_lim, where the 1-15 Hz data have no energy.

    Weights there are not determined by the data (they barely change the
    prediction), so a large share means the TRF shape is noise. QA measure.
    """
    P = np.abs(np.fft.rfft(coef, n=256, axis=-1)) ** 2
    f = np.fft.rfftfreq(256, 1 / sfreq)
    return float(100 * P[..., f > f_lim].sum() / P.sum())


def fit_trf(blocks: list[Block], rel_alphas=cfg.TRF_REL_ALPHAS) -> dict:
    """Forward TRF (envelope -> EEG) with both envelopes as joint predictors.

    Tikhonov regularisation with a temporal smoothness constraint
    (cfg.TRF_REG_TYPE), alpha = rel_alpha x n_samples (the mean eigenvalue of
    the z-scored lagged design), rel_alpha chosen by leave-one-block-out CV
    (mean prediction r over channels). Each fold is z-scored with its training
    blocks' statistics. The attended-only and ignored-only models get their own
    CV-chosen alpha. Shapes follow ReceptiveField: (n_times, n_epochs, n_feat).
    """
    sf = blocks[0].sfreq
    X = np.stack([np.c_[_bandpass_env(b.att, sf), _bandpass_env(b.ign, sf)] for b in blocks], axis=1)
    Y = np.stack([b.eeg.T for b in blocks], axis=1)
    n_blk = X.shape[1]

    def model(rel_alpha, n_samples):
        est = TimeDelayingRidge(cfg.TRF_TMIN, cfg.TRF_TMAX, sf, alpha=rel_alpha * n_samples, reg_type=cfg.TRF_REG_TYPE)
        return ReceptiveField(cfg.TRF_TMIN, cfg.TRF_TMAX, sf, estimator=est, scoring="corrcoef")

    def cv_score(feat_idx, rel_alpha):
        scores = []
        for test in range(n_blk):
            train = [k for k in range(n_blk) if k != test]
            Xtr, Xte = _zscore_with(X[:, train][..., feat_idx], X[:, [test]][..., feat_idx])
            Ytr, Yte = _zscore_with(Y[:, train], Y[:, [test]])
            rf = model(rel_alpha, Xtr.shape[0] * Xtr.shape[1]).fit(Xtr, Ytr)
            scores.append(rf.score(Xte, Yte))
        return np.mean(scores, axis=0)  # per channel

    def select(feat_idx):
        cv = {a: cv_score(feat_idx, a) for a in rel_alphas}
        return max(cv, key=lambda a: cv[a].mean()), cv

    best, cv = select([0, 1])
    best_att, cv_att = select([0])
    best_ign, cv_ign = select([1])
    Xz, Yz = _zscore_with(X)[0], _zscore_with(Y)[0]
    rf = model(best, Xz.shape[0] * Xz.shape[1]).fit(Xz, Yz)
    coef = rf.coef_  # (n_ch, n_feat, n_delays)
    return dict(
        times=rf.delays_ / sf,
        coef=coef,
        gfp_att=coef[:, 0].std(axis=0, ddof=0),
        gfp_ign=coef[:, 1].std(axis=0, ddof=0),
        alpha_rel=best,
        alpha=best * Xz.shape[0] * Xz.shape[1],
        # at the floor: CV still prefers less regularisation, but below rel = 1 the
        # TRF shape is not determined by the data (config.TRF_REL_ALPHAS) -> expected
        alpha_at_floor=best == min(rel_alphas),
        alpha_at_upper_edge=best == max(rel_alphas),  # would call for a wider grid
        hf_power_pct=trf_hf_power(coef, sf),
        cv_r_by_alpha={a: float(v.mean()) for a, v in cv.items()},
        r_joint=cv[best],
        alpha_rel_att_only=best_att,
        alpha_rel_ign_only=best_ign,
        r_att_only=cv_att[best_att],
        r_ign_only=cv_ign[best_ign],
    )
