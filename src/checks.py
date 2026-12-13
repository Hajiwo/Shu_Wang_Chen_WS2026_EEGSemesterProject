"""Sanity checks used by the notebooks. Each function raises AssertionError on failure
and returns a short dict / string describing what was verified."""

from __future__ import annotations

import mne
import numpy as np

from . import config as cfg
from .tracking import lag_axis, xcorr_coeff


def check_blas_numerics(seed: int = 0) -> str:
    """On Apple M4, NumPy's Accelerate BLAS sets spurious FP-error flags
    ("divide by zero / overflow encountered in matmul"). Verify the *results*
    are still correct by comparing BLAS matmul / slogdet with non-BLAS einsum."""
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((300, 60))
    with np.errstate(all="ignore"):
        blas = a.T @ a
        sign, logdet = np.linalg.slogdet(blas)
    ref = np.einsum("ij,ik->jk", a, a, optimize=False)
    assert np.allclose(blas, ref), "BLAS matmul is numerically wrong"
    assert sign > 0 and np.isclose(logdet, np.sum(np.log(np.linalg.eigvalsh(ref)))), "slogdet wrong"
    return "BLAS results correct (FP warnings from Accelerate are spurious)"


def check_montage(raw: mne.io.BaseRaw) -> str:
    """Front of the head must be +y in MNE coordinates, back -y, vertex highest."""
    pos = {ch: raw.info["chs"][raw.ch_names.index(ch)]["loc"][:3] for ch in ("E01", "E04", "E07")}
    assert pos["E07"][1] > 0.08, "E07 should be the frontal midline electrode"
    assert pos["E04"][1] < -0.05, "E04 (authors' Pz) should be posterior"
    assert pos["E01"][2] > 0.09, "E01 should be the vertex"
    return "montage orientation OK (E07 front, E04 posterior, E01 vertex)"


def check_filter_orders(sfreq: float = cfg.SFREQ) -> dict:
    """MNE 'auto' FIR lengths must match the orders reported in the paper (+-1 tap).

    Checks the authors' four filters, so that their pipeline can be rebuilt in
    MNE. We use three of them; our ERP low-pass is 40 Hz instead of 10 Hz
    (config.ERP_H_FREQ).
    """
    expected = {  # (l_freq, h_freq): paper's filter orders (HP, LP)
        (0.1, None): 16500,  # ERP high-pass (ours too)
        (None, 10.0): 660,  # ERP low-pass (ours: 40 Hz)
        (1.0, None): 1650,  # tracking high-pass (ours too)
        (None, 15.0): 440,  # tracking low-pass (ours too)
    }
    got = {}
    for (lf, hf), order in expected.items():
        h = mne.filter.create_filter(None, sfreq, lf, hf, fir_design="firwin", verbose="error")
        got[(lf, hf)] = len(h) - 1
        assert abs(got[(lf, hf)] - order) <= 1, f"{lf}-{hf} Hz: order {len(h) - 1} != {order}"
    return got


def check_xcorr_against_numpy(seed: int = 0) -> str:
    """Our FFT 'coeff' cross-correlation must equal a brute-force np.correlate."""
    rng = np.random.default_rng(seed)
    n, max_lag = 500, 100
    eeg, env = rng.standard_normal((3, n)), rng.standard_normal(n)
    ours = xcorr_coeff(eeg, env, max_lag)
    for c in range(3):
        full = np.correlate(eeg[c], env, mode="full")  # index n-1 is lag 0
        ref = full[n - 1 - max_lag : n + max_lag] / np.sqrt((eeg[c] ** 2).sum() * (env**2).sum())
        assert np.allclose(ours[c], ref), "xcorr implementation mismatch"
    # positive lag must mean "EEG later than envelope"
    shifted = np.r_[np.zeros(10), env[:-10]]
    peak = lag_axis(max_lag, 1.0)[np.argmax(xcorr_coeff(shifted[None], env, max_lag)[0])]
    assert peak == 10, "lag sign convention broken"
    return "xcorr == np.correlate, positive lag = EEG lags envelope"


def check_block_alignment() -> str:
    """Synthetic test of the tracking time base: a Gaussian bump 10 s after a
    block onset must appear exactly at sample 1000 after cutting at the onset
    (500 Hz, cropped Raw with odd first_samp) and downsampling to 100 Hz."""
    from .dataio import abs_to_index
    from .tracking import downsample

    sf, onset = cfg.SFREQ, 730.108
    t = np.arange(int(3250 * sf)) / sf
    x = np.exp(-0.5 * ((t - (onset + 10.0)) / 0.02) ** 2)[None]
    raw = mne.io.RawArray(x, mne.create_info(["a"], sf, "eeg"), verbose="error")
    raw.crop(tmin=100.106)  # first_samp = 50053, not divisible by 5
    i0 = int(abs_to_index(raw, onset))
    y = downsample(raw.get_data()[:, i0 : i0 + int(20 * sf)])[0]
    peak = np.argmax(y)
    assert peak == int(10.0 * cfg.TRACK_SFREQ), f"bump at {peak}, expected 1000"
    return "block time base exact (bump 10 s after onset -> sample 1000 at 100 Hz)"


def check_epochs(epochs: mne.Epochs) -> dict:
    """Event counts and baseline of the name / control epochs."""
    counts = {k: len(epochs[k]) for k in ("name/omni", "name/beam", "control/omni", "control/beam")}
    assert all(v == 20 for v in counts.values()), counts
    base = epochs.copy().pick("eeg").crop(*cfg.ERP_BASELINE).get_data().mean(axis=-1)
    assert np.abs(base).max() < 1e-9, "baseline correction failed"
    return counts


def check_ica_matches_authors(ica, exclude: list[int], authors: dict, raw_ch_names: list[str]) -> dict:
    """Compare our removed ICs with the authors' manually removed ones (report, no assert).

    The authors' mixing matrix (icawinv, 49 channels incl. EOG, nose reference)
    is restricted to our EEG channels and average-referenced; their bad
    components are then matched one-to-one to our components (Hungarian
    assignment, maximal total |spatial r|), so two of their ICs can never both
    count as matched to the same one of ours.
    """
    from scipy.optimize import linear_sum_assignment

    bad_auth = np.atleast_1d(authors["badcomps"]).astype(int) - 1  # 1- -> 0-based
    chans = np.atleast_1d(authors["icachansind"]).astype(int) - 1
    winv = np.asarray(authors["icawinv"])  # (n_ch, n_ic)
    names_auth = [raw_ch_names[c] for c in chans]
    ours = ica.get_components()  # (n_ch_ica, n_ic), channels = ica.ch_names
    rows = [names_auth.index(ch) for ch in ica.ch_names]
    auth = winv[rows][:, bad_auth]
    auth = auth - auth.mean(axis=0, keepdims=True)  # average reference
    ours_c = ours - ours.mean(axis=0, keepdims=True)
    r = np.corrcoef(auth.T, ours_c.T)[: auth.shape[1], auth.shape[1] :]
    matches = []
    for k, j in zip(*linear_sum_assignment(-np.abs(r))):
        matches.append(dict(authors_ic=int(bad_auth[k]), our_ic=int(j), abs_r=float(abs(r[k, j])),
                            we_removed=int(j) in exclude))
    return dict(
        n_ours=len(exclude),
        n_authors=int(bad_auth.size),
        authors_total_ics=int(winv.shape[1]),
        matches=matches,
        n_authors_matched_and_removed=int(sum(m["we_removed"] and m["abs_r"] > 0.8 for m in matches)),
    )


def check_nose_cleaning(raw, ica, exclude, bads, ref_weights, seconds: float = 60.0) -> str:
    """Nose-referenced cleaning, re-referenced to the average, must equal the
    average-reference cleaning (they differ only by a signal common to all channels)."""
    from .preprocessing import clean_raw, clean_raw_nose

    seg = raw.copy().crop(0, seconds)
    a = clean_raw(seg, ica, exclude, bads).get_data(picks="eeg")
    b = clean_raw_nose(seg, ica, exclude, bads, ref_weights)
    b = b.set_eeg_reference("average", verbose="error").get_data(picks="eeg")
    err = np.abs(a - b).max() / np.abs(a).max()
    assert err < 1e-6, f"nose cleaning != average cleaning after re-referencing ({err:.1e})"
    return f"nose cleaning == average cleaning after re-referencing (rel. error {err:.1e})"
