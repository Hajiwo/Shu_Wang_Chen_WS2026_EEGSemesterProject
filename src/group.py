"""Group level: load the per-subject outputs and run the authors' statistics.

The tests mirror the MATLAB calls in the authors' scripts
(``signrank(..., 'method', 'approximate')``, one- or two-sided as in the paper).
``signrank`` reproduces MATLAB's normal approximation, including the tie
adjustment and the 0.5 continuity correction: on the behavioural detection
data (no EEG involved) it gives the paper's Z = 2.58, p = .005 exactly.
"""

from __future__ import annotations

import json

import mne
import numpy as np
import pandas as pd
from scipy import stats

from . import config as cfg, dataio, erp
from .pipeline import CONDITIONS, is_done, output_paths


# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #
def signrank(x, y=None, tail: str = "both") -> dict:
    """MATLAB ``signrank(x, y, 'tail', tail, 'method', 'approximate')``.

    Zero differences are dropped; z uses the tie-adjusted variance and a 0.5
    continuity correction towards zero. tail: 'both' | 'right' (x > y) | 'left'.
    """
    d = np.asarray(x, float) - (0.0 if y is None else np.asarray(y, float))
    d = d[d != 0]
    n = d.size
    ranks = stats.rankdata(np.abs(d))
    w = ranks[d > 0].sum()
    _, t = np.unique(np.abs(d), return_counts=True)
    tieadj = (t * (t - 1) * (t + 1)).sum() / 2
    mu = n * (n + 1) / 4
    sd = np.sqrt((n * (n + 1) * (2 * n + 1) - tieadj) / 24)
    z = (w - mu - 0.5 * np.sign(w - mu)) / sd
    p = {"both": 2 * stats.norm.sf(abs(z)), "right": stats.norm.sf(z), "left": stats.norm.cdf(z)}[tail]
    return dict(z=float(z), p=float(p), n=int(n))


def spearman(x, y, tail: str = "both") -> dict:
    alt = {"both": "two-sided", "right": "greater", "left": "less"}[tail]
    r = stats.spearmanr(x, y, alternative=alt)
    return dict(r=float(r.statistic), p=float(r.pvalue), n=len(x), method="spearman", tail=tail)


def pearson(x, y, tail: str = "both") -> dict:
    alt = {"both": "two-sided", "right": "greater", "left": "less"}[tail]
    r = stats.pearsonr(x, y, alternative=alt)
    return dict(r=float(r.statistic), p=float(r.pvalue), n=len(x), method="pearson", tail=tail)


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def available_subjects() -> list[str]:
    return [s for s in cfg.subject_list() if is_done(s)]


def _flat_row(r: dict, q: pd.Series) -> dict:
    """One row of scalar per-subject measures."""
    p3 = r["p3"]
    row = dict(
        subject=r["subject"], cond_order=r["cond_order"],
        # P3: mean of the smoothed ERP 500-1200 ms (H1) and the peak measures (H2, H3, H6)
        p3_mean_name=p3["name"]["mean_amp_uV"], p3_mean_control=p3["control"]["mean_amp_uV"],
        p3_amp_name=p3["name"]["peak_amp_uV"], p3_lat_name=p3["name"]["peak_lat_s"],
        p3_amp_omni=p3["name/omni"]["peak_amp_uV"], p3_lat_omni=p3["name/omni"]["peak_lat_s"],
        p3_amp_beam=p3["name/beam"]["peak_amp_uV"], p3_lat_beam=p3["name/beam"]["peak_lat_s"],
        det_omni=q["omni"], det_beam=q["beam"], det_both=q["both"],
        # paper: "the average of these two condition-independent values was used
        # for all subsequent analyses" -> detection measure for H2
        det_mean=(q["omni"] + q["beam"]) / 2,
        xc_att=r["xcorr_summary_0_500ms"]["att"], xc_ign=r["xcorr_summary_0_500ms"]["ign"],
        xc_ctrl=r["xcorr_summary_0_500ms"]["ctrl"],
        n_bad_channels=len(r["bad_channels"]), n_ics_removed=len(r["ica_excluded"]),
        ica_epochs_dropped_pct=r["ica_training"]["pct_dropped"],
        authors_ics=r["ica_vs_authors"]["n_authors"],
        authors_ics_matched=r["ica_vs_authors"]["n_authors_matched_and_removed"],
        erp_kept_name=r["erp_epochs_kept"]["name"], erp_kept_control=r["erp_epochs_kept"]["control"],
        erp_interp=r["erp_epochs_interpolated_channels"],
        control_words_used=r["control_words_used"],
        trf_r_att=r["trf"]["r_att_only_mean"], trf_r_ign=r["trf"]["r_ign_only_mean"],
    )
    # name = all names (replication); namem = names subsampled to the number of
    # control words (for name vs control: equal noise floor); control = control words
    for tag, prefix in (("name_locked", "name"), ("name_locked_matched", "namem"), ("control_locked", "control")):
        for c in ("all", "omni", "beam"):
            for s in ("att", "ign"):
                v = r[tag][c][s]
                key = f"{prefix}_{c}_{s}"
                row[f"{key}_before"], row[f"{key}_after"] = v["before"], v["after"]
                row[f"{key}_delta"] = v["after"] - v["before"]
    return row


def load_group(subjects: list[str] | None = None) -> dict:
    """Per-subject scalars (DataFrame), evokeds per condition and stacked arrays."""
    subjects = subjects or available_subjects()
    quest = dataio.load_name_questionnaire()
    rows, evokeds, arrays = [], {k: [] for k in CONDITIONS}, {}
    for s in subjects:
        p = output_paths(s)
        with open(p["json"]) as fh:
            rows.append(_flat_row(json.load(fh), quest.loc[s]))
        for ev in mne.read_evokeds(p["evoked"], verbose="error"):
            evokeds[ev.comment].append(ev)
        with np.load(p["tracking"]) as npz:
            for k in npz.files:
                arrays.setdefault(k, []).append(npz[k])
    arrays = {k: np.stack(v) for k, v in arrays.items()}
    return dict(subjects=subjects, df=pd.DataFrame(rows).set_index("subject"), evokeds=evokeds, arrays=arrays)


# --------------------------------------------------------------------------- #
# Grand averages
# --------------------------------------------------------------------------- #
def smoothed_pz(evokeds: list[mne.Evoked]) -> tuple[np.ndarray, np.ndarray]:
    """(n_subj, n_times) 100-ms smoothed ERP at Pz, and the time axis."""
    x = np.stack([ev.copy().pick([cfg.PZ_CHANNEL]).data[0] for ev in evokeds]) * 1e6
    return erp.moving_average(x, evokeds[0].info["sfreq"]), evokeds[0].times


def grand_p3_latency(evokeds: list[mne.Evoked]) -> float:
    """Peak of the grand-average smoothed Pz ERP within the P3 window (paper: 760 ms)."""
    x, t = smoothed_pz(evokeds)
    ga = x.mean(0)
    win = (t >= cfg.P3_WINDOW[0]) & (t <= cfg.P3_WINDOW[1])
    return float(t[win][np.argmax(ga[win])])


def group_peak_lag(gfp: np.ndarray, lags: np.ndarray, window: tuple[float, float]) -> float:
    """Lag of the maximum of the group-mean GFP within ``window`` (s)."""
    m = (lags >= window[0] - 1e-9) & (lags <= window[1] + 1e-9)
    return float(lags[m][np.argmax(gfp.mean(0)[m])])


# --------------------------------------------------------------------------- #
# Replication table
# --------------------------------------------------------------------------- #
def _fmt_test(t: dict) -> str:
    if "z" in t:
        return f"Z = {t['z']:.2f}, p = {t['p']:.3f}"
    sym = "rho" if t.get("method") == "spearman" else "r"
    return f"{sym} = {t['r']:.2f}, p = {t['p']:.3f}"


def replication_table(g: dict) -> pd.DataFrame:
    """Every statistic of the paper next to ours.

    ``agrees`` = same direction **and** same decision at alpha = .05 as the paper.
    """
    df, A = g["df"], g["arrays"]
    rows = []

    def add(h, what, paper, paper_stat, paper_p, ours, kind="z"):
        stat = ours["z"] if kind == "z" else ours["r"]
        same_dir = np.sign(stat) == np.sign(paper_stat)
        same_dec = (ours["p"] < 0.05) == (paper_p < 0.05)
        rows.append(dict(hyp=h, measure=what, paper=paper, ours=_fmt_test(ours), n=ours["n"],
                         agrees=bool(same_dir and same_dec)))

    # H1 - P3 presence
    add("H1", "P3 mean 500-1200 ms at Pz: name > control (one-sided)", "Z = 3.79, p < .001", 3.79, 0.0005,
        signrank(df.p3_mean_name, df.p3_mean_control, "right"))
    lat = grand_p3_latency(g["evokeds"]["name"])
    rows.append(dict(hyp="H1", measure="grand-average P3 latency (Pz, smoothed)", paper="760 ms",
                     ours=f"{lat * 1000:.0f} ms", n=len(df), agrees=bool(abs(lat - 0.76) <= 0.1)))
    # H2 - detections (mean of the omni and beam estimates, as in the paper) vs P3 amplitude
    add("H2", "P3 amplitude vs detected names (mean omni/beam), Spearman one-sided", "rho = .37, p = .052", 0.37, 0.052,
        spearman(df.det_mean, df.p3_amp_name, "right"), kind="r")
    # H3 - intelligibility
    add("H3", "detected names: omni > beam (one-sided)", "Z = 2.58, p = .005", 2.58, 0.005,
        signrank(df.det_omni, df.det_beam, "right"))
    add("H3", "P3 amplitude: omni > beam (one-sided)", "Z = 3.27, p < .001", 3.27, 0.0005,
        signrank(df.p3_amp_omni, df.p3_amp_beam, "right"))
    add("H3", "P3 latency: omni < beam (one-sided)", "Z = -2.62, p = .004", -2.62, 0.004,
        signrank(df.p3_lat_omni, df.p3_lat_beam, "left"))
    # H4 - tracking over consecutive segments
    add("H4", "xcorr magnitude 0-500 ms: attended > control", "Z = 4.00, p < .001", 4.00, 0.0005,
        signrank(df.xc_att, df.xc_ctrl, "right"))
    add("H4", "xcorr magnitude 0-500 ms: ignored > control", "Z = 3.96, p < .001", 3.96, 0.0005,
        signrank(df.xc_ign, df.xc_ctrl, "right"))
    add("H4", "xcorr magnitude 0-500 ms: attended > ignored", "Z = 1.88, p = .03", 1.88, 0.03,
        signrank(df.xc_att, df.xc_ign, "right"))
    lags = A["xc_lags"][0]
    for k, paper_ms, win in (("att", 156, (0.1, 0.2)), ("ign", 50, (0.0, 0.1))):
        pk = group_peak_lag(A[f"xc_gfp_{k}"], lags, win)
        pk_free = group_peak_lag(A[f"xc_gfp_{k}"], lags, (0.0, 0.5))
        rows.append(dict(hyp="H4", measure=f"group GFP peak lag, {k} (authors' search window {win[0]*1000:.0f}-{win[1]*1000:.0f} ms)",
                         paper=f"{paper_ms} ms", ours=f"{pk * 1000:.0f} ms (0-500 ms: {pk_free * 1000:.0f} ms)",
                         n=len(df), agrees=bool(abs(pk - paper_ms / 1000) <= 0.03)))
    # H5 - name-locked before vs after (two-sided, as in the authors' script)
    add("H5", "ignored: after > before name", "Z = 3.67, p < .001", 3.67, 0.0005,
        signrank(df.name_all_ign_after, df.name_all_ign_before))
    add("H5", "attended: after vs before name", "Z = 2.69, p = .007", 2.69, 0.007,
        signrank(df.name_all_att_after, df.name_all_att_before))
    add("H5", "increase ignored vs attended", "Z = 1.58, p = .114", 1.58, 0.114,
        signrank(df.name_all_ign_delta, df.name_all_att_delta))
    # H6 - correlations (two-sided Pearson)
    add("H6", "P3 amplitude vs delta attended", "r = .48, p = .03", 0.48, 0.03,
        pearson(df.p3_amp_name, df.name_all_att_delta), kind="r")
    add("H6", "P3 amplitude vs delta ignored", "r = .54, p = .01", 0.54, 0.01,
        pearson(df.p3_amp_name, df.name_all_ign_delta), kind="r")
    add("H6", "delta attended vs delta ignored", "r = .41, p = .06", 0.41, 0.06,
        pearson(df.name_all_att_delta, df.name_all_ign_delta), kind="r")
    # H7 - condition (paper: no difference, Suppl. Fig. 2; no statistic given)
    for s in ("att", "ign"):
        t = signrank(df[f"name_omni_{s}_delta"], df[f"name_beam_{s}_delta"])
        rows.append(dict(hyp="H7", measure=f"delta {s}: omni vs beam", paper="n.s. (Suppl. Fig. 2)",
                         ours=_fmt_test(t), n=t["n"], agrees=bool(t["p"] >= 0.05)))
    return pd.DataFrame(rows)


def extension_table(g: dict) -> pd.DataFrame:
    """Our additions: control-word-locked tracking vs name-locked tracking.

    Name vs control uses names subsampled to each subject's number of control
    words (``namem``): the GFP of an average has a noise floor ~ 1/sqrt(n).
    """
    df = g["df"]
    rows = []
    for s in ("att", "ign"):
        t1 = signrank(df[f"control_all_{s}_after"], df[f"control_all_{s}_before"])
        t2 = signrank(df[f"namem_all_{s}_delta"], df[f"control_all_{s}_delta"], "right")
        rows.append(dict(stream=s, test="control word: after vs before (two-sided)", result=_fmt_test(t1), n=t1["n"]))
        rows.append(dict(stream=s, test="increase after name (n matched) > after control word (one-sided)",
                         result=_fmt_test(t2), n=t2["n"]))
    return pd.DataFrame(rows)
