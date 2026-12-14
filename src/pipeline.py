"""Per-subject pipeline as one function, for batch runs over all subjects.

Runs the same steps as ``notebooks/01_first_subject.py`` (which shows them one
by one for sub-001) and saves everything the group analysis needs:

* ``derivatives/sub-XXX_ica.fif``          fitted ICA
* ``derivatives/sub-XXX_erp-epo.fif``      cleaned ERP epochs
* ``derivatives/sub-XXX_erp-ave.fif``      evokeds per condition
* ``derivatives/sub-XXX_tracking.npz``     cross-correlation / name-locked / TRF arrays
* ``results/tables/sub-XXX_results.json``  scalar results
* ``results/figures/sub-XXX/*.png``        QA figures (optional)

The single-subject cluster test and the M3 summary figure are only in the notebook.
"""

from __future__ import annotations

import json
import time
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mne  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import checks, config as cfg, dataio, erp, plotting, preprocessing, tracking  # noqa: E402

CONDITIONS = ("name", "control", "name/omni", "name/beam", "control/omni", "control/beam")
PIPELINE_VERSION = "2026-12-14b-m2-feedback"  # 0.1-40 Hz ERP, -1 s epochs, smoothness-regularised TRF


def _silence_known_warnings() -> None:
    # Apple M4 + Accelerate BLAS emit spurious "encountered in matmul/slogdet"
    # warnings; checks.check_blas_numerics() verifies the results are correct.
    warnings.filterwarnings("ignore", message=".*encountered in (matmul|slogdet|det)", category=RuntimeWarning)
    warnings.filterwarnings("ignore", category=RuntimeWarning, module="autoreject")
    mne.set_log_level("error")


def output_paths(subject: str) -> dict:
    d = cfg.DERIV_ROOT
    return dict(
        ica=d / f"sub-{subject}_ica.fif",
        epochs=d / f"sub-{subject}_erp-epo.fif",
        evoked=d / f"sub-{subject}_erp-ave.fif",
        tracking=d / f"sub-{subject}_tracking.npz",
        json=cfg.TABLE_ROOT / f"sub-{subject}_results.json",
    )


def is_done(subject: str) -> bool:
    """True if all outputs exist and were made by the current pipeline version."""
    p = output_paths(subject)
    if not all(f.exists() for f in p.values()):
        return False
    with open(p["json"]) as fh:
        return json.load(fh).get("pipeline_version") == PIPELINE_VERSION


def run_subject(subject: str, figures: bool = True, log=print) -> dict:
    """Full single-subject pipeline. Returns the scalar results dict."""
    _silence_known_warnings()
    t_start = time.time()
    cfg.DERIV_ROOT.mkdir(exist_ok=True)
    cfg.TABLE_ROOT.mkdir(parents=True, exist_ok=True)
    paths = output_paths(subject)
    res = {"subject": subject, "pipeline_version": PIPELINE_VERSION, "mne_version": mne.__version__}

    def fig_out(fig, name):
        if figures:
            plotting.save(fig, subject, name)
        plt.close(fig)

    # ---- 1. load + checks ---------------------------------------------------
    part = dataio.load_participants().loc[subject]
    att_story = int(part["att_story"])
    res["att_story"], res["cond_order"] = att_story, str(part["cond_order"])
    raw = dataio.read_raw(subject)
    starts = dataio.block_onsets(raw)
    events_df = dataio.make_event_table(raw, subject)  # asserts names == BIDS events
    checks.check_montage(raw)
    raw = preprocessing.crop_to_task(raw, starts)
    log(f"[{subject}] loaded, {len(events_df)} events")

    # ---- 2. preprocessing ---------------------------------------------------
    bads, badch_df = preprocessing.detect_bad_channels(raw)
    raw.info["bads"] = bads
    res["bad_channels"] = bads
    fig_out(plotting.plot_bad_channel_z(badch_df), "01_bad_channel_screen")

    ica_epochs, res["ica_training"] = preprocessing.make_ica_epochs(raw)
    ica = preprocessing.fit_ica(ica_epochs)
    exclude, ic_df = preprocessing.label_ica(ica, ica_epochs)
    res["ica_excluded"] = exclude
    res["ica_excluded_labels"] = ic_df.loc[ic_df["exclude"], "iclabel"].tolist()
    res["ica_vs_authors"] = checks.check_ica_matches_authors(
        ica, exclude, dataio.load_authors_ica(subject), raw.ch_names
    )
    ica.save(paths["ica"], overwrite=True)
    ic_df.to_csv(cfg.TABLE_ROOT / f"sub-{subject}_ica_labels.csv", index=False)
    fig_out(plotting.plot_excluded_ics(ica, ic_df, exclude), "02_ica_removed_components")
    del ica_epochs
    # Nose reference for the ERP branch (as the authors): the ICs' common-mode
    # weights carry the cleaning over from the average-reference ICA.
    ref_w, res["ica_ref_weights_r2"] = preprocessing.ic_reference_weights(raw, ica)
    res["ica_ref_weights"] = ref_w.tolist()
    checks.check_nose_cleaning(raw, ica, exclude, bads, ref_w)
    raw_nose = preprocessing.clean_raw_nose(raw, ica, exclude, bads, ref_w)
    if figures:
        fig_out(plotting.plot_blink_before_after(raw, raw_nose), "03_blinks_before_after_ica")
    log(f"[{subject}] ICA done, excluded {exclude}")

    # ---- 3. ERP (nose reference) -------------------------------------------
    raw_erp = erp.filter_for_erp(raw_nose)
    del raw_nose
    epochs = erp.make_epochs(raw_erp, events_df)
    checks.check_epochs(epochs)
    del raw_erp
    epochs_clean, rej = erp.reject_epochs(epochs)
    del epochs
    res["erp_rejection"] = cfg.ERP_REJECTION
    res["erp_epochs_kept"] = {k: len(epochs_clean[k]) for k in CONDITIONS}
    res["erp_epochs_interpolated_channels"] = rej["n_interp"]
    res["erp_globally_interpolated_channels"] = rej["global_interp"]
    evokeds = [epochs_clean[k].average() for k in CONDITIONS]
    for ev, k in zip(evokeds, CONDITIONS):
        ev.comment = k
    mne.write_evokeds(paths["evoked"], evokeds, overwrite=True)
    epochs_clean.save(paths["epochs"], overwrite=True)
    res["p3"] = {k: erp.p3_measures(ev) for k, ev in zip(CONDITIONS, evokeds)}
    fig_out(plotting.plot_erp_pz(epochs_clean, p3=res["p3"]["name"]), "04_erp_pz_name_vs_control")
    del epochs_clean
    log(f"[{subject}] ERP done, kept {res['erp_epochs_kept']['name']}/{res['erp_epochs_kept']['control']}")
    raw_clean = preprocessing.clean_raw(raw, ica, exclude, bads)  # average reference for tracking
    del raw

    # ---- 4. tracking --------------------------------------------------------
    raw_t = tracking.prepare_tracking_raw(raw_clean)
    del raw_clean
    blocks = tracking.load_blocks(raw_t, starts, att_story)
    del raw_t
    ctrl_order = dataio.load_control_order()[cfg.subject_list().index(subject)]
    xres = tracking.consecutive_xcorr(blocks, control_order=ctrl_order)
    lags = xres["lags"]
    res["xcorr_summary_0_500ms"] = xres["summary"]
    res["xcorr_vs_null_p"] = {  # each stream against its own null
        k: float((np.sum(xres["null_summary"][k] >= xres["summary"][k]) + 1) / (len(xres["null_summary"][k]) + 1))
        for k in ("att", "ign")
    }
    fig_out(plotting.plot_xcorr_gfp(xres), "07_xcorr_gfp")

    ctrl_clean = tracking.clean_control_words(events_df)
    res["control_words_used"] = int(len(ctrl_clean))
    nres_ctrl = tracking.name_locked_xcorr(
        blocks, pd.concat([events_df.query("kind == 'name'"), ctrl_clean]), att_story, kind="control"
    )
    # names: all 40 (replication) + subsampled to the control-word count (name vs control)
    n_ctrl = {"all": len(ctrl_clean), **ctrl_clean["cond"].value_counts().reindex(["omni", "beam"], fill_value=0).to_dict()}
    nres = tracking.name_locked_xcorr(blocks, events_df, att_story, kind="name", match_n=n_ctrl)
    i_b, i_a = cfg.N_SEG_AROUND_NAME - 1, cfg.N_SEG_AROUND_NAME
    for key, r in (("name_locked", nres), ("name_locked_matched", nres["matched"]), ("control_locked", nres_ctrl)):
        res[key] = {
            c: {s: dict(before=float(v[i_b]), after=float(v[i_a])) for s, v in r[c].items()}
            for c in ("all", "omni", "beam")
        }
    fig_out(plotting.plot_name_locked(nres, nres_ctrl), "08_name_locked_tracking")

    trf = tracking.fit_trf(blocks)
    res["trf"] = dict(
        alpha=trf["alpha"],
        alpha_rel=trf["alpha_rel"],
        alpha_at_floor=bool(trf["alpha_at_floor"]),
        alpha_at_upper_edge=bool(trf["alpha_at_upper_edge"]),
        hf_power_pct=trf["hf_power_pct"],
        cv_r_by_alpha_rel={f"{a:g}": v for a, v in trf["cv_r_by_alpha"].items()},
        r_joint_mean=float(trf["r_joint"].mean()),
        alpha_rel_att_only=trf["alpha_rel_att_only"],
        alpha_rel_ign_only=trf["alpha_rel_ign_only"],
        r_att_only_mean=float(trf["r_att_only"].mean()),
        r_ign_only_mean=float(trf["r_ign_only"].mean()),
    )
    log(f"[{subject}] tracking done")

    arrays = dict(
        xc_lags=lags, nl_centers=nres["centers"], trf_times=trf["times"],
        trf_gfp_att=trf["gfp_att"], trf_gfp_ign=trf["gfp_ign"], trf_coef=trf["coef"],
        xc_null_summary_att=xres["null_summary"]["att"], xc_null_summary_ign=xres["null_summary"]["ign"],
    )
    for k in ("att", "ign", "ctrl"):
        arrays[f"xc_{k}"] = xres["xcorr"][k]  # (n_ch, n_lags), mean over segments
        arrays[f"xc_gfp_{k}"] = xres["gfp"][k]
    for tag, r in (("name", nres), ("namem", nres["matched"]), ("control", nres_ctrl)):
        for c in ("all", "omni", "beam"):
            for s in ("att", "ign"):
                arrays[f"nl_{tag}_{c}_{s}"] = r[c][s]  # (12,) GFP mean 0-500 ms per segment
    np.savez_compressed(paths["tracking"], **arrays)

    res["runtime_s"] = round(time.time() - t_start, 1)
    with open(paths["json"], "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    log(f"[{subject}] finished in {res['runtime_s']} s")
    return res
