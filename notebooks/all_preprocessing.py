"""Preprocess the 21 included subjects and save the cleaned continuous data
as EEGLAB files (.set + .fdt) in results/.

Run from the eegcode folder with eegenv activated:
    python notebooks/all_preprocessing.py 001     # one subject (test first)
    python notebooks/all_preprocessing.py         # all 21 subjects
"""
import gc
import json
import sys
import time
import traceback
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from autoreject import AutoReject
from mne.preprocessing import ICA
from mne_icalabel import label_components
from pyprep.find_noisy_channels import NoisyChannels
from scipy.io import savemat

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import checks, config as cfg, dataio, preprocessing  # noqa: E402

OUT_DIR = cfg.PROJECT_ROOT / "results"
SUBJECTS = cfg.subject_list()  # 21 subjects (004, 007, 010, 016 excluded)
ICLABEL_P = 0.5                # remove an artifact IC only if its probability is >= 0.5
REJECT_LABELS = ["eye blink", "heart beat", "muscle artifact"]
OVERWRITE = True              # False: skip subjects that are already finished
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:5.0f} s]", *a, flush=True)


def to_struct_array(rows):
    """Convert a list of dicts to a 1 x n MATLAB struct array."""
    keys = list(rows[0])
    out = np.empty((1, len(rows)), dtype=[(k, object) for k in keys])
    for i, row in enumerate(rows):
        for k in keys:
            out[0, i][k] = row[k]
    return out


def save_eeglab(raw, stem, subject):
    """Save the 47 EEG channels as <stem>.set (metadata) + <stem>.fdt (float32, uV)."""
    r = raw.copy().pick("eeg")
    data = r.get_data()
    n_ch, n_t = data.shape
    sfreq = float(r.info["sfreq"])
    set_file, fdt_file = stem.with_suffix(".set"), stem.with_suffix(".fdt")

    # Channel locations: EEGLAB coordinates from the dataset's electrodes.tsv
    el = pd.read_csv(dataio.bids_file(subject, "electrodes", ".tsv"), sep="\t").set_index("name")
    chanlocs = []
    for ch in r.ch_names:
        x, y, z = el.loc[ch, ["x", "y", "z"]].astype(float)
        azimuth = np.degrees(np.arctan2(y, x))
        elevation = np.degrees(np.arctan2(z, np.hypot(x, y)))
        chanlocs.append(dict(
            labels=ch, X=x, Y=y, Z=z, sph_theta=azimuth, sph_phi=elevation,
            sph_radius=float(np.sqrt(x * x + y * y + z * z)),
            theta=-azimuth, radius=0.5 - elevation / 180, type="EEG"))

    # Events: EEGLAB latencies start at 1; restore the name 'boundary' so that
    # EEGLAB filters the pieces between recording gaps separately
    ev, ev_id = mne.events_from_annotations(r, regexp=None, verbose="error")
    names = {v: ("boundary" if k == "EDGE boundary" else str(k)) for k, v in ev_id.items()}
    events = [dict(type=names[code], latency=float(samp - r.first_samp + 1),
                   duration=0.0, urevent=float(i + 1))
              for i, (samp, _, code) in enumerate(ev)]

    e = np.zeros((0, 0))  # empty MATLAB array
    EEG = dict(
        setname=stem.name, filename=set_file.name, filepath="", subject=f"sub-{subject}",
        group="", condition="", session=e, comments="", nbchan=float(n_ch), trials=1.0,
        pnts=float(n_t), srate=sfreq, xmin=0.0, xmax=(n_t - 1) / sfreq, times=e,
        data=fdt_file.name, icaact=e, icawinv=e, icasphere=e, icaweights=e, icachansind=e,
        chanlocs=to_struct_array(chanlocs), urchanlocs=e, chaninfo=dict(nosedir="+X"),
        ref="averef", event=to_struct_array(events), urevent=e, eventdescription=e,
        epoch=e, epochdescription=e, reject=e, stats=e, specdata=e, specicaact=e,
        splinefile="", icasplinefile="", dipfit=e, history="", saved="yes",
        etc=dict(first_sample_in_original=float(r.first_samp + 1)), datfile=fdt_file.name)
    (data * 1e6).astype("<f4").T.tofile(fdt_file)  # V -> uV, channels vary fastest
    savemat(set_file, {"EEG": EEG}, do_compression=True)

    # Read the file back and compare it with the data in memory
    back = mne.io.read_raw_eeglab(set_file, preload=True, verbose="error")
    assert back.ch_names == r.ch_names and back.n_times == n_t, "channels or length differ"
    assert np.allclose(back.get_data(), data, rtol=1e-6, atol=1e-9), "saved waveform differs"


def preprocess(S):
    """Run the pipeline for one subject. Returns (clean raw, summary, IC table)."""
    res = {}

    # ---- data: keep only the audiobook blocks ----
    raw = dataio.read_raw(S)
    raw = preprocessing.crop_to_task(raw, dataio.block_onsets(raw))

    # ---- bad channels: PyPREP flat / deviation / correlation ----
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
    log(S, "PyPREP bads:", bads)

    # ---- ICA training epochs: 1-100 Hz, average reference, autoreject ----
    tmp = raw.copy()
    tmp.set_eeg_reference("average", verbose="error")
    tmp.filter(cfg.ICA_L_FREQ, cfg.ICA_H_FREQ, picks=["eeg", "eog"], verbose="error")
    edges = tmp.annotations.onset[tmp.annotations.description == "EDGE boundary"]
    if edges.size:  # epochs must not cross a recording gap
        tmp.annotations.append(edges - 0.5, 1.0, "BAD_boundary")
    ica_ep = mne.make_fixed_length_epochs(tmp, duration=1.0, preload=True, verbose="error")
    del tmp
    rng = np.random.default_rng(cfg.RANDOM_STATE)
    fit_idx = np.sort(rng.choice(len(ica_ep), min(cfg.ICA_AR_N_FIT, len(ica_ep)), replace=False))
    judge = ica_ep.copy().pick("eeg", exclude="bads")
    ar = AutoReject(n_interpolate=np.array([1, 4, 8]), cv=5, random_state=cfg.RANDOM_STATE,
                    n_jobs=1, verbose=False)
    ar.fit(judge[fit_idx])
    bad_ep = ar.get_reject_log(judge).bad_epochs
    del judge, ar
    n0 = len(ica_ep)
    ica_ep = ica_ep[~bad_ep]
    res["ica_training"] = dict(n_epochs_before=n0, n_epochs_kept=len(ica_ep),
                               pct_dropped=100 * (1 - len(ica_ep) / n0))
    log(S, "ICA epochs:", res["ica_training"])

    # ---- ICA: extended Picard, with extended Infomax as fallback ----
    # The average reference removes one dimension, hence n_channels - 1 components
    n_comp = len(mne.pick_types(ica_ep.info, eeg=True, exclude="bads")) - 1
    try:
        ica = ICA(n_components=n_comp, method="picard", fit_params=dict(ortho=False, extended=True),
                  max_iter="auto", random_state=cfg.RANDOM_STATE)
        with np.errstate(all="ignore"):
            ica.fit(ica_ep, picks="eeg", decim=2, verbose="error")
        res["ica_method"] = "picard (extended)"
    except Exception as err:  # noqa: BLE001
        log(S, "Picard failed:", repr(err)[:300])
        ica = ICA(n_components=n_comp, method="infomax", fit_params=dict(extended=True),
                  max_iter="auto", random_state=cfg.RANDOM_STATE)
        ica.fit(ica_ep, picks="eeg", decim=2, verbose="error")
        res["ica_method"] = f"infomax (extended), Picard failed: {type(err).__name__}"
    log(S, "ICA fitted:", res["ica_method"])

    # ---- artifact ICs: ICLabel eye / heart / muscle, p > ICLABEL_P ----
    lab = label_components(ica_ep, ica, method="iclabel")
    df = pd.DataFrame(dict(ic=np.arange(ica.n_components_), iclabel=lab["labels"],
                           proba=np.asarray(lab["y_pred_proba"], dtype=float)))
    df["excluded"] = df["iclabel"].isin(REJECT_LABELS) & (df["proba"] >= ICLABEL_P)
    exclude = df.loc[df["excluded"], "ic"].tolist()
    res["ica_excluded"] = exclude
    res["ica_vs_authors"] = checks.check_ica_matches_authors(
        ica, exclude, dataio.load_authors_ica(S), raw.ch_names)
    del ica_ep
    log(S, "excluded ICs:", exclude)

    # ---- average reference, remove ICs, interpolate bad channels (unfiltered data) ----
    raw_clean = preprocessing.clean_raw(raw, ica, exclude, bads)
    return raw_clean, res, df


def main():
    wanted = sys.argv[1:] or SUBJECTS
    unknown = set(wanted) - set(SUBJECTS)
    if unknown:
        sys.exit(f"Not among the 21 included subjects: {sorted(unknown)}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Files are numbered 01-21; this table maps the numbers to the subject IDs
    pd.DataFrame(dict(file=[f"preprocessing_{i:02d}" for i in range(1, len(SUBJECTS) + 1)],
                      subject=[f"sub-{s}" for s in SUBJECTS])
                 ).to_csv(OUT_DIR / "preprocessing_mapping.csv", index=False)

    failed = []
    for i, S in enumerate(SUBJECTS, start=1):
        if S not in wanted:
            continue
        stem = OUT_DIR / f"preprocessing_{i:02d}"
        json_file = stem.with_suffix(".json")
        if json_file.exists() and not OVERWRITE:
            log(S, "already done, skipped")
            continue
        try:
            raw_clean, res, df = preprocess(S)
            save_eeglab(raw_clean, stem, S)
            res.update(subject=f"sub-{S}", iclabel_threshold=ICLABEL_P,
                       first_sample_in_original=int(raw_clean.first_samp + 1),
                       n_samples=int(raw_clean.n_times),
                       components=df.round(3).to_dict("records"))
            # Written last: an existing .json means that this subject is complete
            json_file.write_text(json.dumps(res, indent=2, default=lambda o: o.item()),
                                 encoding="utf-8")
            log(S, "saved as", stem.name)
            del raw_clean
        except Exception:  # noqa: BLE001  one failure must not stop the other subjects
            traceback.print_exc()
            failed.append(S)
        gc.collect()
    log("Finished. Failed subjects:", failed or "none")


if __name__ == "__main__":
    main()