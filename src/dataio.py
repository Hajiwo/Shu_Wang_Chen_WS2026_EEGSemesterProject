"""Loading raw EEG, events, stimulus envelopes and behavioural data of ds003516.

All event times returned here are in *absolute* seconds since the start of the
original recording (sample 0 of the .set file). Use :func:`abs_to_index` to
convert them into indices of a (possibly cropped / resampled) Raw object.
"""

from __future__ import annotations

import mne
import numpy as np
import pandas as pd
from pymatreader import read_mat

from . import config as cfg


# --------------------------------------------------------------------------- #
# Paths and participants
# --------------------------------------------------------------------------- #
def bids_file(subject: str, suffix: str, ext: str) -> "cfg.Path":
    """Path of a BIDS sidecar / data file, e.g. ``bids_file('001', 'eeg', '.set')``."""
    return (
        cfg.BIDS_ROOT
        / f"sub-{subject}"
        / "eeg"
        / f"sub-{subject}_task-{cfg.TASK}_{suffix}{ext}"
    )


def load_participants() -> pd.DataFrame:
    """participants.tsv plus helper columns.

    Adds ``subject`` ('001'), ``att_story`` (1 = left, 2 = right), ``ign_story``
    and ``included`` (bool). Note: participants.json documents the 'incl' level
    wrongly ("participants were excluded") - we rely on the paper instead.
    """
    df = pd.read_csv(cfg.BIDS_ROOT / "participants.tsv", sep="\t")
    df["subject"] = df["participant_id"].str.replace("sub-", "", regex=False)
    df["att_story"] = df["attended_ch"].map({"left": 1, "right": 2})
    df["ign_story"] = 3 - df["att_story"]
    df["included"] = df["incl"].eq("incl")
    assert set(df.loc[~df["included"], "subject"]) == set(cfg.EXCLUDED_SUBJECTS), (
        "participants.tsv exclusions differ from the paper"
    )
    return df.set_index("subject", drop=False)


# --------------------------------------------------------------------------- #
# Raw data
# --------------------------------------------------------------------------- #
def make_montage(subject: str) -> mne.channels.DigMontage:
    """Montage from electrodes.tsv (EEGLAB unit sphere -> MNE head coordinates).

    EEGLAB: +x nose, +y left ear.  MNE head frame: +x right ear, +y nose.
    So (x, y, z)_MNE = (-y, x, z)_EEGLAB, scaled to a 9.5 cm head radius.
    """
    el = pd.read_csv(bids_file(subject, "electrodes", ".tsv"), sep="\t")
    xyz = el[["x", "y", "z"]].to_numpy(float)
    pos = np.c_[-xyz[:, 1], xyz[:, 0], xyz[:, 2]] * cfg.HEAD_RADIUS_M
    ch_pos = dict(zip(el["name"], pos))
    for eog in cfg.EOG_CHANNELS:  # EOG electrodes are not on the scalp sphere
        ch_pos.pop(eog, None)
    return mne.channels.make_dig_montage(ch_pos=ch_pos, coord_frame="head")


def fix_boundary_annotations(raw: mne.io.BaseRaw) -> mne.io.BaseRaw:
    """Turn EEGLAB 'boundary' events into zero-length 'EDGE boundary' annotations.

    Decision: in EEGLAB a boundary's duration counts *removed* samples; MNE
    reads it as seconds of *present* data (up to 245 s here), which would mask
    whole audiobook blocks. Zero length + 'EDGE' prefix makes MNE filter each
    continuous piece separately, exactly as EEGLAB does.
    """
    ann = raw.annotations
    desc = np.array(ann.description, dtype=object)
    dur = ann.duration.copy()
    is_b = desc == "boundary"
    dur[is_b] = 0.0
    desc[is_b] = "EDGE boundary"
    raw.set_annotations(
        mne.Annotations(ann.onset, dur, desc.astype(str), orig_time=ann.orig_time)
    )
    return raw


def read_raw(subject: str, preload: bool = True) -> mne.io.BaseRaw:
    """Read the EEGLAB file, set channel types, montage and fix boundaries."""
    raw = mne.io.read_raw_eeglab(
        bids_file(subject, "eeg", ".set"), preload=preload, verbose="error"
    )
    raw.set_channel_types({ch: "eog" for ch in cfg.EOG_CHANNELS})
    raw.set_montage(make_montage(subject), on_missing="ignore")
    fix_boundary_annotations(raw)
    return raw


def annotation_times(raw: mne.io.BaseRaw, description: str) -> np.ndarray:
    """Absolute onsets (s) of all annotations with the given description."""
    # meas_date is None in this dataset, so onsets are relative to the first
    # sample of the Raw object -> only "absolute" before any cropping.
    assert raw.first_samp == 0, "read annotation times before cropping the Raw"
    ann = raw.annotations
    on = ann.onset[ann.description == description]
    return np.asarray(on, float)


def block_onsets(raw: mne.io.BaseRaw) -> np.ndarray:
    """Absolute onsets (s) of the five 10-min audiobook blocks (StartTrigger)."""
    on = annotation_times(raw, "StartTrigger")
    assert on.size == cfg.N_BLOCKS, f"expected 5 StartTriggers, got {on.size}"
    return on


def abs_to_index(raw: mne.io.BaseRaw, t_abs) -> np.ndarray:
    """Absolute time (s since original sample 0) -> index into ``raw.get_data()``."""
    return np.round((np.asarray(t_abs) - raw.first_time) * raw.info["sfreq"]).astype(
        int
    )


# --------------------------------------------------------------------------- #
# Stimuli and behaviour
# --------------------------------------------------------------------------- #
def load_stim_times() -> dict[str, np.ndarray]:
    """Name / control-word onsets relative to block start (s), shape (4 blocks, 10).

    Keys 'name_c1', 'name_c2', 'control_c1', 'control_c2'; cX = embedded in story X.
    """
    nt = read_mat(cfg.STIM_DIR / "name_time.mat")
    ct = read_mat(cfg.STIM_DIR / "control_time.mat")
    return {
        "name_c1": np.asarray(nt["name_time_c1"]),
        "name_c2": np.asarray(nt["name_time_c2"]),
        "control_c1": np.asarray(ct["control_time_c1"]),
        "control_c2": np.asarray(ct["control_time_c2"]),
    }


def load_envelopes(block: int) -> tuple[np.ndarray, np.ndarray]:
    """Pre-computed speech envelopes (500 Hz) of story 1 and story 2 for a block (1-5).

    The dataset ships envelopes only (no audio): |Hilbert| -> 15 Hz LP ->
    derivative -> half-wave rectification -> 500 Hz (authors' extract_envelope.m).
    The notebook checks that they indeed carry no power above 15 Hz.
    """
    s1 = np.asarray(read_mat(cfg.STIM_DIR / f"sig1_{block}.mat")["sig1"], float)
    s2 = np.asarray(read_mat(cfg.STIM_DIR / f"sig2_{block}.mat")["sig2"], float)
    return s1, s2


def load_name_questionnaire() -> pd.DataFrame:
    """Retrospectively reported number of detected names per 10-min block (0-10)."""
    q = read_mat(cfg.STIM_DIR / "name_quest.mat")["name_quest"]
    df = pd.DataFrame({k: np.asarray(v) for k, v in q.items()})
    df["subject"] = df["subj"].astype(int).map(lambda i: f"{i:03d}")
    return df.set_index("subject")


def load_control_order() -> np.ndarray:
    """Authors' random segment order for the control envelope, (21 subj, 120 seg, 5 blocks), 1-based."""
    return np.asarray(read_mat(cfg.STIM_DIR / "control_envelope_order.mat")["rand_array"])


def load_authors_ica(subject: str) -> dict:
    """Authors' ICA (49 x 49 matrices) and their manually chosen bad components (1-based)."""
    m = read_mat(cfg.AUTHORS_ICA_DIR / f"sub-{subject}_ica_weights_and_badcomps.mat")
    return m["icaw_badcomps"]


# --------------------------------------------------------------------------- #
# Event table
# --------------------------------------------------------------------------- #
def make_event_table(raw: mne.io.BaseRaw, subject: str) -> pd.DataFrame:
    """One row per name / control word with absolute onset, block and condition.

    Names come from the BIDS events ('omni' / 'beam'); control words are added
    from control_time.mat as in bjh_05_add_control_events.m. Both are embedded
    in the *ignored* story, so the cX column is chosen by the ignored story.
    """
    part = load_participants().loc[subject]
    ign = int(part["ign_story"])
    order = part["cond_order"]  # e.g. 'OBOB' for blocks 2-5
    cond_name = {"O": "omni", "B": "beam"}
    times = load_stim_times()
    starts = block_onsets(raw)

    rows = []
    for i, block in enumerate(cfg.NAME_BLOCKS):
        cond = cond_name[order[i]]
        for kind in ("name", "control"):
            rel = times[f"{kind}_c{ign}"][i]
            for k, t_rel in enumerate(rel):
                rows.append(
                    dict(
                        onset=starts[block - 1] + t_rel,
                        rel_onset=t_rel,
                        kind=kind,
                        cond=cond,
                        block=block,
                        idx=k,
                    )
                )
    ev = pd.DataFrame(rows).sort_values("onset").reset_index(drop=True)
    _check_names_match_bids_events(raw, ev)
    return ev


def _check_names_match_bids_events(raw: mne.io.BaseRaw, ev: pd.DataFrame) -> None:
    """Sanity: name onsets rebuilt from name_time.mat must equal the BIDS events."""
    for cond in ("omni", "beam"):
        bids_on = np.sort(annotation_times(raw, cond))
        ours = np.sort(ev.query("kind == 'name' and cond == @cond")["onset"].to_numpy())
        assert bids_on.size == ours.size == 20, (cond, bids_on.size, ours.size)
        err = np.abs(bids_on - ours).max()
        assert err < 0.004, f"{cond}: name onsets differ by up to {err * 1e3:.1f} ms"
