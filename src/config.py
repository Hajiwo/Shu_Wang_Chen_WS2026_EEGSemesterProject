"""Central configuration: paths, subjects and analysis parameters.

Every parameter that differs from (or deliberately copies) the original
pipeline of Holtze et al. (2021) carries a one-line Decision/Rationale comment.
"""

import os
from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parents[1]


# Decision: dataset location comes from an environment variable (default: the
# external drive) so the code runs unchanged on another computer.
'''
BIDS_ROOT = Path(
    os.environ.get("EEG_BIDS_ROOT", "/Volumes/KINGSTON/EEG dataset/ds003516")
)
'''

_LOCAL_BIDS = PROJECT_ROOT / "data"
_DEFAULT_BIDS = (
    _LOCAL_BIDS if _LOCAL_BIDS.exists()
    else Path("/Volumes/KINGSTON/EEG dataset/ds003516")
)
BIDS_ROOT = Path(os.environ.get("EEG_BIDS_ROOT", _DEFAULT_BIDS))


TASK = "AttendedSpeakerParadigmOwnName"
STIM_DIR = BIDS_ROOT / "stimuli"
AUTHORS_ICA_DIR = BIDS_ROOT / "sourcedata"  # authors' ICA weights + bad comps

DERIV_ROOT = PROJECT_ROOT / "derivatives"  # our intermediate files (git-ignored)
FIG_ROOT = PROJECT_ROOT / "results" / "figures"
TABLE_ROOT = PROJECT_ROOT / "results" / "tables"

# --------------------------------------------------------------------------- #
# Dataset facts (from the paper, participants.tsv and the authors' code)
# --------------------------------------------------------------------------- #
SFREQ = 500.0
N_BLOCKS = 5
BLOCK_DURATION = 600.0  # s, each audiobook block
NAME_BLOCKS = (2, 3, 4, 5)  # names / control words only occur in blocks 2-5
N_NAMES_PER_BLOCK = 10
EOG_CHANNELS = ["E19", "E20"]  # below the left / right eye
# Decision: E04 is the authors' "Pz" (bjh_08_get_p3_amp_lat.m); equidistant cap,
# posterior midline at ~45 deg elevation.
PZ_CHANNEL = "E04"
HEAD_RADIUS_M = 0.095  # electrodes.tsv is on a unit sphere; scale to a head

# Subjects excluded by the authors (hearing thresholds x3, movement x1).
EXCLUDED_SUBJECTS = ("004", "007", "010", "016")

RANDOM_STATE = 97

# --------------------------------------------------------------------------- #
# Bad channels (not part of the original pipeline)
# --------------------------------------------------------------------------- #
# Decision: robust z-score (across channels) of each channel's log *MAD over
# time*, |z| > 4 flags a channel, screened in the band all analyses use
# (1-15 Hz), in the average reference and with the two EOG channels regressed
# out. Rationale: the old screen (1-40 Hz, nose reference) flagged 30 of 31
# channels at the cap edge: E46 / E51 for 20-40 Hz frontalis EMG (no analysis
# uses > 15 Hz), E52 / E60 for being *quiet* because they sit next to the nose
# reference, E07 / E46 / E51 for eye activity (ICA's job). sub-005: 5 -> 0 flags.
# A dead channel (MAD < 0.5 uV, nose reference) is always flagged.
# Authors had no channel-level step (only epoch-wise TBT interpolation).
BADCH_Z_THRESH = 4.0
BADCH_L_FREQ, BADCH_H_FREQ = 1.0, 15.0

# --------------------------------------------------------------------------- #
# ICA
# --------------------------------------------------------------------------- #
# Decision: 1-100 Hz + 50 Hz notch for the ICA copy (authors: 2-40 Hz passband).
# 1 Hz HP removes drifts that hurt ICA; 1-100 Hz is what ICLabel was trained on.
ICA_L_FREQ = 1.0
ICA_H_FREQ = 100.0
LINE_FREQ = 50.0
ICA_EPOCH_LEN = 1.0  # s, same consecutive 1-s pieces as the authors
# Decision: autoreject (local) decides which 1-s epochs are unusable for ICA;
# fitted on a random subset of epochs for speed. It judges an EOG-regressed
# copy, so blink / eye-movement epochs survive and ICA can learn them (on the
# raw copy up to 86 % of a subject's epochs were dropped, sub-024).
ICA_AR_N_FIT = 400
# Decision: extended Infomax, i.e. the authors' algorithm (runica 'extended')
# and the one ICLabel was trained on. (Picard would be faster but crashes on
# Apple M4: Accelerate BLAS raises spurious FP-overflow flags, see checks.py.)
ICA_METHOD = "infomax"
ICA_FIT_PARAMS = dict(extended=True)
# Decision: remove only stereotypical artefacts (as the authors did, who removed
# blinks / heartbeat by eye), but chosen automatically by ICLabel -> reproducible.
ICLABEL_REJECT_LABELS = ("eye blink", "heart beat")
ICLABEL_MIN_PROBA = 0.5
# Decision: EOG criterion with an *absolute* |r| > 0.5 (find_bads_eog,
# measure='correlation'). MNE's default adaptive z-score re-standardises after
# removing the eye ICs and then flagged 23 ICs with |r| = .05-.25 (13 of them
# ICLabel 'brain', p > .8). No IC that ICLabel missed has |r| > .25.
EOG_R_THRESH = 0.5

# --------------------------------------------------------------------------- #
# ERP / P3
# --------------------------------------------------------------------------- #
# Decision: nose reference for the ERP / P3 branch, as the authors. Rationale:
# with the average reference the paper's omni < beam P3 latency effect
# disappears (Z = -0.78 vs -2.61 across the 21 subjects); we follow the authors here.
# ICA is still fit on average-referenced data (ICLabel needs it); see
# preprocessing.clean_raw_nose for how the cleaning carries over.
ERP_REFERENCE = "nose"
# Decision: the authors' epoch rejection (TBT: |x| > 150 uV marks a channel;
# interpolate <= 2 channels per epoch, else drop). Rationale: in the nose
# reference, local autoreject dropped 306 / 1680 epochs (up to 49 / 80 per
# subject, more omni than beam names, i.e. the largest P3s); TBT drops 13.
# 'autoreject' remains available as a robustness variant.
ERP_REJECTION = "tbt"
# Decision (M2 feedback): 0.1-40 Hz instead of the authors' 0.1-10 Hz (the
# feedback called the 10 Hz cut "crazy"; their 100 ms moving average then
# smooths a second time). The P3 (500-1200 ms) is far below 10 Hz, so its mean
# amplitude hardly depends on the cut; the authors' 100 ms smoothing is kept
# for their measures (window mean and peak) to replicate them. High-pass 0.1 Hz as the authors (MNE 'auto' FIR = their
# EEGLAB order, 16500 taps; checks.check_filter_orders).
ERP_L_FREQ = 0.1
ERP_H_FREQ = 40.0
# Decision (M2 feedback): epochs start 1 s before the word, 500 ms before the
# authors' baseline (-500 ... 0 ms), so the noise level before the baseline is
# visible. End 1.5 s as the authors (the P3 window reaches 1.2 s).
ERP_TMIN, ERP_TMAX = -1.0, 1.5
ERP_BASELINE = (-0.5, 0.0)
# The authors' TBT rejection looked at their -500 ... 1500 ms epochs; our extra
# 500 ms at the start are only for display and are not judged.
TBT_TMIN = -0.5
P3_WINDOW = (0.5, 1.2)  # s, authors' window (picked from the grand average)
P3_SMOOTH_WIN = 0.1  # s, authors' moving-average smoothing before peak picking
P3_AMP_WIN = 0.1  # s, amplitude = mean of peak latency +- 50 ms
# Decision: cluster-based permutation test (sensors x time) as a window-free
# alternative to the authors' a-priori 500-1200 ms window at Pz.
CLUSTER_N_PERM = 1000
CLUSTER_DECIM = 5  # 500 -> 100 Hz for the test (data are low-passed at 40 Hz < 50 Hz Nyquist)

# --------------------------------------------------------------------------- #
# Speech-envelope tracking
# --------------------------------------------------------------------------- #
TRACK_L_FREQ = 1.0  # same 1-15 Hz band as the authors
TRACK_H_FREQ = 15.0
# Decision: downsample EEG + envelopes to 100 Hz (authors: 500 Hz). Content is
# < 15 Hz, 10 ms lag resolution is enough, and it makes permutation nulls cheap.
TRACK_SFREQ = 100.0
SEG_LEN = 5.0  # s, authors' segment length (Jaeger et al., 2020)
MAX_LAG = 1.0  # s, lags -1000 ... +1000 ms
SUMMARY_LAGS = (0.0, 0.5)  # s, cross-correlation magnitude = mean over 0-500 ms
NAME_CUT = 0.6  # s, the name itself (0-0.6 s) is cut out
N_SEG_AROUND_NAME = 6  # six 5-s segments before and after each name
# Decision: a control word is excluded from the control-locked analysis if a
# name occurs from 6.5 s before (name + 1.5 s of P3 reaches into the -5...0 s
# segment) to 5.6 s after it (inside the after segment).
CONTROL_EXCLUDE_WINDOW = (-6.5, 5.6)
# Decision: a permutation null (shuffled envelope segments) instead of a single
# shuffled control, so single-subject values can be compared to chance.
N_PERM = 100

# TRF (our extension): forward model, both envelopes jointly, Tikhonov
# regularisation (TRF_REG_TYPE below).
TRF_TMIN, TRF_TMAX = -0.1, 0.5
# Decision: regularisation strength relative to the data, alpha = rel x
# n_samples (the mean eigenvalue of the z-scored lagged design), rel = 1 ...
# 1000, chosen by CV. Rationale (plain ridge): below rel = 1 the CV r is flat (sub-012: .0574 at alpha = 1 vs
# .0569 at 1e6, fold SE .003) but the TRF is 15-92 % power > 20 Hz, where the
# 1-15 Hz data have no energy - those weights are undetermined noise (the old
# absolute grid 1 ... 1e10 picked alpha = 1 for sub-003/012/018).
TRF_REL_ALPHAS = [10.0**k for k in (0, 0.5, 1, 1.5, 2, 2.5, 3)]
# Decision (M2 feedback): Tikhonov regularisation with a temporal smoothness
# constraint (MNE 'laplacian' over lags; plain ridge across the two envelopes,
# so their TRFs are not pulled together). sub-012: the CV optimum is now inside
# the grid (rel = 10-100, r = .0572) instead of at its floor with ridge (.0569).
TRF_REG_TYPE = ("laplacian", "ridge")


def subject_list(include_excluded: bool = False) -> list[str]:
    """Return subject labels ('001' ... '025'), by default without the 4 excluded ones."""
    subs = [f"{i:03d}" for i in range(1, 26)]
    if include_excluded:
        return subs
    return [s for s in subs if s not in EXCLUDED_SUBJECTS]
