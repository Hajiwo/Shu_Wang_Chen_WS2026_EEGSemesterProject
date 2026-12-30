# Are they calling my name? A re-analysis with MNE-Python

Semester project for **Signal processing and analysis of human brain potentials (EEG)**, WS 2026/27 ([course page](https://www.s-ccs.de/course_EEG/)).

We re-analyse the dataset of

> Holtze, B., Jaeger, M., Debener, S., Adiloğlu, K., & Mirkovic, B. (2021). *Are They Calling My Name? Attention Capture Is Reflected in the Neural Tracking of Attended and Ignored Speech.* Frontiers in Neuroscience, 15, 643705. https://doi.org/10.3389/fnins.2021.643705

Participants attend to one of two competing audiobooks while their **own first name** is occasionally embedded in the ignored story. The paper reports:
- a **P3** to the name;
- *increased* neural tracking of **both** speech envelopes after the name (a "wake-up call");
- smaller and later P3s when the ignored story is attenuated by a beamformer.

Our goal is to reproduce these results **with a different pipeline** (MNE-Python instead of EEGLAB, automatic instead of manual cleaning, window-free statistics, TRFs) and then to extend the analysis.

authors' code: https://github.com/BjoernHoltze/EEGCompetingSpeakerNameDistraction

## Repository layout

```
.
├── README.md               this file
├── pyproject.toml          dependencies (exact versions locked in uv.lock)
├── uv.lock
├── src/                    analysis code (imported by the notebooks)
│   ├── config.py           paths, subjects, every parameter with its rationale
│   ├── dataio.py           raw EEG, events, envelopes, questionnaire, authors' ICA
│   ├── preprocessing.py    bad channels, ICA fitting / ICLabel / cleaning
│   ├── erp.py              name & control-word epochs, TBT / autoreject, P3, cluster test
│   ├── tracking.py         cross-correlation GFP (replication), name-locked, TRF
│   ├── checks.py           sanity checks (asserts)
│   └── plotting.py         figure helpers
├── notebooks/              the analyses you run (each uses src/ and writes to results/)
│   ├── 01_first_subject.py        full pipeline for sub-001, step by step (jupytext "percent" notebook)
│   ├── 01_first_subject_m2.py     sub-001 with our Milestone 2 pipeline (Milestone 3 slides)
│   └── 05_tracking_contrasts.py   tracking statistics: one contrast per subject, sign-flip test
└── results/
    ├── figures/sub-001/    QA and result figures of sub-001
    └── tables/             JSON / CSV results
```

`src/` holds the functions; `notebooks/` holds the analyses that use them. Each notebook is a plain `.py` file: it runs from top to bottom as a script and saves its figures and tables in `results/`. `01_first_subject.py` is also a Jupyter notebook in jupytext format (cells start with `# %%`), so it can be opened and run cell by cell (see Run).

## Setup

The environment is managed with [uv](https://docs.astral.sh/uv/). Python 3.12; all package versions are pinned in `uv.lock`.

```bash
uv sync
```

**Data.** Download OpenNeuro [ds003516](https://openneuro.org/datasets/ds003516) (about 13 GB, 25 subjects). By default the code expects it at `/Volumes/KINGSTON/EEG dataset/ds003516`. Elsewhere, set:

```bash
export EEG_BIDS_ROOT="/path/to/ds003516"
```

## Run

### Milestone 3

The Milestone 3 slides come from `notebooks/01_first_subject_m2.py`: sub-001 through our Milestone 2 pipeline, with the changes the Milestone 2 feedback asked for. It writes the slide figure to `results/figures/sub-001/m3_slide_overview_m2.png` and the numbers to `results/tables/sub-001_walkthrough_m2.json`, and takes about 3 minutes.

```bash
uv run python notebooks/01_first_subject_m2.py
```

The tracking statistics in the slides' open questions (one contrast per subject and a sign-flip permutation test, instead of the linear mixed model) use the group table `results/tables/group_subject_measures.csv`:

```bash
uv run python notebooks/05_tracking_contrasts.py
```

### Replication pipeline

Run the single-subject pipeline as a script (it writes figures to `results/figures/sub-001/` and numbers to `results/tables/sub-001_walkthrough.json`):

```bash
uv run python notebooks/01_first_subject.py
```

Or open it as a notebook. The `.py` file is a jupytext notebook, so run this once to get an `.ipynb`:

```bash
uv run jupytext --to notebook notebooks/01_first_subject.py
```

It runs in about 2 minutes (measured on an Apple M4 laptop), most of it ICA and autoreject.

## Pipeline at a glance

| Step | Authors (EEGLAB) | Ours (MNE-Python, Milestone 3) |
|---|---|---|
| Bad channels | not reported | PyPREP (flat / deviation / correlation, after 50 Hz line-noise removal) → spherical-spline interpolation |
| Reference | P3: nose; tracking: common average | common average for both analyses (after interpolation) |
| ICA | copy 2–40 Hz, 1-s segments, jointprob 2 SD; extended Infomax (runica) | copy 1–100 Hz (as ICLabel expects), average reference; autoreject on 1-s segments; extended Infomax (Picard) |
| Artifact ICs | visual inspection (blinks, heartbeat) | ICLabel (eye / heart / muscle, p ≥ 0.8) + visual check |
| ERP filter | 0.1–10 Hz Hamming FIR | 0.1–40 Hz zero-phase FIR, on continuous data |
| ERP epochs | −500 to 1500 ms; baseline −500 to 0 ms | −1000 to 1500 ms; baseline −200 to 0 ms |
| ERP epoch rejection | TBT ±150 µV, ≤ 2 bad channels interpolated per epoch | autoreject (local): thresholds per channel, interpolate or drop |
| P3 measure | Pz, 100 ms moving average; mean 500–1200 ms | posterior ROI ≈ Pz (E04, E24, E29, E30); mean 500–1200 ms; no smoothing |
| P3 statistics | one-sided Wilcoxon signed-rank (name vs. control) | TFCE permutation test (channels × time) + Wilcoxon on the ROI |
| Tracking EEG | common average; 1–15 Hz; 500 Hz | common average; 1–15 Hz; resampled to 100 Hz |
| Tracking method | cross-correlation EEG × envelope; before −5 to 0 s vs. after 0.6 to 5.6 s | forward TRF with both envelopes (Tikhonov + temporal-smoothness term); cross-correlation in the authors' windows, also around control words |
| Tracking statistics | Wilcoxon signed-rank, before vs. after, per stream | per-subject contrasts (after − before; ignored − attended; name − control), sign-flip permutation test |

Short `Decision:` comments next to each parameter in [src/config.py](src/config.py) give the reason for every change.

## Status

- Milestone 1: paper and dataset (presented 28.10.2026)
- Milestone 2: processing pipeline (presented 25.11.2026)
- Milestone 3: first subject analysed (slides 14.12.2026)
