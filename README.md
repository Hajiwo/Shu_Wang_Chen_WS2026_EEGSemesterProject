# Are they calling my name? A re-analysis with MNE-Python

Semester project for **Signal processing and analysis of human brain potentials (EEG)**, WS 2026/27 ([course page](https://www.s-ccs.de/course_EEG/)).

We re-analyse the dataset of

> Holtze, B., Jaeger, M., Debener, S., Adiloğlu, K., & Mirkovic, B. (2021). *Are They Calling My Name? Attention Capture Is Reflected in the Neural Tracking of Attended and Ignored Speech.* Frontiers in Neuroscience, 15, 643705. https://doi.org/10.3389/fnins.2021.643705

Participants attend to one of two competing audiobooks while their **own first name** is occasionally embedded in the ignored story. The paper reports:
- a **P3** to the name;
- *increased* neural tracking of **both** speech envelopes after the name (a "wake-up call");
- smaller and later P3s when the ignored story is attenuated by a beamformer.

Our goal is to reproduce these results **with a different pipeline** (MNE-Python instead of EEGLAB, automatic instead of manual cleaning, window-free statistics, TRFs) and then to extend the analysis.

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
│   ├── pipeline.py         the whole single-subject pipeline as one function
│   ├── run_all.py          batch runner over all subjects (cached, one log per subject)
│   ├── group.py            group loading + the authors' statistics (MATLAB-equivalent)
│   └── plotting.py         figure helpers
├── notebooks/              the analyses you run (each uses src/ and writes to results/)
│   ├── 01_first_subject.py        full pipeline for sub-001, step by step (jupytext "percent" notebook)
│   ├── 01_first_subject_m2.py     sub-001 with our Milestone 2 pipeline (Milestone 3 slides)
│   ├── 02_group_analysis.py       replication table H1–H7 and group figures
│   ├── 03_p3_robustness.py        P3 statistics under ICA × reference × rejection variants
│   ├── 04_tracking_robustness.py  name-locked tracking under ICA × sampling rate × channel set
│   └── 05_tracking_contrasts.py   tracking statistics: one contrast per subject, sign-flip test
└── results/
    ├── figures/sub-XXX/    per-subject QA figures
    ├── figures/group/      group figures (paper Fig. 3–5)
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

The tracking statistics in the slides' open questions (one contrast per subject and a sign-flip permutation test, instead of the linear mixed model) need the group table `results/tables/group_subject_measures.csv` from the batch run below:

```bash
uv run python notebooks/05_tracking_contrasts.py
```

### Replication pipeline and group analysis

Run the single-subject pipeline as a script (it writes figures to `results/figures/sub-001/` and numbers to `results/tables/sub-001_walkthrough.json`):

```bash
uv run python notebooks/01_first_subject.py
```

Or open it as a notebook. The `.py` file is a jupytext notebook, so run this once to get an `.ipynb`:

```bash
uv run jupytext --to notebook notebooks/01_first_subject.py
```

It runs in about 2 minutes (measured on an Apple M4 laptop), most of it ICA and autoreject.

**All subjects, then the group analysis:**

```bash
uv run python -m src.run_all
```

```bash
uv run python notebooks/02_group_analysis.py
```

`run_all` processes one subject at a time (about 40 minutes for 21 subjects) and skips subjects whose results are already there; `--force` recomputes. Running 3 subjects in parallel froze a 16 GB MacBook Air, so `--jobs` > 1 is only for machines with more memory. The robustness notebooks (`03_…`, `04_…`) read the raw data again and take about 20 minutes each.

## Pipeline at a glance

| Step | Authors (EEGLAB) | Ours (MNE) |
|---|---|---|
| Bad channels | none | robust MAD z-score (1–15 Hz, average reference, EOG regressed out) → interpolate |
| ICA training | 2–40 Hz, jointprob 2 SD | 1–100 Hz, average reference, local autoreject on an EOG-regressed copy |
| IC selection | visual | ICLabel (eye / heart) + EOG correlation \|r\| ≥ .5 |
| Reference | nose (ERP), average (tracking) | same (ICA on average reference, channel mean cleaned by regression) |
| ERP epochs | TBT ±150 µV | same (autoreject as robustness variant) |
| P3 test | a-priori 500–1200 ms window at Pz | same + cluster permutation test |
| Tracking | xcorr → GFP (500 Hz) | same at 100 Hz + permutation null + forward TRF |

Short `Decision:` comments next to each parameter in [src/config.py](src/config.py) give the reason for every change.

## Status

- Milestone 1: paper and dataset (presented 28.10.2026)
- Milestone 2: processing pipeline (presented 25.11.2026)
- Milestone 3: first subject analysed (slides 14.12.2026)
