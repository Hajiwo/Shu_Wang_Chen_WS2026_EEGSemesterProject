# Are they calling my name? Milestone 3: one subject through the pipeline

Team FIREFOX (Ruiyi Shu, Yanlin Wang, Jundong Chen) · EEG course project, WS 2026/27

This branch (`milestone-3`) holds **only the single-subject part** of the project:
the preprocessing and analysis pipeline, run on **sub-001**, and the Milestone 3 slides.
The group analysis (all 21 subjects) is not part of this branch.

## The study

Holtze et al. (2021), *Are they calling my name? Attention capture is reflected in the
neural tracking of attended and ignored speech*, Front. Neurosci. 15:643705.
Data: OpenNeuro ds003516. 21 participants listen to two audiobooks at once and attend to one.
Their own first name is inserted 40 times into the ignored story; 40 control words serve as a comparison.
Two EEG measures: the **P3** to the name, and **speech-envelope tracking** before vs after the name.

## What is here

```
milestones/
  M3_RuiyiShu_YanlinWang_JundongChen.pptx   the 2 Milestone 3 slides
  milestone3.md                             slide text, feedback answers, open questions
notebooks/
  01_first_subject.py   sub-001 through the whole pipeline (jupytext; runs as a script)
  01_first_subject_m2.py  sub-001 with our Milestone-2 choices (the Milestone 3 slides)
  02_tracking_contrasts.py  LMM replacement: per-subject contrasts, sign-flip test (needs the group table)
src/
  config.py         all parameters; every choice that differs from the authors has a Decision comment
  dataio.py         BIDS reading, events (names + control words), envelopes, authors' ICA files
  preprocessing.py  bad channels, ICA (fit, ICLabel labelling), cleaning in nose / average reference
  erp.py            epochs, TBT epoch rejection, P3 measures, cluster permutation test
  tracking.py       cross-correlation tracking, name-locked analysis, forward TRF
  checks.py         sanity checks (montage, filter orders, time base, cleaning equivalence)
  plotting.py       single-subject figures
results/
  figures/sub-001/  all QA and result figures of sub-001
  tables/           sub-001 results (JSON) and ICA labels (CSV)
```

## Run it

Python 3.12 with [uv](https://docs.astral.sh/uv/). The dataset path defaults to the external
drive; set `EEG_BIDS_ROOT` to use another location.

```bash
uv sync
uv run python notebooks/01_first_subject.py
```

The run takes a few minutes. Intermediate files (ICA, epochs) go to `derivatives/` (not tracked).
