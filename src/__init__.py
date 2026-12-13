"""Analysis code for the re-analysis of Holtze et al. (2021), OpenNeuro ds003516.

Modules
-------
config         paths, subject lists and every analysis parameter (with rationale)
dataio         loading raw EEG, events, stimulus envelopes and behavioural data
preprocessing  bad channels, ICA fitting / labelling / cleaning
erp            name / control-word epochs, epoch cleaning, P3 measures, cluster test
tracking       speech-envelope tracking: cross-correlation GFP and TRF
checks         sanity checks (asserts) used by the notebooks
plotting       figure helpers
"""
