# ---
# jupyter:
#   jupytext:
#     formats: py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Group analysis: replication of Holtze et al. (2021)
#
# Needs the per-subject outputs from `uv run python -m src.run_all`.
# Every statistic of the paper is recomputed with the authors' test
# (`src/group.py`) and put next to the published value.
# `agrees` = same direction and same decision at alpha = .05.

# %%
import sys
import warnings

import matplotlib

if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import pandas as pd

from src import config as cfg, group, plotting

mne.set_log_level("error")
warnings.filterwarnings("ignore", message=".*encountered in (matmul|slogdet|det)", category=RuntimeWarning)
pd.set_option("display.width", 200, "display.max_colwidth", 80)


def done(fig, name):
    print("saved", plotting.save_group(fig, name))
    if "ipykernel" not in sys.modules:
        plt.close(fig)


# %%
g = group.load_group()
df = g["df"]
missing = sorted(set(cfg.subject_list()) - set(g["subjects"]))
print(f"{len(g['subjects'])} of {len(cfg.subject_list())} subjects available; missing: {missing or 'none'}")

# %% [markdown]
# ## 1. Data quality per subject

# %%
qa_cols = ["n_bad_channels", "ica_epochs_dropped_pct", "n_ics_removed", "authors_ics", "authors_ics_matched",
           "erp_kept_name", "erp_kept_control", "erp_interp", "control_words_used"]
print(df[qa_cols].round(1).to_string())
print("\nICA: authors' removed ICs that match one of our removed ICs (|r| > .8):",
      f"{df.authors_ics_matched.sum()} / {df.authors_ics.sum()}")

# %% [markdown]
# ## 2. Replication table

# %%
rep = group.replication_table(g)
print(rep.to_string(index=False))
print(f"\nagree with the paper: {rep.agrees.sum()} / {len(rep)}")

# %% [markdown]
# ## 3. Our extension: control-word-locked tracking

# %%
ext = group.extension_table(g)
print(ext.to_string(index=False))

# %% [markdown]
# ## 4. Figures

# %%
done(plotting.plot_group_erp(g), "fig3_p3_grand_average")
done(plotting.plot_group_xcorr(g), "fig4_xcorr_gfp")
done(plotting.plot_group_name_locked(g), "fig5_name_locked")
done(plotting.plot_group_correlations(g), "fig6_correlations")

# %%
cfg.TABLE_ROOT.mkdir(parents=True, exist_ok=True)
df.to_csv(cfg.TABLE_ROOT / "group_subject_measures.csv")
rep.to_csv(cfg.TABLE_ROOT / "group_replication.csv", index=False)
ext.to_csv(cfg.TABLE_ROOT / "group_extension.csv", index=False)
print("tables written to", cfg.TABLE_ROOT)
