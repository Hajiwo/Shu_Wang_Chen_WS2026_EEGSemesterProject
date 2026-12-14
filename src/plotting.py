"""Figure helpers. Every function returns a matplotlib Figure and never calls plt.show()."""

from __future__ import annotations

import matplotlib.pyplot as plt
import mne
import numpy as np

from . import config as cfg

COL = {"att": "#c0392b", "ign": "#2471a3", "ctrl": "#7f8c8d", "name": "#2471a3", "control": "#7f8c8d"}
LABEL = {"att": "to-be-attended", "ign": "to-be-ignored", "ctrl": "control"}
SHORT = {"att": "attended", "ign": "ignored"}


def save(fig: plt.Figure, subject: str, name: str) -> str:
    """Save to results/figures/sub-XXX/<name>.png and return the path."""
    out = cfg.FIG_ROOT / f"sub-{subject}"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    return str(path)


# --------------------------------------------------------------------------- #
# Preprocessing sanity plots
# --------------------------------------------------------------------------- #
def plot_bad_channel_z(df) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(10, 2.5))
    x = np.arange(len(df))
    ax.bar(x - 0.2, df["robust_z_no_eog_regression"], width=0.4, color="0.8",
           label="EOG not regressed out (eye-sensitive)")
    ax.bar(x + 0.2, df["robust_z"], width=0.4, color="0.3", label="EOG regressed out (used)")
    for s in (-cfg.BADCH_Z_THRESH, cfg.BADCH_Z_THRESH):
        ax.axhline(s, color="r", ls="--", lw=1)
    ax.set_xticks(x, df["channel"])
    ax.set_ylabel("robust z across channels")
    ax.set_title(f"Bad-channel screen: robust z of log MAD ({cfg.BADCH_L_FREQ:g}-{cfg.BADCH_H_FREQ:g} Hz, average reference)")
    ax.tick_params(axis="x", rotation=90, labelsize=7)
    ax.legend(frameon=False, fontsize=8, ncol=2)
    return fig


def plot_excluded_ics(ica, labels_df, exclude) -> plt.Figure:
    """Topographies of the removed components, titled with ICLabel class / prob."""
    n = max(len(exclude), 1)
    fig, axes = plt.subplots(1, n, figsize=(2.2 * n, 2.6), squeeze=False)
    for ax, ic in zip(axes[0], exclude):
        ica.plot_components(picks=[ic], axes=ax, show=False, colorbar=False)
        r = labels_df.loc[labels_df["ic"] == ic].iloc[0]
        ax.set_title(f"IC{ic}\n{r['iclabel']} ({r['proba']:.2f})\n|r_EOG|={r['eog_r_max']:.2f}", fontsize=8)
    fig.suptitle("Removed ICA components", y=1.08)
    return fig


def plot_blink_before_after(raw_before, raw_after, tmax: float = 600.0, ax=None) -> plt.Figure:
    """Blink-locked average (1-15 Hz) before vs after ICA - should flatten.

    Blinks are detected on the EOG channel with a robust threshold (8 x MAD of
    the 1-10 Hz EOG) because MNE's default (peak-to-peak / 4) is dominated by
    single huge artefacts. Uses the first ``tmax`` seconds to keep it fast.
    With ``ax``, both are drawn into one axis (grey = before, red = after).
    """
    def prep(r):
        return r.copy().crop(0, tmax).filter(1.0, 15.0, picks=["eeg", "eog"], verbose="error")

    before, after = prep(raw_before), prep(raw_after)
    eog = before.copy().pick([cfg.EOG_CHANNELS[0]]).filter(1.0, 10.0, picks="eog", verbose="error").get_data()[0]
    mad = np.median(np.abs(eog - np.median(eog))) * 1.4826
    events = mne.preprocessing.find_eog_events(
        before, ch_name=cfg.EOG_CHANNELS[0], thresh=8 * mad, verbose="error"
    )
    if ax is not None:
        for r, color in ((before, "0.55"), (after, COL["att"])):
            ep = mne.Epochs(r, events, tmin=-0.5, tmax=0.5, baseline=(-0.5, -0.3), picks="eeg",
                            preload=True, verbose="error")
            avg = ep.average()
            ax.plot(avg.times, avg.data.T * 1e6, color=color, lw=0.4, alpha=0.7)
        ax.plot([], [], color="0.55", label=f"before ICA (n = {len(ep)} blinks)")
        ax.plot([], [], color=COL["att"], label="after ICA")
        ax.set(xlabel="time from blink peak (s)", ylabel="uV, all EEG ch. (1-15 Hz)")
        ax.legend(frameon=False, loc="upper right")
        return ax.figure
    fig, axes = plt.subplots(1, 2, figsize=(8, 2.8), sharey=True)
    for ax, (title, r) in zip(axes, (("before ICA", before), ("after ICA", after))):
        ep = mne.Epochs(r, events, tmin=-0.5, tmax=0.5, baseline=(-0.5, -0.3), picks="eeg",
                        preload=True, verbose="error")
        avg = ep.average()
        ax.plot(avg.times, avg.data.T * 1e6, color="k", lw=0.5, alpha=0.6)
        ax.set_title(f"{title} (n = {len(ep)} blinks)")
        ax.set_xlabel("time from blink peak (s)")
    axes[0].set_ylabel("uV, all EEG channels (1-15 Hz)")
    return fig


def plot_psd_before_after(raw_before, raw_after, tmax: float = 300.0, fmax: float = 100.0, ax=None) -> plt.Figure:
    """"Did our filter work?": EEG power spectra before (raw) and after preprocessing.

    One thin line per channel, the median over channels in bold; first ``tmax`` s.
    """
    fig = None
    if ax is None:
        fig, ax = plt.subplots(figsize=(5, 3))
    for (label, r), color in zip((("raw", raw_before), ("preprocessed", raw_after)), ("0.55", "#c0392b")):
        psd = r.compute_psd(fmax=fmax, tmax=tmax, picks="eeg", exclude="bads", verbose="error")
        db = 10 * np.log10(psd.get_data() * 1e12)  # uV^2 / Hz in dB
        ax.plot(psd.freqs, db.T, color=color, lw=0.3, alpha=0.3)
        ax.plot(psd.freqs, np.median(db, axis=0), color=color, lw=1.8, label=label)
    ax.axvline(cfg.ERP_H_FREQ, color="k", ls=":", lw=0.8)
    ax.text(cfg.ERP_H_FREQ, ax.get_ylim()[1], f" low-pass {cfg.ERP_H_FREQ:g} Hz", va="top",
            fontsize=plt.rcParams["legend.fontsize"])
    ax.set(xlabel="frequency (Hz)", ylabel="power (dB re 1 uV^2/Hz)", title="EEG spectra, first 5 min")
    ax.legend(frameon=False, loc="center right")
    return fig or ax.figure


# --------------------------------------------------------------------------- #
# ERP
# --------------------------------------------------------------------------- #
def plot_erp_pz(epochs, ch=cfg.PZ_CHANNEL, ax=None, p3=None) -> plt.Figure:
    """Name vs control ERP at the authors' Pz (E04), mean +- SEM over trials."""
    fig = None
    if ax is None:
        fig, ax = plt.subplots(figsize=(5, 3))
    t = epochs.times
    ax.axvspan(*cfg.P3_WINDOW, color=COL["name"], alpha=0.08, lw=0)
    for kind in ("name", "control"):
        x = epochs[kind].copy().pick([ch]).get_data()[:, 0] * 1e6
        m, se = x.mean(0), x.std(0, ddof=1) / np.sqrt(len(x))
        ax.plot(t, m, color=COL[kind], label=f"{kind} (n={len(x)})")
        ax.fill_between(t, m - se, m + se, color=COL[kind], alpha=0.25, lw=0)
    if p3 is not None:
        ax.axvline(p3["peak_lat_s"], color=COL["name"], ls=":", lw=1)
    ax.axhline(0, color="k", lw=0.5)
    ax.axvline(0, color="k", lw=0.5)
    ax.set_xlabel("time from word onset (s)")
    ax.set_ylabel(f"{ch} ('Pz') amplitude (uV)")
    ax.legend(frameon=False, fontsize=8)
    return fig or ax.figure


def plot_erp_butterfly(epochs, kind: str = "name", ax=None) -> plt.Figure:
    """Butterfly plot (all channels, spatial colours) with GFP: the "what's going on" plot."""
    ev = epochs[kind].average()
    fig = ev.plot(gfp=True, spatial_colors=True, time_unit="s", show=False, axes=ax,
                  titles=dict(eeg=f"{kind} ERP, butterfly"))
    if ax is None:
        fig.set_size_inches(6, 3)
    return fig


def plot_p3_topo(epochs, lat: float, axes=None) -> plt.Figure:
    """Topographies of name and control ERPs around the P3 latency (+-50 ms)."""
    fig = None
    if axes is None:
        fig, axes = plt.subplots(1, 2, figsize=(5, 2.5))
    ev = {k: epochs[k].average(picks="eeg") for k in ("name", "control")}
    vmax = max(np.abs(e.copy().crop(lat - 0.05, lat + 0.05).data).max() for e in ev.values()) * 1e6
    for ax, (k, e) in zip(axes, ev.items()):
        e.plot_topomap(times=[lat], average=0.1, axes=ax, show=False, colorbar=False, vlim=(-vmax, vmax), sensors=True)
        ax.set_title(f"{k} @ {lat * 1e3:.0f} ms", fontsize=9)
    return fig or axes[0].figure


def plot_cluster_result(t_obs, clusters, p_vals, times, info, alpha=0.05, ax=None) -> plt.Figure:
    """t-values name - control (time x channel) with significant clusters outlined."""
    compact = ax is not None
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 3.5))
    fig = ax.figure
    lim = np.abs(t_obs).max()
    im = ax.imshow(t_obs.T, aspect="auto", origin="lower", cmap="RdBu_r", vmin=-lim, vmax=lim,
                   extent=[times[0], times[-1], 0, t_obs.shape[1]])
    sig = np.zeros_like(t_obs, bool)
    for c, p in zip(clusters, p_vals):
        if p < alpha:
            sig |= c
    if sig.any():
        ax.contour(times, np.arange(t_obs.shape[1]) + 0.5, sig.T, levels=[0.5], colors="k", linewidths=1)
    if compact:
        ax.set_yticks([])
        ax.set_ylabel(f"{len(info.ch_names)} channels")
    else:
        ax.set_yticks(np.arange(len(info.ch_names)) + 0.5, info.ch_names, fontsize=5)
    ax.set_xlabel("time (s)")
    ax.set_title(f"Cluster test name > control, one-sided (min p = {min(p_vals, default=np.nan):.3f})")
    fig.colorbar(im, ax=ax, label="t (name - control)", fraction=0.06 if compact else 0.15, pad=0.02)
    return fig


# --------------------------------------------------------------------------- #
# Tracking
# --------------------------------------------------------------------------- #
def plot_xcorr_gfp(res, ax=None) -> plt.Figure:
    """Cross-correlation magnitude (GFP) vs lag with the permutation-null 95 % band."""
    fig = None
    if ax is None:
        fig, ax = plt.subplots(figsize=(5, 3))
    lags_ms = res["lags"] * 1e3
    lo, hi = np.percentile(res["null_gfp"]["att"], [2.5, 97.5], axis=0)
    ax.fill_between(lags_ms, lo, hi, color="0.85", lw=0, label="null 95 % (att.)")
    for k in ("att", "ign", "ctrl"):
        ax.plot(lags_ms, res["gfp"][k], color=COL[k], label=LABEL[k])
    for lag in (50, 156):
        ax.axvline(lag, color="k", ls=":", lw=0.8)
    ax.set_xlim(-150, 500)
    ax.set_ylim(top=ax.get_ylim()[1] * 1.3)  # headroom for the legend
    ax.set_xlabel("time lag (ms)")
    ax.set_ylabel("cross-corr. magnitude (GFP)")
    ax.legend(frameon=False, fontsize=7, ncol=2, loc="upper center", handlelength=1.4, columnspacing=0.8)
    return fig or ax.figure


def plot_name_locked(res, res_ctrl=None, ax=None) -> plt.Figure:
    """Cross-correlation magnitude (0-500 ms mean) per 5-s segment around the name.

    If ``res_ctrl`` is given, the same analysis locked to control words is
    drawn dashed (our control for acoustic / sentence-structure effects).
    """
    fig = None
    if ax is None:
        fig, ax = plt.subplots(figsize=(5, 3))
    for k in ("att", "ign"):
        ax.plot(res["centers"], res["all"][k], "o-", color=COL[k], label=f"{SHORT[k]} | name", ms=4)
        if res_ctrl is not None:
            ax.plot(res_ctrl["centers"], res_ctrl["all"][k], "s--", color=COL[k], alpha=0.5,
                    label=f"{SHORT[k]} | control (n={res_ctrl['n_events']})", ms=3, lw=1)
    ax.axvspan(0, cfg.NAME_CUT, color="0.8", lw=0)
    ax.axvline(-2.5, color="k", ls=":", lw=0.6)
    ax.axvline(cfg.NAME_CUT + 2.5, color="k", ls=":", lw=0.6)
    ax.set_ylim(top=ax.get_ylim()[1] * 1.3)  # headroom for the legend
    ax.set_xlabel("5-s segment centre relative to word onset (s)")
    ax.set_ylabel("cross-corr. magnitude (0-500 ms)")
    ax.legend(frameon=False, fontsize=7, ncol=2, loc="upper center", handlelength=1.4, columnspacing=0.8)
    return fig or ax.figure


def plot_trf(trf, ax=None) -> plt.Figure:
    """GFP of the joint-model TRF for both envelopes."""
    fig = None
    if ax is None:
        fig, ax = plt.subplots(figsize=(5, 3))
    t = trf["times"] * 1e3
    # curves: joint model; r: cross-validated prediction of a model with this envelope alone
    ax.plot(t, trf["gfp_att"], color=COL["att"], label=f"{LABEL['att']} (alone: r = {trf['r_att_only'].mean():.3f})")
    ax.plot(t, trf["gfp_ign"], color=COL["ign"], label=f"{LABEL['ign']} (alone: r = {trf['r_ign_only'].mean():.3f})")
    ax.set_xlabel("time lag (ms)")
    ax.set_ylabel("TRF GFP (a.u.)")
    ax.set_title(f"TRF, smoothness-regularised (lambda = {trf['alpha_rel']:.3g} x n, "
                 f"{trf['hf_power_pct']:.1f} % power > 20 Hz)", fontsize=8)
    ax.set_ylim(top=ax.get_ylim()[1] * 1.25)  # headroom for the legend
    ax.legend(frameon=False, fontsize=7, ncol=2, loc="upper center")
    return fig or ax.figure


SLIDE_RC = {
    "font.size": 6.5, "axes.titlesize": 7.5, "axes.labelsize": 6.5, "xtick.labelsize": 6,
    "ytick.labelsize": 6, "legend.fontsize": 5.5, "axes.linewidth": 0.6, "lines.linewidth": 1.0,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2, "ytick.major.size": 2,
    "axes.spines.top": False, "axes.spines.right": False,
}


class M3Slide:
    """3 x 3 results figure for the Milestone 3 slide, filled stage by stage.

    The figure is made at the size it has on the slide (inches), so fonts are
    readable without scaling. Rows: preprocessing, P3, tracking.
    """

    PANELS = dict(blinks=(0, 0), ica=(0, 1), psd=(0, 2), butterfly=(1, 0), erp=(1, 1), cluster=(1, 2),
                  xcorr=(2, 0), name_locked=(2, 1), trf=(2, 2))
    TITLES = dict(
        blinks="A  Raw vs. cleaned: blink-locked EEG",
        ica="B  ICA components",
        psd="C  Did our filter work? EEG spectra",
        butterfly="D  Butterfly: name ERP, all channels",
        erp="E  P3: name vs. control at E04 ('Pz')",
        cluster="F  Name > control: cluster test",
        xcorr="G  Envelope tracking, blocks 2-5",
        name_locked="H  Tracking around name vs. control",
        trf="I  Forward TRF, both envelopes",
    )

    def __init__(self, figsize=(8.85, 5.75)):
        with plt.rc_context(SLIDE_RC):
            self.fig = plt.figure(figsize=figsize)
        self.gs = self.fig.add_gridspec(3, 3, hspace=0.72, wspace=0.42, left=0.06, right=0.95,
                                        top=0.955, bottom=0.075)

    def _ax(self, key):
        r, c = self.PANELS[key]
        return self.fig.add_subplot(self.gs[r, c])

    def _finish(self, ax, key, title=None):
        ax.set_title("", loc="center")  # drop the stand-alone figure's titles
        ax.set_title("", loc="right")
        ax.set_title(title or self.TITLES[key], loc="left", fontweight="bold")
        leg = ax.get_legend()
        if leg is not None:
            for t in leg.get_texts():
                t.set_fontsize(SLIDE_RC["legend.fontsize"])

    def blinks(self, raw_before, raw_after):
        with plt.rc_context(SLIDE_RC):
            ax = self._ax("blinks")
            plot_blink_before_after(raw_before, raw_after, ax=ax)
            self._finish(ax, "blinks")

    def ica(self, ica, labels_df, exclude, vs_authors, n_max=5):
        """Top row: ICs we remove. Bottom row: ICs the authors removed and we keep."""
        authors_only = [(m["our_ic"], m["abs_r"]) for m in vs_authors["matches"] if not m["we_removed"]]
        with plt.rc_context(SLIDE_RC):
            outer = self.gs[self.PANELS["ica"]].subgridspec(2, 1, height_ratios=[0.2, 1], hspace=0)
            sub = outer[1].subgridspec(2, n_max, hspace=0.7, wspace=0.08)
            rows = ([(ic, None) for ic in exclude[:n_max]], authors_only[:n_max])
            for i, row in enumerate(rows):
                for j in range(n_max):
                    ax = self.fig.add_subplot(sub[i, j])
                    if j >= len(row):
                        ax.axis("off")
                        continue
                    ic, r_auth = row[j]
                    ica.plot_components(picks=[ic], axes=ax, show=False, colorbar=False, sensors=False)
                    lab = labels_df.loc[labels_df["ic"] == ic].iloc[0]
                    name = lab["iclabel"].replace("eye blink", "eye").replace("heart beat", "heart")
                    second = f"r = {r_auth:.2f}" if r_auth is not None else f"p = {lab['proba']:.2f}"
                    ax.set_title(f"IC{ic} {name}\n{second}", fontsize=5, pad=1,
                                 color=COL["att"] if r_auth is not None else "k")
            box = self.gs[self.PANELS["ica"]].get_position(self.fig)
            title = self.TITLES["ica"]
            if len(exclude) > n_max:
                title += f" ({len(exclude)} removed, first {n_max} shown)"
            self.fig.text(box.x0, box.y1 + 6 / 72 / self.fig.get_figheight(), title,
                          fontweight="bold", fontsize=SLIDE_RC["axes.titlesize"], va="bottom")
            if len(authors_only) < n_max:
                slot = sub[1, len(authors_only)].get_position(self.fig)
                self.fig.text(slot.x0 + 0.01, slot.y0 + slot.height / 2,
                              "top: removed by us\nbottom (red): removed by the\nauthors, kept by us\n(r = match to their IC)",
                              fontsize=5.5, va="center", color="0.2")

    def psd(self, raw_before, raw_after):
        with plt.rc_context(SLIDE_RC):
            ax = self._ax("psd")
            plot_psd_before_after(raw_before, raw_after, ax=ax)
            ax.set_ylabel("power (dB, uV^2/Hz)")
            self._finish(ax, "psd")

    def butterfly(self, epochs, kind="name"):
        with plt.rc_context(SLIDE_RC):
            ax = self._ax("butterfly")
            plot_erp_butterfly(epochs, kind, ax=ax)
            ax.set_xlabel("time from word onset (s)")
            for t in list(ax.texts):
                if "ave" in t.get_text():
                    t.remove()  # N_ave is in the title's row; n = 40 is in panel E
                else:
                    t.set_fontsize(5.5)
            self._finish(ax, "butterfly")

    def erp(self, epochs, p3):
        with plt.rc_context(SLIDE_RC):
            ax = self._ax("erp")
            plot_erp_pz(epochs, ax=ax, p3=p3)
            ax.set_ylabel("E04 amplitude (uV)")
            ax.set_ylim(top=ax.get_ylim()[1] * 1.35)  # room for the topography and legend
            ax.legend(frameon=False, loc="upper right")
            ax_in = ax.inset_axes([0.0, 0.62, 0.3, 0.38])
            ev = epochs["name"].average(picks="eeg")
            ev.plot_topomap(times=[p3["peak_lat_s"]], average=0.1, axes=ax_in, show=False,
                            colorbar=False, sensors=False)
            ax_in.set_title(f"name, {p3['peak_lat_s'] * 1e3:.0f} ms", fontsize=5.5, pad=1)
            self._finish(ax, "erp")

    def cluster(self, t_obs, clusters, p_vals, times, info):
        with plt.rc_context(SLIDE_RC):
            ax = self._ax("cluster")
            plot_cluster_result(t_obs, clusters, p_vals, times, info, ax=ax)
            self._finish(ax, "cluster", f"F  Name > control: cluster p = {min(p_vals, default=np.nan):.3f}")

    def xcorr(self, res):
        with plt.rc_context(SLIDE_RC):
            ax = self._ax("xcorr")
            plot_xcorr_gfp(res, ax=ax)
            ax.set_ylabel("cross-corr. (GFP)")
            self._finish(ax, "xcorr")

    def name_locked(self, res, res_ctrl):
        with plt.rc_context(SLIDE_RC):
            ax = self._ax("name_locked")
            plot_name_locked(res, res_ctrl, ax=ax)
            ax.set_ylim(top=ax.get_ylim()[1] * 1.12)  # keep the peak below the legend
            y_max = max(np.nanmax(line.get_ydata()) for line in ax.get_lines() if len(line.get_ydata()) > 2)
            lo = ax.get_ylim()[0]
            ax.set_yticks([t for t in ax.get_yticks() if lo <= t <= 1.1 * y_max])  # no tick under the legend
            ax.set_xlabel("5-s segment centre rel. to word onset (s)")
            ax.set_ylabel("cross-corr. 0-500 ms")
            self._finish(ax, "name_locked")

    def trf(self, trf):
        with plt.rc_context(SLIDE_RC):
            ax = self._ax("trf")
            plot_trf(trf, ax=ax)
            ax.legend(frameon=False, loc="upper left")
            self._finish(ax, "trf")
            ax.set_xlabel(f"time lag (ms); lambda = {trf['alpha_rel']:.3g} x n, {trf['hf_power_pct']:.1f} % power > 20 Hz")

    def save(self, subject: str, name: str = "m3_slide_results", dpi: int = 250) -> str:
        """Saved at its exact size (no tight bbox), so it can be placed 1:1 on the slide."""
        out = cfg.FIG_ROOT / f"sub-{subject}"
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"{name}.png"
        self.fig.savefig(path, dpi=dpi)
        return str(path)


def plot_m3_summary(subject, epochs, p3, xres, nres, nres_ctrl) -> plt.Figure:
    """One-row figure for the Milestone 3 slide: ERP + topography, xcorr, name-locked."""
    fig = plt.figure(figsize=(16, 3.8))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.25, 0.45, 1.2, 1.4], wspace=0.4)
    ax_erp, ax_topo = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    ax_xc, ax_nl = fig.add_subplot(gs[2]), fig.add_subplot(gs[3])
    plot_erp_pz(epochs, ax=ax_erp, p3=p3)
    ax_erp.set_title("A  P3 to own name (E04 = 'Pz')", loc="left", fontsize=10)
    ev = epochs["name"].average(picks="eeg")
    ev.plot_topomap(times=[p3["peak_lat_s"]], average=0.1, axes=ax_topo, show=False, colorbar=False, sensors=True)
    ax_topo.set_title(f"name, {p3['peak_lat_s'] * 1e3:.0f} ms", fontsize=9)
    plot_xcorr_gfp(xres, ax=ax_xc)
    ax_xc.set_title("B  Envelope tracking, blocks 2-5", loc="left", fontsize=10)
    plot_name_locked(nres, nres_ctrl, ax=ax_nl)
    ax_nl.set_title("C  Tracking around name vs control word", loc="left", fontsize=10)
    fig.suptitle(f"sub-{subject}: first single-subject results", x=0.01, ha="left", y=1.05, fontsize=12)
    return fig
