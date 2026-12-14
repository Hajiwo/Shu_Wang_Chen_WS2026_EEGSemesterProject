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
    ax.legend(frameon=False, loc="lower left")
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
    "font.size": 7.5, "axes.titlesize": 8.5, "axes.labelsize": 7.5, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "legend.fontsize": 6.5, "axes.linewidth": 0.6, "lines.linewidth": 1.1,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.spines.top": False, "axes.spines.right": False,
}


class M3Slide:
    """One results figure of the Milestone 3 slides, filled stage by stage.

    Drawn a little smaller than it is shown (the slide enlarges it by about
    1.1-1.2x, so the 7.5 pt fonts end up at 8-9 pt). Layout 'overview' (the
    results slide, panels A-G): raw vs. cleaned, spectra, butterfly, ICA
    components, P3, name-locked tracking, TRF. A call for a panel that is not
    in the layout does nothing; the cluster test and the overall cross-
    correlation are reported in the slide text and in their own figures.
    """

    LAYOUTS = {
        "overview": dict(figsize=(8.0, 5.45), margins=dict(left=0.08, right=0.965, top=0.955, bottom=0.075),
                         grid=(3, 3), height_ratios=(1, 0.75, 1), hspace=0.5, wspace=0.45,
                         panels=dict(blinks=(0, 0), psd=(0, 1), butterfly=(0, 2), ica=(1, slice(None)),
                                     erp=(2, 0), name_locked=(2, 1), trf=(2, 2))),
    }
    TITLES = dict(
        blinks="A  Raw vs. cleaned: blink-locked EEG",
        psd="B  Did our filter work? Spectra",
        butterfly="C  Butterfly: name ERP",
        ica="D  ICA components",
        erp="E  P3: name vs. control at E04 ('Pz')",
        name_locked="F  Tracking around name vs. control",
        trf="G  TRF, both envelopes",
        cluster="Cluster test",
        xcorr="Envelope tracking, blocks 2-5",
    )

    def __init__(self, layout: str, figsize=None):
        lay = self.LAYOUTS[layout]
        figsize = figsize or lay["figsize"]
        self.name = f"m3_slide_{layout}"
        self.panels = lay["panels"]
        with plt.rc_context(SLIDE_RC):
            self.fig = plt.figure(figsize=figsize)
        self.gs = self.fig.add_gridspec(*lay["grid"], height_ratios=lay["height_ratios"], hspace=lay["hspace"],
                                        wspace=lay["wspace"], **lay["margins"])

    def _ax(self, key):
        return self.fig.add_subplot(self.gs[self.panels[key]])

    def _finish(self, ax, key, title=None):
        ax.set_title("", loc="center")  # drop the stand-alone figure's titles
        ax.set_title("", loc="right")
        ax.set_title(title or self.TITLES[key], loc="left", fontweight="bold")
        leg = ax.get_legend()
        if leg is not None:
            for t in leg.get_texts():
                t.set_fontsize(SLIDE_RC["legend.fontsize"])

    def blinks(self, raw_before, raw_after):
        if "blinks" not in self.panels:
            return
        with plt.rc_context(SLIDE_RC):
            ax = self._ax("blinks")
            plot_blink_before_after(raw_before, raw_after, ax=ax)
            self._finish(ax, "blinks")

    def ica(self, ica, labels_df, exclude, vs_authors):
        """One row of topographies: ICs we remove, then (red) ICs the authors removed and we keep."""
        if "ica" not in self.panels:
            return
        authors_only = [(m["our_ic"], m["abs_r"]) for m in vs_authors["matches"] if not m["we_removed"]]
        slots = [(ic, None) for ic in exclude] + ([None] if authors_only else []) + authors_only
        figh = self.fig.get_figheight()
        with plt.rc_context(SLIDE_RC):
            cell = self.gs[self.panels["ica"]]
            outer = cell.subgridspec(2, 1, height_ratios=[0.6, 1], hspace=0)
            sub = outer[1].subgridspec(1, max(len(slots), 1), wspace=0.2)
            for j, item in enumerate(slots):
                ax = self.fig.add_subplot(sub[0, j])
                if item is None:
                    ax.axis("off")
                    continue
                ic, r_auth = item
                ica.plot_components(picks=[ic], axes=ax, show=False, colorbar=False, sensors=False)
                lab = labels_df.loc[labels_df["ic"] == ic].iloc[0]
                name = lab["iclabel"].replace("eye blink", "eye").replace("heart beat", "heart").replace("muscle artifact", "muscle")
                second = f"r = {r_auth:.2f}" if r_auth is not None else f"p = {lab['proba']:.2f}"
                ax.set_title(f"IC{ic} {name}\n{second}", fontsize=6.5, pad=1,
                             color=COL["att"] if r_auth is not None else "k")
            box = cell.get_position(self.fig)
            top = sub[0, 0].get_position(self.fig).y1 + 0.27 / figh  # above the IC titles
            self.fig.text(box.x0, top + 0.14 / figh, self.TITLES["ica"], fontweight="bold",
                          fontsize=SLIDE_RC["axes.titlesize"], va="bottom")
            self.fig.text(sub[0, 0].get_position(self.fig).x0, top,
                          "removed by us (ICLabel eye / heart p ≥ 0.5, or |r_EOG| > 0.5)", fontsize=6.5, va="bottom")
            if authors_only:
                self.fig.text(sub[0, len(exclude) + 1].get_position(self.fig).x0, top,
                              "removed by the authors,\nkept by us (r = match)",
                              fontsize=6.5, va="bottom", color=COL["att"])

    def psd(self, raw_before, raw_after):
        if "psd" not in self.panels:
            return
        with plt.rc_context(SLIDE_RC):
            ax = self._ax("psd")
            plot_psd_before_after(raw_before, raw_after, ax=ax)
            ax.set_ylabel("power (dB, uV^2/Hz)")
            old = ax.get_legend()  # between the grey and the red line, clear of the 40-50 Hz drop
            ax.legend(old.legend_handles, [t.get_text() for t in old.get_texts()], loc="center right",
                      bbox_to_anchor=(1, 0.3), frameon=False)
            self._finish(ax, "psd")

    def butterfly(self, epochs, kind="name"):
        if "butterfly" not in self.panels:
            return
        with plt.rc_context(SLIDE_RC):
            ax = self._ax("butterfly")
            plot_erp_butterfly(epochs, kind, ax=ax)
            ax.set_xlabel("time from word onset (s)")
            for t in list(ax.texts):
                if "ave" in t.get_text():
                    t.remove()  # N_ave is in the title's row; n = 40 is in panel E
                else:
                    t.set_fontsize(SLIDE_RC["legend.fontsize"])
            self._finish(ax, "butterfly")

    def erp(self, epochs, p3):
        if "erp" not in self.panels:
            return
        with plt.rc_context(SLIDE_RC):
            ax = self._ax("erp")
            plot_erp_pz(epochs, ax=ax, p3=p3)
            ax.set_ylabel("E04 amplitude (uV)")
            ax.set_ylim(top=ax.get_ylim()[1] * 1.35)  # room for the topography and legend
            ax.legend(frameon=False, loc="upper right")
            ax_in = ax.inset_axes([0.08, 0.54, 0.28, 0.36])  # its label stays below the title
            ev = epochs["name"].average(picks="eeg")
            ev.plot_topomap(times=[p3["peak_lat_s"]], average=0.1, axes=ax_in, show=False,
                            colorbar=False, sensors=False)
            ax_in.set_title(f"name, {p3['peak_lat_s'] * 1e3:.0f} ms", fontsize=SLIDE_RC["legend.fontsize"], pad=1)
            self._finish(ax, "erp")

    def cluster(self, t_obs, clusters, p_vals, times, info):
        if "cluster" not in self.panels:
            return
        with plt.rc_context(SLIDE_RC):
            ax = self._ax("cluster")
            plot_cluster_result(t_obs, clusters, p_vals, times, info, ax=ax)
            self._finish(ax, "cluster", f"{self.TITLES['cluster']}: p = {min(p_vals, default=np.nan):.3f}")

    def xcorr(self, res):
        if "xcorr" not in self.panels:
            return
        with plt.rc_context(SLIDE_RC):
            ax = self._ax("xcorr")
            plot_xcorr_gfp(res, ax=ax)
            ax.set_ylabel("cross-corr. (GFP)")
            self._finish(ax, "xcorr")
            old = ax.get_legend()  # redrawn with a frame that reaches the top of the axes
            leg = ax.legend(old.legend_handles, [t.get_text() for t in old.get_texts()], ncol=2, loc="upper center",
                            handlelength=1.4, columnspacing=0.8, borderaxespad=0)
            leg.get_frame().set(facecolor="white", edgecolor="none", alpha=0.9)  # over the dotted lines

    def name_locked(self, res, res_ctrl):
        if "name_locked" not in self.panels:
            return
        with plt.rc_context(SLIDE_RC):
            ax = self._ax("name_locked")
            plot_name_locked(res, res_ctrl, ax=ax)
            ax.set_ylim(top=ax.get_ylim()[1] * 1.12)  # keep the peak below the legend
            y_max = max(np.nanmax(line.get_ydata()) for line in ax.get_lines() if len(line.get_ydata()) > 2)
            lo = ax.get_ylim()[0]
            ax.set_yticks([t for t in ax.get_yticks() if lo <= t <= 1.1 * y_max])  # no tick under the legend
            ax.set_xlabel("5-s segment centre rel. to word onset (s)")
            ax.set_ylabel("cross-corr. 0-500 ms")
            handles, labels = ax.get_legend_handles_labels()
            labels = [lb.replace("attended", "att.").replace("ignored", "ign.") for lb in labels]
            leg = ax.legend(handles, labels, ncol=2, loc="upper center", handlelength=1.2, columnspacing=0.6,
                            borderaxespad=0)
            leg.get_frame().set(facecolor="white", edgecolor="none", alpha=0.9)  # over the dotted lines
            self._finish(ax, "name_locked")

    def trf(self, trf):
        if "trf" not in self.panels:
            return
        with plt.rc_context(SLIDE_RC):
            ax = self._ax("trf")
            plot_trf(trf, ax=ax)
            ax.set_ylim(top=ax.get_ylim()[1] * 1.08)  # room for the legend title
            ax.legend(frameon=False, loc="upper left", alignment="left",
                      title=f"lambda = {trf['alpha_rel']:.3g} x n, {trf['hf_power_pct']:.1f} % power > 20 Hz",
                      title_fontsize=SLIDE_RC["legend.fontsize"])
            self._finish(ax, "trf")

    def save(self, subject: str, dpi: int = 250) -> str:
        """Saved at its exact size (no tight bbox), so its aspect ratio is known when placed on the slide."""
        out = cfg.FIG_ROOT / f"sub-{subject}"
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"{self.name}.png"
        self.fig.savefig(path, dpi=dpi)
        return str(path)


class SlideSet:
    """Sends each panel call to every slide figure; a figure without that panel ignores it."""

    def __init__(self, *slides: M3Slide):
        self.slides = slides

    def __getattr__(self, name):
        def call(*args, **kwargs):
            for s in self.slides:
                getattr(s, name)(*args, **kwargs)
        return call

    def save(self, subject: str) -> list[str]:
        return [s.save(subject) for s in self.slides]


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


# --------------------------------------------------------------------------- #
# Group figures
# --------------------------------------------------------------------------- #
def save_group(fig: plt.Figure, name: str) -> str:
    """Save to results/figures/group/<name>.png and return the path."""
    out = cfg.FIG_ROOT / "group"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    return str(path)


def _mean_se(ax, x, y, color, label, **kw):
    m, se = y.mean(0), y.std(0, ddof=1) / np.sqrt(len(y))
    ax.plot(x, m, color=color, label=label, **kw)
    ax.fill_between(x, m - se, m + se, color=color, alpha=0.2, lw=0)


def plot_group_erp(g) -> plt.Figure:
    """Fig. 3 of the paper: grand-average smoothed Pz ERP (mean +- SE) and P3 topography."""
    from .group import grand_p3_latency, smoothed_pz

    fig = plt.figure(figsize=(9, 3.2))
    ax = fig.add_axes([0.07, 0.15, 0.6, 0.75])
    for k in ("name", "control"):
        x, t = smoothed_pz(g["evokeds"][k])
        _mean_se(ax, t, x, COL[k], f"{k} (n = {len(x)})")
    lat = grand_p3_latency(g["evokeds"]["name"])
    ax.axvspan(*cfg.P3_WINDOW, color="0.92", zorder=0)
    ax.axvline(lat, ls=":", color=COL["name"])
    ax.axvline(0.76, ls="--", color="k", lw=0.8, label="paper: 760 ms")
    ax.axhline(0, color="k", lw=0.5)
    ax.set(xlabel="time from word onset (s)", ylabel="E04 ('Pz') (uV), 100-ms smoothed",
           title=f"Grand average, P3 peak {lat * 1000:.0f} ms")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ga = mne.grand_average(g["evokeds"]["name"])
    tax = fig.add_axes([0.72, 0.15, 0.25, 0.7])
    mne.viz.plot_topomap(ga.copy().crop(lat - 0.05, lat + 0.05).data.mean(1) * 1e6, ga.info, axes=tax, show=False)
    tax.set_title(f"name, {lat * 1000:.0f} +- 50 ms", fontsize=9)
    return fig


def plot_group_xcorr(g) -> plt.Figure:
    """Fig. 4A of the paper: cross-correlation magnitude (GFP) over lags, mean +- SE."""
    A = g["arrays"]
    lags = A["xc_lags"][0] * 1000
    fig, ax = plt.subplots(figsize=(6, 3.2))
    for k in ("att", "ign", "ctrl"):
        _mean_se(ax, lags, A[f"xc_gfp_{k}"], COL[k], LABEL[k])
    for ms in (50, 156):
        ax.axvline(ms, ls="--", color="k", lw=0.7)
    ax.text(156, ax.get_ylim()[1], " paper peaks 50 / 156 ms", fontsize=7, va="top")
    ax.set(xlim=(-200, 600), xlabel="time lag (ms)", ylabel="cross-corr. magnitude (GFP)",
           title=f"Envelope tracking, blocks 2-5 (n = {len(A['xc_gfp_att'])})")
    ax.legend(frameon=False, fontsize=8)
    return fig


def plot_group_name_locked(g) -> plt.Figure:
    """Fig. 5 of the paper (+ our control-word version): mean +- SE per 5-s segment."""
    A = g["arrays"]
    c = A["nl_centers"][0]
    fig, ax = plt.subplots(figsize=(7, 3.4))
    for s in ("att", "ign"):
        y = A[f"nl_name_all_{s}"]
        ax.errorbar(c, y.mean(0), y.std(0, ddof=1) / np.sqrt(len(y)), fmt="o-", color=COL[s],
                    label=f"{SHORT[s]} | name", ms=4, capsize=2)
        if f"nl_namem_all_{s}" in A:  # names subsampled to the control-word count
            y = A[f"nl_namem_all_{s}"]
            ax.plot(c, y.mean(0), ":", color=COL[s], lw=1.2, label=f"{SHORT[s]} | name, n matched")
        y = A[f"nl_control_all_{s}"]
        ax.errorbar(c + 0.6, y.mean(0), y.std(0, ddof=1) / np.sqrt(len(y)), fmt="s--", color=COL[s],
                    alpha=0.5, label=f"{SHORT[s]} | control word", ms=3, capsize=2, lw=1)
    ax.axvspan(0, cfg.NAME_CUT, color="0.85")
    ax.set(xlabel="5-s segment centre relative to word onset (s)", ylabel="cross-corr. magnitude (0-500 ms)",
           title=f"Tracking around the name (n = {len(A['nl_name_all_att'])})")
    ax.legend(frameon=False, fontsize=7, ncol=2)
    return fig


def plot_group_correlations(g) -> plt.Figure:
    """H2 and H6: P3 amplitude vs detections and vs the tracking change."""
    from .group import pearson, spearman

    df = g["df"].copy()
    df["det_pct"] = 100 * df["det_mean"] / cfg.N_NAMES_PER_BLOCK  # as in the paper's Fig. 3B
    # same tests as the replication table: H2 one-sided Spearman, H6 two-sided Pearson
    pairs = [
        ("det_pct", "p3_amp_name", "detected names (%, mean omni/beam)", "P3 amplitude (uV)", spearman, "rho", "right"),
        ("name_all_att_delta", "p3_amp_name", "delta attended", "P3 amplitude (uV)", pearson, "r", "both"),
        ("name_all_ign_delta", "p3_amp_name", "delta ignored", "P3 amplitude (uV)", pearson, "r", "both"),
        ("name_all_att_delta", "name_all_ign_delta", "delta attended", "delta ignored", pearson, "r", "both"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3))
    for ax, (x, y, xl, yl, fun, sym, tail) in zip(axes, pairs):
        ax.scatter(df[x], df[y], s=14, color="#34495e")
        t = fun(df[x], df[y], tail)
        b = np.polyfit(df[x], df[y], 1)
        xx = np.linspace(df[x].min(), df[x].max(), 2)
        ax.plot(xx, np.polyval(b, xx), color="0.5", lw=1)
        side = "one-sided" if tail != "both" else "two-sided"
        ax.set(xlabel=xl, ylabel=yl, title=f"{sym} = {t['r']:.2f}, p = {t['p']:.3f} ({side})")
    fig.tight_layout()
    return fig
