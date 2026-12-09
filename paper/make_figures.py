"""Draw the paper's figures from paper/results (run run_experiments.py first).

    python paper/make_figures.py

Writes PNG (300 dpi) and PDF files to paper/figures.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "paper" / "results"
FIGURES = ROOT / "paper" / "figures"
TRACES = ["SDSC-SP2", "CTC-SP2", "HPC2N", "SDSC-BLUE"]
ALPHA = 0.05

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
# Calibrators (validated all-pairs for colour-vision deficiencies), with line styles as a second cue.
CAL_STYLE = {
    "tracker": dict(color="#257de0", ls="-", lw=1.6, label="quantile tracker"),
    "rolling": dict(color="#f47230", ls="--", lw=1.4, label="rolling conformal"),
    "static": dict(color="#00b894", ls=":", lw=1.6, label="static (split) conformal"),
}
MODE_STYLE = {
    "advisory": dict(color="#008a17", marker="s", ls="-", label="advisory: limits only guide backfilling"),
    "enforce-tail": dict(color="#6a4ce2", marker="o", ls="-", label="enforced: killed jobs resubmitted at queue tail"),
    "enforce-original": dict(color="#6a4ce2", marker="o", ls="--", mfc="white", label="enforced: killed jobs keep their queue position"),
}

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK2,
        "axes.titlesize": 9,
        "axes.titleweight": "bold",
        "axes.titlecolor": INK,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "legend.frameon": False,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    }
)


def save(fig, name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES / f"{name}.{ext}")
    plt.close(fig)
    print("wrote", FIGURES / f"{name}.png")


# ----------------------------------------------------------------------------- Figure 1
def figure_architecture() -> None:
    fig, ax = plt.subplots(figsize=(7.2, 3.5))
    ax.set_axis_off()
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 52)

    def box(x, y, w, h, accent=False):
        face = "#e9f2fc" if accent else "#f5f5f5"
        edge = "#257de0" if accent else AXIS
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.0", fc=face, ec=edge, lw=1.0))

    def label(x, y, title, body):
        ax.text(x, y, title, ha="center", va="top", fontsize=7.4, fontweight="bold", color=INK)
        ax.text(x, y - 3.6, body, ha="center", va="top", fontsize=6.5, color=INK2, linespacing=1.4)

    def arrow(p0, p1, color=INK2, ls="-"):
        ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=9, lw=0.9, color=color, ls=ls, shrinkA=0, shrinkB=0))

    # pipeline: one decision per submitted job
    box(1, 2, 20, 47)
    label(11, 46.8, "Traces", "SWF, Slurm sacct, CSV\n\nregistry of 6 public\nlogs, SHA-256\nverified on download\n\ncleaning report:\ndropped and\nclipped records")
    box(27, 30, 23, 19)
    label(38.5, 46.8, "History & predictors", "features from finished\njobs only (no leakage)\nrequest, last-2,\nuser ratio, online GBM")
    box(54, 30, 22, 19, accent=True)
    label(65, 46.8, "Calibrators", "fixed factor, split and\nrolling conformal,\ndelayed ACI, quantile\ntracker (global, per user)")
    box(80, 30, 19, 19)
    label(89.5, 46.8, "Walltime limit", "min(request,\nmax(60 s, ŷ·exp(q)))\n\nSlurm --time format")
    arrow((50.5, 39.5), (53.5, 39.5))
    ax.text(52, 40.3, "ŷ", ha="center", va="bottom", fontsize=7, color=INK2)
    arrow((76.5, 39.5), (79.5, 39.5))
    ax.text(78, 40.3, "q", ha="center", va="bottom", fontsize=7, color=INK2)

    # drivers: run the pipeline in event time
    box(28, 2, 71, 17)
    ax.text(29.2, 18.4, "event-time drivers", ha="left", va="top", fontsize=6.3, color=INK2, style="italic")
    for x in (51.6, 75.6):
        ax.plot([x, x], [3.2, 15.2], color=AXIS, lw=0.6)
    label(39.8, 15.4, "Open-loop replay", "shadow mode; kill rate\noverall, per window and\nper user; Prop. 1 bound")
    label(63.6, 15.4, "Closed-loop simulator", "FCFS + EASY backfilling;\nenforced or advisory limits;\nkills, resubmission, waits")
    label(87.4, 15.4, "Advisor (CLI)", "replays a site's sacct\nhistory, then advises\n--time for a new job")

    arrow((21.5, 10.5), (27.5, 10.5))
    ax.text(24.5, 11.2, "jobs", ha="center", va="bottom", fontsize=6.5, color=INK2)
    arrow((36, 19.6), (36, 29.4))
    ax.text(35.2, 24.5, "submission;\nruntime at end", ha="right", va="center", fontsize=6.3, color=INK2)
    arrow((89.5, 29.4), (89.5, 19.6))
    ax.text(90.3, 24.5, "limit", ha="left", va="center", fontsize=6.3, color=INK2)
    arrow((62, 19.6), (62, 29.4), color="#257de0", ls="--")
    ax.text(62.8, 24.5, "outcome: killed or not,\nknown at end or at limit", ha="left", va="center", fontsize=6.3, color="#1b64be")
    save(fig, "fig1_architecture")


# ----------------------------------------------------------------------------- Figure 2
def figure_cumulative() -> None:
    """Running kill rate since the start of each trace: what Proposition 1 controls."""
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.4), sharey=True)
    for ax, name in zip(axes.flat, TRACES):
        df = pd.read_csv(RESULTS / f"rolling_{name}.csv")
        ends = []
        for cal in ["static", "rolling", "tracker"]:
            st = CAL_STYLE[cal]
            ax.plot(df["days"], 100 * df[f"cum_{cal}"], color=st["color"], ls=st["ls"], lw=st["lw"], label=st["label"])
            ends.append(100 * df[f"cum_{cal}"].iloc[-1])
        # final values, nudged apart so that close labels stay readable
        order = np.argsort(ends)
        ys, prev = {}, -np.inf
        for i in order:
            ys[i] = max(ends[i], prev + 0.55)
            prev = ys[i]
        for i, v in enumerate(ends):
            ax.annotate(f"{v:.1f}", (df["days"].iloc[-1], ys[i]), xytext=(3, 0), textcoords="offset points", va="center", fontsize=6.8, color=INK2, annotation_clip=False)
        ax.axhline(100 * ALPHA, color=INK, lw=0.8, ls=(0, (1, 2)))
        ax.set_title(name, loc="left")
        ax.set_xlim(0, df["days"].max())
        ax.set_ylim(0, 10)
    for ax in axes[1]:
        ax.set_xlabel("days since the start of the trace")
    for ax in axes[:, 0]:
        ax.set_ylabel("kill rate since the start (%)")
    ax0 = axes[0, 0]
    ax0.text(0.55, 100 * ALPHA - 0.35, "target 5%", transform=ax0.get_yaxis_transform(), fontsize=7, color=INK, va="top", ha="center")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=(0, 0, 0.98, 0.95))
    save(fig, "fig2_cumulative_kill_rate")


# ----------------------------------------------------------------------------- Figure 3
def figure_closed_loop() -> None:
    df = pd.read_csv(RESULTS / "closedloop.csv")
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.8))
    for ax, name in zip(axes.flat, TRACES):
        d = df[df["trace"] == name]
        base = d[d["label"] == "request"].iloc[0]

        def change(rows, col="mean_bsld"):
            return 100 * (rows[col].to_numpy() / base[col] - 1)

        adv = d[(d["label"] == "tracker") & (d["mode"] == "advisory")].sort_values("alpha")
        enf = d[(d["label"] == "tracker") & (d["mode"] == "enforce") & (d["requeue"] == "tail")].sort_values("alpha")
        for rows, key in [(adv, "advisory"), (enf, "enforce-tail")]:
            st = {k: v for k, v in MODE_STYLE[key].items() if k != "label"}
            ax.plot(rows["alpha"] * 100, change(rows), **st, ms=4.5, lw=1.4)
        raw = d[d["label"] == "uncalibrated"]
        ax.axhline(change(raw)[0], color="#008a17", lw=0.9, ls=(0, (1, 2)))
        ax.axhline(0, color=INK, lw=0.8)
        ax.set_xscale("log")
        ax.set_xticks([0.5, 1, 2, 5, 10, 20, 50])
        ax.set_xticklabels(["0.5", "1", "2", "5", "10", "20", "50"])
        ax.minorticks_off()
        ax.set_title(name, loc="left")
    for ax in axes[1]:
        ax.set_xlabel("target kill rate α (%)")
    for ax in axes[:, 0]:
        ax.set_ylabel("mean bounded slowdown,\nchange vs. requests (%)")
    handles = [
        plt.Line2D([], [], **{k: v for k, v in MODE_STYLE[key].items() if k != "label"}, ms=4.5, lw=1.4, label=text)
        for key, text in [("enforce-tail", "tracker limits enforced (kills, resubmission)"), ("advisory", "tracker limits used only as backfilling estimates")]
    ]
    handles.append(plt.Line2D([], [], color="#008a17", lw=0.9, ls=(0, (1, 2)), label="uncalibrated last-2 prediction as estimate"))
    fig.legend(handles=handles, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.06), fontsize=7.6)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save(fig, "fig3_closed_loop")


if __name__ == "__main__":
    figure_architecture()
    if (RESULTS / "rolling_SDSC-SP2.csv").exists():
        figure_cumulative()
    if (RESULTS / "closedloop.csv").exists():
        figure_closed_loop()
