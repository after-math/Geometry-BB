from common import *
import matplotlib.pyplot as plt
import scienceplots
import matplotlib

plt.style.use(['science','no-latex','grid',])
COLORS = dict(
    zip(
        METHODS,
        ["#16856B", "#4477AA", "#8866BB", "#CC6677", "#DDAA33", "#777777", "#4D9BB5"],
    )
)
LINES = dict(zip(METHODS, ["-", "--", "-.", "--", ":", "--", "-."]))
MARKERS = dict(zip(METHODS, ["o", "s", "D", "^", "v", "x", "p"]))
SCORERS = ["A00", "A01", "A03"]
SCORE_COLORS = {"A00": "#A5A5A5", "A01": "#DDAA55", "A03": "#16856B"}
SCORE_NAMES = {"A00": "Logit", "A01": "Current distance", "A03": "Source-anchored"}
SHORT = {
    "D00": "MNIST",
    "D01": "C10 Std.",
    "D02": "C10 Rob.",
    "D03": "IN Std.",
    "D04": "IN Rob.",
    "G-D00": "C100-MNet",
}
matplotlib.rcParams.update(
    {
        "font.family": "STIXGeneral",
        "font.serif": ["STIXGeneral", "DejaVu Serif"],
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "mathtext.fontset": "stix",
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 9,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
        "grid.color": "#C6C6C6",
        "grid.alpha": 0.3,
        "grid.linewidth": 0.45,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "xtick.top": False,
        "ytick.right": False,
    }
)


def load(name):
    return pd.read_csv(ROOT / "data" / name, low_memory=False)


def save(fig, name):
    p = ROOT / "outputs" / name
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(p) + ".pdf", bbox_inches="tight", pad_inches=0.035)
    fig.savefig(str(p) + ".svg", bbox_inches="tight", pad_inches=0.035)
    fig.savefig(str(p) + ".png", dpi=600, bbox_inches="tight", pad_inches=0.035)
    plt.close(fig)


def line(ax, x, y, m, step=False, label=None, markers=True):
    kw = dict(
        color=COLORS[m],
        ls=LINES[m],
        lw=1.9 if m == "M00" else 1.1,
        label=NAMES[m] if label is None else label,
        zorder=5 if m == "M00" else 3,
    )
    if markers:
        kw.update(marker=MARKERS[m], ms=3, markevery=max(1, len(x) // 8) if step else 1)
    if step:
        ax.step(x, y, where="post", **kw)
    else:
        ax.plot(x, y, **kw)


def legend(fig, ax, ncol=4, y=1.01):
    h, l = ax.get_legend_handles_labels()
    fig.legend(
        h,
        l,
        loc="upper center",
        bbox_to_anchor=(0.5, y),
        ncol=ncol,
        frameon=False,
        columnspacing=1.05,
        handlelength=2.3,
    )
