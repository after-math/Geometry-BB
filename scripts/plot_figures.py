"""CSV-driven vector figures; complete observations remain in the data files."""

from plot_style import *
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch


def budget_panel(ax, d, model, label, zoom=True):
    for m in METHODS:
        g = d[
            d.model.eq(model) & d.method_id.eq(m) & d.source_budget.eq(200)
        ].sort_values("node_budget")
        ax.fill_between(
            g.node_budget,
            g.CI_low,
            g.CI_high,
            color=COLORS[m],
            alpha=0.1,
            lw=0,
            zorder=1,
        )
        line(ax, g.node_budget, g.failure_aware_S, m)
        p = d[d.model.eq(model) & d.method_id.eq(m) & d.source_budget.eq(100)]
        ax.scatter(
            [100],
            p.failure_aware_S,
            marker=MARKERS[m] if m != "M05" else "o",
            s=19,
            facecolors="white",
            edgecolors=COLORS[m],
            lw=0.9,
            zorder=7,
        )
    ax.set_xlim(16, 204)
    ax.set_xticks([20, 60, 100, 150, 200])
    ax.set_title(label, pad=4)
    if zoom:
        limits = {
            "D01": (0.40, 0.88),
            "D02": (0.40, 0.79),
            "D03": (0.44, 0.79),
            "D04": (0.325, 0.57),
        }
        ax.set_ylim(*limits[model])
        inset = ax.inset_axes([0.66, 0.59, 0.32, 0.37])
        for m in METHODS:
            g = d[
                d.model.eq(model) & d.method_id.eq(m) & d.source_budget.eq(200)
            ].sort_values("node_budget")
            inset.plot(
                g.node_budget, g.failure_aware_S, color=COLORS[m], ls=LINES[m], lw=0.7
            )
        inset.set_xlim(16, 204)
        inset.set_ylim(0, 1.04)
        inset.set_xticks([20, 200])
        inset.set_yticks([0, 1])
        inset.tick_params(labelsize=7, length=1.5, pad=1)
        inset.set_title("Full range", fontsize=7, pad=1)
        inset.grid(False)
        if model in ["D03", "D04"]:
            ax.text(
                0.035,
                0.92,
                r"SDF: $S=1$",
                transform=ax.transAxes,
                fontsize=7,
                color=COLORS["M05"],
            )
    else:
        ax.set_ylim(0, 1.04)
    for x in [20, 40]:
        ax.axvline(x, color=COLORS["M00"], lw=0.55, ls=":", alpha=0.45, zorder=0)


def figure3():
    d = load("original_figure3_plot_data.csv")
    cross = load("cross_budget_effects.csv")
    fig = plt.figure(figsize=(6.9, 4.65))
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 0.91])
    axes = []
    for i, m in enumerate(MODELS[1:]):
        ax = fig.add_subplot(gs[i // 2, i % 2])
        axes.append(ax)
        budget_panel(ax, d, m, f"({chr(97+i)}) " + MODEL_NAMES[m])
        if i % 2 == 0:
            ax.set_ylabel(r"$S(B)$ (zoomed) $\downarrow$")
        if i >= 2:
            ax.set_xlabel("Model propagation budget", labelpad=1)
    ax = fig.add_subplot(gs[2, :])
    positions = np.arange(5)
    for m, offset in [("M01", -0.13), ("M02", 0.13)]:
        g = cross[cross.baseline.eq(m)].set_index("model").loc[MODELS]
        ax.errorbar(
            g.difference,
            positions + offset,
            xerr=np.vstack([g.difference - g.CI_low, g.CI_high - g.difference]),
            fmt=MARKERS[m],
            ms=3.2,
            color=COLORS[m],
            lw=0.9,
            capsize=2,
            label=NAMES[m] + "@200",
        )
    ax.axvline(0, color="#555555", lw=0.75, ls="--")
    ax.set_yticks(positions, [SHORT[m] for m in MODELS])
    ax.invert_yaxis()
    ax.set_title("(e) Geometry-BB@100 minus BB@200", pad=3)
    ax.set_xlabel(r"Paired difference in $S$ (negative favors Geometry-BB)", labelpad=1)
    ax.grid(axis="y", visible=False)
    h, l = axes[0].get_legend_handles_labels()
    h.append(
        Line2D([], [], marker="o", mfc="white", color="#555555", ls="none", ms=3.5)
    )
    l.append("Independent B100")
    fig.legend(
        h,
        l,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.015),
        ncol=4,
        frameon=False,
        columnspacing=1.0,
        handlelength=2.3,
    )
    fig.subplots_adjust(
        left=0.085, right=0.99, bottom=0.09, top=0.87, wspace=0.25, hspace=0.70
    )
    save(fig, "figure3_quality_budget")
    fig, axes = plt.subplots(2, 3, figsize=(6.9, 3.7))
    for i, (ax, m) in enumerate(zip(axes.flat, MODELS)):
        budget_panel(ax, d, m, SHORT[m], zoom=False)
        ax.set_xlabel("Propagations")
        ax.set_ylabel(r"$S(B)$")
    axes.flat[-1].axis("off")
    h, l = axes.flat[0].get_legend_handles_labels()
    axes.flat[-1].legend(h, l, loc="center", frameon=False, fontsize=7)
    fig.subplots_adjust(
        left=0.07, right=0.99, top=0.94, bottom=0.12, wspace=0.4, hspace=0.62
    )
    save(fig, "appendix_all_budget_curves")


def arrow(ax, a, b, color):
    ax.add_patch(
        FancyArrowPatch(
            a,
            b,
            arrowstyle="-|>",
            mutation_scale=7,
            lw=0.75,
            color=color,
            transform=ax.transAxes,
        )
    )


def design(ax):
    ax.set_axis_off()
    ax.set_title("(a) Matched-state branches", pad=5)
    ax.text(
        0.5,
        0.88,
        "Same state / candidates",
        ha="center",
        color=COLORS["M01"],
        fontsize=8,
    )
    arrow(ax, (0.5, 0.79), (0.23, 0.65), COLORS["M01"])
    arrow(ax, (0.5, 0.79), (0.77, 0.65), COLORS["M01"])
    ax.text(0.23, 0.58, "Branch A", ha="center", color="#DDAA55")
    ax.text(0.77, 0.58, "Branch B", ha="center", color=COLORS["M00"])
    for x, c in [(0.23, "#DDAA55"), (0.77, COLORS["M00"])]:
        arrow(ax, (x, 0.53), (x, 0.41), c)
        ax.text(
            x,
            0.31,
            "Same budget\nSame refinement",
            ha="center",
            va="center",
            fontsize=7,
            linespacing=1.2,
        )
    ax.text(0.5, 0.09, r"$\mathcal{R}=c_{\hat{j}}-\min_j c_j$", ha="center", fontsize=8)
    ax.text(0.5, -0.05, "Both branches charged", ha="center", fontsize=7)


def score_bars(ax, d, metric, letter):
    x = np.arange(3)
    width = 0.23
    for i, s in enumerate(SCORERS):
        g = d[d.budget.eq(100) & d.scorer.eq(s)].set_index("model").loc[MECH]
        if metric == "accuracy":
            y = 100 * g.accuracy.to_numpy()
            lo = 100 * g.accuracy_CI_low.to_numpy()
            hi = 100 * g.accuracy_CI_high.to_numpy()
        else:
            y = g.normalized_regret.to_numpy()
            lo = g.regret_CI_low.to_numpy()
            hi = g.regret_CI_high.to_numpy()
        ax.bar(
            x + (i - 1) * width,
            y,
            width * 0.92,
            color=SCORE_COLORS[s],
            hatch=["", "///", "xx"][i],
            edgecolor="white",
            lw=0.4,
            label=SCORE_NAMES[s],
            yerr=np.vstack([y - lo, hi - y]),
            error_kw={
                "elinewidth": 0.65,
                "capsize": 2,
                "capthick": 0.65,
                "ecolor": "#444444",
            },
        )
    ax.set_xticks(x, [SHORT[m] for m in MECH])
    ax.grid(axis="x", visible=False)
    if metric == "accuracy":
        ax.set_ylim(0, 100)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.axhline(50, color="#888888", lw=0.6, ls="--")
        ax.set_ylabel("Selection accuracy (%)")
        ax.set_title(f"({letter}) Selection accuracy", pad=5)
        for i, m in enumerate(MECH):
            ax.text(
                i,
                94,
                "n="
                + str(
                    int(
                        d[
                            d.model.eq(m) & d.budget.eq(100) & d.scorer.eq("A03")
                        ].non_tie_N.iloc[0]
                    )
                ),
                ha="center",
                fontsize=7,
                color="#555555",
            )
    else:
        maximum = d[d.budget.eq(100) & d.scorer.isin(SCORERS)].regret_CI_high.max()
        ax.set_ylim(0, maximum * 1.2)
        ax.set_ylabel("Normalized regret")
        ax.set_title(f"({letter}) Selection regret", pad=5)
        for i, m in enumerate(MECH):
            g = d[d.model.eq(m) & d.budget.eq(100) & d.scorer.eq("A03")].iloc[0]
            ax.text(
                i + width,
                g.regret_CI_high + maximum * 0.07,
                f"{g.source_regret_reduction_percent:.1f}%",
                ha="center",
                fontsize=7,
                color=COLORS["M00"],
            )


def figure4():
    d = load("original_figure4_plot_data.csv")
    gain = load("seed_gain_summary.csv")
    gain = gain[gain.budget.eq(100)].set_index("model").loc[MECH]
    fig = plt.figure(figsize=(6.9, 3.65))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 0.61])
    a = fig.add_subplot(gs[0, 0])
    b = fig.add_subplot(gs[0, 1])
    c = fig.add_subplot(gs[0, 2])
    design(a)
    score_bars(b, d, "accuracy", "b")
    score_bars(c, d, "regret", "c")
    ax = fig.add_subplot(gs[1, :])
    x = np.arange(3)
    w = 0.2
    for i, (col, label, color) in enumerate(
        [
            ("seed_gain", "Seed-stage gain", "#777777"),
            ("refinement_gain", "Refinement gain", COLORS["M00"]),
        ]
    ):
        y = gain[col + "_normalized"].to_numpy()
        lo = gain[col + "_CI_low"].to_numpy()
        hi = gain[col + "_CI_high"].to_numpy()
        ax.bar(
            x + (i - 0.5) * w,
            y,
            w * 0.93,
            color=color,
            hatch="///" if i == 0 else "",
            edgecolor="white",
            lw=0.4,
            label=label,
            yerr=np.vstack([y - lo, hi - y]),
            error_kw={"elinewidth": 0.7, "capsize": 2, "capthick": 0.7},
        )
    ax.axhline(0, color="#555555", lw=0.6)
    ax.grid(axis="x", visible=False)
    ax.set_xticks(x, [SHORT[m] for m in MECH])
    ax.set_ylabel("Normalized $L_2$ gain")
    ax.set_title("(d) Seed and refinement contributions", pad=4)
    ax.set_ylim(-0.006, 0.028)
    for i, m in enumerate(MECH):
        ax.text(
            i,
            0.025,
            "n=" + str(int(gain.loc[m, "common_stable_N"])),
            ha="center",
            fontsize=7,
            color="#555555",
        )
    ax.text(
        1 + w * 0.5,
        -0.0052,
        f'{gain.loc["D02","refinement_gain_normalized"]:+.4f}',
        ha="center",
        fontsize=7,
        color=COLORS["M00"],
    )
    h2, l2 = ax.get_legend_handles_labels()
    fig.legend(
        h2,
        l2,
        frameon=False,
        ncol=2,
        loc="center",
        bbox_to_anchor=(0.5, 0.39),
        fontsize=7,
    )
    h, l = b.get_legend_handles_labels()
    fig.legend(
        h,
        l,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=3,
        frameon=False,
        columnspacing=1.8,
    )
    fig.subplots_adjust(
        left=0.055, right=0.99, bottom=0.075, top=0.84, wspace=0.48, hspace=0.59
    )
    save(fig, "figure4_mechanism")


def attainment_panel(ax, d, kind, title):
    for m in METHODS:
        g = d[d.method_id.eq(m)].sort_values("cost_node")
        if g.empty:
            continue
        col = (
            "model_macro_attainment"
            if "model_macro_attainment" in g
            else "attainment_fraction"
        )
        line(
            ax,
            g.cost_node,
            100 * g[col],
            m,
            step=True,
            label=NAMES[m] + (" (a only)" if kind == "macro" and m == "M06" else ""),
        )
    ax.set_title(title, pad=4)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlim(0, d.cost_node.max())
    ax.set_xlabel("Wall-clock time (s)" if kind == "runtime" else "Model propagations")


def figure5():
    macro = load("original_figure5_propagation_plot_data.csv")
    runtime = load("original_figure5_runtime_plot_data.csv")
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.6), sharey=True)
    g = macro[macro.budget.eq(100) & np.isclose(macro.gamma, 1.1)]
    attainment_panel(axes[0], g, "macro", "(a) Five-model average")
    axes[0].set_ylabel("Quality attainment (%)")
    end = (
        g[g.method_id.eq("M00") & g.cost_node.eq(100)].model_macro_attainment.iloc[0]
        * 100
    )
    axes[0].annotate(
        f"{end:.1f}%",
        xy=(100, end),
        xytext=(-30, 8),
        textcoords="offset points",
        color=COLORS["M00"],
        fontsize=7,
    )
    for ax, m, letter in zip(axes[1:], ["D03", "D04"], "bc"):
        attainment_panel(
            ax,
            runtime[
                runtime.model.eq(m)
                & runtime.budget.eq(100)
                & np.isclose(runtime.gamma, 1.1)
            ],
            "runtime",
            f"({letter}) " + MODEL_NAMES[m],
        )
    legend(fig, axes[0], ncol=4, y=1.03)
    fig.subplots_adjust(left=0.075, right=0.99, bottom=0.2, top=0.76, wspace=0.22)
    save(fig, "figure5_attainment")
    fig, axes = plt.subplots(2, 3, figsize=(6.9, 3.5))
    for ax, m in zip(axes.flat, MODELS):
        attainment_panel(
            ax,
            runtime[
                runtime.model.eq(m)
                & runtime.budget.eq(100)
                & np.isclose(runtime.gamma, 1.1)
            ],
            "runtime",
            MODEL_NAMES[m],
        )
        ax.set_ylabel("Attainment (%)")
    axes.flat[-1].axis("off")
    h, l = axes.flat[0].get_legend_handles_labels()
    axes.flat[-1].legend(h, l, frameon=False, loc="center", fontsize=7)
    fig.subplots_adjust(
        left=0.08, right=0.99, bottom=0.12, top=0.94, wspace=0.38, hspace=0.65
    )
    save(fig, "appendix_time_attainment")


def theory_plot():
    d = load("ranking_reversal_individual.csv")
    d = d[d.budget.eq(100) & d.strict_free_surrogate_assumptions]
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.2))
    for ax, m in zip(axes, MECH):
        g = d[d.model.eq(m)]
        for mask, label, color, marker in [
            (
                g.source_minus_current_regret.lt(-1e-12),
                "Lower branch cost",
                COLORS["M00"],
                "o",
            ),
            (
                g.source_minus_current_regret.gt(1e-12),
                "Higher branch cost",
                "#CC6677",
                "^",
            ),
            (
                g.source_minus_current_regret.abs().le(1e-12),
                "Equal branch cost",
                "#888888",
                ".",
            ),
        ]:
            z = g[mask]
            ax.scatter(
                z.gap_normalized,
                z.anchor_difference_normalized,
                s=7 if marker != "." else 4,
                color=color,
                marker=marker,
                alpha=0.75,
                lw=0.2,
                label=label,
                rasterized=False,
            )
        lo = min(0, g.gap_normalized.min(), g.anchor_difference_normalized.min())
        hi = max(g.gap_normalized.max(), g.anchor_difference_normalized.max())
        pad = 0.04 * (hi - lo)
        ax.plot(
            [lo - pad, hi + pad],
            [lo - pad, hi + pad],
            color="#555555",
            ls="--",
            lw=0.65,
        )
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_title(SHORT[m] + f" (n={len(g)})", pad=4)
        ax.set_xlabel(r"$(D_B-D_A)/E_m$")
    # MathText has no bm macro; bold vectors are rendered with boldsymbol here.
    axes[0].set_ylabel(
        r"$(\boldsymbol{n}_A-\boldsymbol{n}_B)^T\boldsymbol{\Delta}_t/E_m$"
    )
    legend(fig, axes[0], ncol=3, y=1.04)
    fig.subplots_adjust(left=0.09, right=0.99, bottom=0.24, top=0.75, wspace=0.32)
    save(fig, "appendix_ranking_geometry")


def robustness_plot():
    d = load("robustness_curve_data.csv")
    assert (
        d.source_budget.eq(100).all()
        and d.node_budget.eq(100).all()
        and d.schedule_source.eq("INDEPENDENT_B100").all()
    )
    fig, axes = plt.subplots(2, 3, figsize=(6.9, 3.45))
    for ax, m in zip(axes.flat, MODELS):
        for method in METHODS:
            g = d[d.model.eq(m) & d.method_id.eq(method)].sort_values("epsilon")
            line(
                ax,
                g.epsilon / LIMITS[m],
                100 * g.robust_retention_conditional,
                method,
                step=True,
                markers=False,
            )
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 100)
        ax.set_title(MODEL_NAMES[m], pad=4)
        ax.set_xlabel(r"$L_2$ threshold / $E_m$")
        ax.set_ylabel("Empirical retention (%)")
    axes.flat[-1].axis("off")
    h, l = axes.flat[0].get_legend_handles_labels()
    axes.flat[-1].legend(h, l, frameon=False, loc="center", fontsize=7)
    fig.subplots_adjust(
        left=0.08, right=0.99, top=0.94, bottom=0.13, wspace=0.4, hspace=0.65
    )
    save(fig, "appendix_robustness")


def main():
    figure3()
    figure4()
    figure5()
    theory_plot()
    robustness_plot()
    print("Figures saved in outputs", flush=True)


if __name__ == "__main__":
    main()
