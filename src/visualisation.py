from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def figures(folder: Path, benchmark, ablation, depth, robustness, efficiency, case):
    folder.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 135, "axes.spines.top": False, "axes.spines.right": False})

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(folder / f"{name}.png")
        plt.close(fig)

    for name, table in (("benchmark", benchmark), ("ablation", ablation)):
        fig, ax = plt.subplots(figsize=(8, 4))
        ordered = table.sort_values("mae", ascending=False)
        ax.barh(ordered.method, ordered.mae, color="#257878")
        ax.set_xlabel("Test MAE (µg/m³)")
        save(fig, name)

    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(depth.k, depth.validation_mae, "o-", label="Validation")
    ax.plot(depth.k, depth.mae, "s--", label="Test")
    ax.set(xlabel="Retrieved windows (k)", ylabel="MAE (µg/m³)", xticks=depth.k)
    ax.legend()
    save(fig, "depth")

    fig, ax = plt.subplots(figsize=(9, 4))
    robustness.pivot(index="method", columns="subgroup", values="mae").plot.barh(ax=ax)
    ax.set_xlabel("Test MAE (µg/m³)")
    save(fig, "robustness")

    fig, ax = plt.subplots(figsize=(7, 4))
    comparable = efficiency.merge(benchmark, on="method")
    ax.scatter(comparable.milliseconds, comparable.mae)
    offsets = {"Chronos": (-5, 6), "Adaptive fusion": (6, -12), "Fixed fusion": (6, 8)}
    for row in comparable.itertuples():
        offset = offsets.get(row.method, (5, 4))
        ax.annotate(
            row.method, (row.milliseconds, row.mae), xytext=offset,
            textcoords="offset points", ha="right" if offset[0] < 0 else "left",
        )
    ax.set(
        xlabel="CPU latency (ms per origin, batch size 1)", ylabel="Test MAE (µg/m³)",
        xlim=(-comparable.milliseconds.max() * .025, comparable.milliseconds.max() * 1.32),
    )
    ax.margins(y=.15)
    save(fig, "latency")

    fig, ax = plt.subplots(figsize=(8, 4))
    hours = np.arange(1, len(case["truth"]) + 1)
    for key, label in (("truth", "Observed"), ("chronos", "Chronos"), ("adaptive", "Adaptive fusion")):
        ax.plot(hours, case[key], label=label)
    ax.set(title=case["origin"], xlabel="Forecast hour", ylabel="PM2.5 (µg/m³)")
    ax.legend()
    save(fig, "forecast")

    fig, ax = plt.subplots(figsize=(8, 4))
    for record in case["neighbors"]:
        day = record["outcome_start"][:10]
        ax.plot(hours, record["outcome"], alpha=.65, label=f"{day} ({record['weight']:.0%})")
    ax.plot(hours, case["retrieval"], color="black", linewidth=2, label="Weighted retrieval")
    ax.set(xlabel="Forecast hour", ylabel="PM2.5 (µg/m³)")
    ax.legend(ncol=2, fontsize=8)
    save(fig, "evidence")


def diagnostic_figures(folder: Path, traces, cases):
    """Show how model error changes with lead time and between selected cases."""
    methods = ["Persistence", "XGBoost", "Chronos", "Fixed fusion", "Adaptive fusion"]
    hours = np.arange(1, len(traces[0]["truth"]) + 1)
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    for method in methods:
        errors = np.asarray([row["errors"][method] for row in traces])
        ax.plot(hours, np.abs(errors).mean(axis=0), label=method)
    ax.set(xlabel="Forecast hour", ylabel="Test MAE (µg/m³)")
    ax.legend(ncol=2, fontsize=8)
    fig.savefig(folder / "lead_time.png", dpi=150)
    plt.close(fig)

    if not cases:
        return
    fig, axes = plt.subplots(
        1, len(cases), figsize=(6 * len(cases), 4), squeeze=False, layout="constrained",
    )
    for ax, (label, index) in zip(axes[0], cases.items(), strict=True):
        trace = traces[index]
        curves = (
            ("Observed", trace["truth"]), ("Chronos", trace["chronos"]),
            ("Retrieved trajectory", trace["retrieval"]), ("Adaptive fusion", trace["adaptive"]),
        )
        for name, curve in curves:
            ax.plot(hours, curve, label=name)
        timestamp = trace["origin"][:16].replace("T", " ")
        ax.set(title=f"{label.capitalize()} · {timestamp}", xlabel="Forecast hour", ylabel="PM2.5 (µg/m³)")
    axes[0, 0].legend(fontsize=8)
    fig.savefig(folder / "paired_cases.png", dpi=150)
    plt.close(fig)
