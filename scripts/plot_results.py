#!/usr/bin/env python3
"""
Phase 5 — Plotting & statistical analysis for the ACM report (Section 8).

    python scripts/plot_results.py                      # reads results/summary_benchmark.csv
    python scripts/plot_results.py --results DIR --out DIR/figures

Inputs : results/summary_benchmark.csv   (scripts/runBatchBenchmark.ts)
Outputs: results/figures/*.pdf + *.png   (vector PDF for LaTeX, PNG for slides/video)
         results/table1_metrics.csv/.tex (Table 1: S1-S5 x M1-M4, nominal conditions)
         results/tick_rate_degradation.csv, results/latency_resilience.csv
         results/s6_scalability.csv, results/rho_ablation.csv
         results/method_overview.csv     (mean, std, bootstrap 95% CI per method)
         results/stats_paired_vs_M4.csv  (paired differences over identical conditions)
         results/summary_stats.md        (auto-written key numbers)

Requires: pandas, numpy, matplotlib (pip install -r scripts/requirements.txt).
Every number is computed from the CSV, so re-running the benchmark and this
script reproduces every figure and table exactly (Academic Integrity box).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

METHODS = ["M1", "M2", "M3", "M4"]
METHOD_LABEL = {
    "M1": "M1 DCD Mesh+BVH",
    "M2": "M2 SDF+XPBD",
    "M3": "M3 CA-CCD",
    "M4": "M4 Implicit SVSDF",
}
COLORS = {"M1": "#4C72B0", "M2": "#55A868", "M3": "#C44E52", "M4": "#8172B2"}
MARKERS = {"M1": "o", "M2": "s", "M3": "^", "M4": "D"}
TICKS = [60, 30, 20, 10]
NETWORKS = ["LAN", "Low", "High", "Asymmetric"]
NETWORK_LABEL = {"LAN": "LAN\n0/0 ms", "Low": "Low\n50/50", "High": "High\n150/150", "Asymmetric": "Asym\n20/150"}
SCENARIOS = ["S1", "S2", "S3", "S4", "S5"]
# Nominal condition of each scenario for Table 1 (tick Hz, network)
NOMINAL = {"S1": (20, "LAN"), "S2": (10, "LAN"), "S3": (20, "LAN"), "S4": (20, "LAN"), "S5": (20, "Asymmetric")}

ACM_SINGLE = 3.33  # inches, one ACM column
ACM_DOUBLE = 7.0   # inches, full text width

plt.rcParams.update(
    {
        "font.size": 8,
        "axes.titlesize": 8.5,
        "axes.labelsize": 8,
        "legend.fontsize": 7,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.bbox": "tight",
        "savefig.dpi": 220,
        "pdf.fonttype": 42,
    }
)

RNG = np.random.default_rng(421337)


def save(fig, out: Path, name: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}")
    plt.close(fig)
    print(f"  figure  {out / name}.pdf/.png")


def bootstrap_ci(values: np.ndarray, n: int = 2000, q=(2.5, 97.5)) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return (0.0, 0.0)
    if values.size == 1:
        return (float(values[0]), float(values[0]))
    idx = RNG.integers(0, values.size, size=(n, values.size))
    means = values[idx].mean(axis=1)
    lo, hi = np.percentile(means, q)
    return float(lo), float(hi)


def method_lines(ax, frame: pd.DataFrame, x: str, y: str, order, logy=False) -> None:
    for m in METHODS:
        d = frame[frame.method_short == m].set_index(x).reindex(order)
        if d[y].isna().all():
            continue
        ax.plot(
            range(len(order)),
            d[y].values,
            marker=MARKERS[m],
            color=COLORS[m],
            label=METHOD_LABEL[m],
            linewidth=1.3,
            markersize=4,
        )
    ax.set_xticks(range(len(order)))
    if logy:
        ax.set_yscale("symlog", linthresh=0.01)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def fig3_tick_and_latency(core: pd.DataFrame, stress: pd.DataFrame, res: Path, out: Path) -> None:
    """Fig. 3: tick-rate degradation (RQ1 stress: S1 at 360 deg/s, else core LAN) and latency resilience."""
    lan = stress if not stress.empty else core[core.network == "LAN"]
    tick_src = "S1 at ω = 360°/s, LAN" if not stress.empty else "LAN, S1–S5"
    tick = (
        lan.groupby(["method_short", "tick_hz"])
        .agg(
            tunneling_trials_pct=("tunneled", lambda s: 100.0 * s.mean()),
            tunneling_rate=("tunneling_rate", "mean"),
            tunneling_events=("tunneling_events", "sum"),
            max_penetration_cm=("max_penetration_cm", "max"),
            mean_max_penetration_cm=("max_penetration_cm", "mean"),
            velocity_jerk_rms=("velocity_jerk_rms", "mean"),
            runs=("run_id", "count"),
        )
        .reset_index()
    )
    tick.to_csv(res / "tick_rate_degradation.csv", index=False)
    print(f"  table   {res / 'tick_rate_degradation.csv'}")

    net = (
        core.groupby(["method_short", "network"])
        .agg(
            max_correction_spike_cm=("max_correction_spike_cm", "mean"),
            max_correction_spike_worst_cm=("max_correction_spike_cm", "max"),
            desync_pos_p95_cm=("desync_pos_p95_cm", "mean"),
            desync_posttick_p95_cm=("desync_posttick_p95_cm", "mean"),
            desync_angle_p95_deg=("desync_angle_p95_deg", "mean"),
            runs=("run_id", "count"),
        )
        .reset_index()
    )
    net.to_csv(res / "latency_resilience.csv", index=False)
    print(f"  table   {res / 'latency_resilience.csv'}")

    fig, axes = plt.subplots(2, 2, figsize=(ACM_DOUBLE, 4.4))
    ax = axes[0, 0]
    method_lines(ax, tick, "tick_hz", "tunneling_rate", TICKS)
    ax.set_xticklabels([f"{t} Hz" for t in TICKS])
    ax.set_title(f"(a) tunneling_rate vs server tick ({tick_src})")
    ax.set_ylabel("tunneling_rate [% of door attempts]")
    ax.set_ylim(bottom=-1)
    ax = axes[0, 1]
    method_lines(ax, tick, "tick_hz", "mean_max_penetration_cm", TICKS)
    ax.set_xticklabels([f"{t} Hz" for t in TICKS])
    ax.set_title(f"(b) max_penetration_cm vs server tick ({tick_src})")
    ax.set_ylabel("max_penetration_cm")
    ax = axes[1, 0]
    method_lines(ax, net, "network", "max_correction_spike_cm", NETWORKS)
    ax.set_xticklabels([NETWORK_LABEL[n] for n in NETWORKS])
    ax.set_title("(c) Max correction spike vs network (mean over runs)")
    ax.set_ylabel("max_correction_spike [cm/frame]")
    ax = axes[1, 1]
    method_lines(ax, net, "network", "desync_posttick_p95_cm", NETWORKS)
    ax.set_xticklabels([NETWORK_LABEL[n] for n in NETWORKS])
    ax.set_title("(d) Client–server desync p95 (incl. door pushes)")
    ax.set_ylabel("desync p95 [cm]")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.03), frameon=False)
    fig.tight_layout()
    save(fig, out, "fig3_tick_rate_latency")


def fig4_scalability_and_ablation(s6: pd.DataFrame, abl: pd.DataFrame, res: Path, out: Path, s6_5k: pd.DataFrame | None = None) -> None:
    """Fig. 4: S6 scalability (time & memory vs N) + corner-radius rho ablation."""
    panels = (1 if not s6.empty else 0) * 2 + (1 if not abl.empty else 0)
    if panels == 0:
        print("  (skip Fig. 4: no S6 / ablation rows)")
        return
    fig, axes = plt.subplots(1, panels, figsize=(ACM_DOUBLE, 2.4))
    axes = np.atleast_1d(axes)
    i = 0
    if not s6.empty:
        sc_all = pd.concat([s6, s6_5k]) if s6_5k is not None and not s6_5k.empty else s6
        sc = sc_all[
            [
                "group",
                "method_short",
                "mesh_triangles",
                "crowd_n",
                "solve_time_per_tick_us",
                "solve_time_p99_us",
                "tick_wall_mean_us",
                "memory_footprint_bytes",
                "memory_structural_bytes",
                "solve_calls_per_tick",
            ]
        ].sort_values(["group", "method_short", "crowd_n"])
        sc.to_csv(res / "s6_scalability.csv", index=False)
        print(f"  table   {res / 's6_scalability.csv'}")
        for col, title, ylabel in (
            ("solve_time_per_tick_us", "(a) S6 solve() time per server tick", "µs / tick"),
            ("memory_footprint_bytes", "(b) S6 retained heap of the crowd", "bytes"),
        ):
            ax = axes[i]
            for m in METHODS:
                d = sc[(sc.method_short == m) & (sc.group == "s6")]
                if d.empty:
                    continue
                y = d[col].clip(lower=1)
                ax.plot(d.crowd_n, y, marker=MARKERS[m], color=COLORS[m], label=METHOD_LABEL[m], lw=1.3, ms=4)
            hd = sc[sc.group == "s6_mesh5k"]
            if not hd.empty:
                tris = int(hd.mesh_triangles.iloc[0])
                ax.plot(hd.crowd_n, hd[col].clip(lower=1), marker="o", mfc="white", color=COLORS["M1"], ls="--",
                        lw=1.1, ms=4, label=f"M1, {tris:,}-tri mesh")
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlabel("N (doors = articulated agents)")
            ax.set_ylabel(ylabel)
            ax.set_title(title)
            i += 1
        h, lab = axes[0].get_legend_handles_labels()
        fig.legend(h, lab, loc="lower center", ncol=len(lab), frameon=False, fontsize=6, bbox_to_anchor=(0.5, -0.06))
    if not abl.empty:
        rho = (
            abl.groupby(["method_short", "corner_radius_m"])
            .agg(
                max_penetration_cm=("max_penetration_cm", "mean"),
                velocity_jerk_rms=("velocity_jerk_rms", "mean"),
                stuck_incidents=("stuck_incidents", "mean"),
                solver_contacts=("solver_contacts", "mean"),
                solve_time_mean_us=("solve_time_mean_us", "mean"),
            )
            .reset_index()
        )
        rho.to_csv(res / "rho_ablation.csv", index=False)
        print(f"  table   {res / 'rho_ablation.csv'}")
        ax = axes[i]
        rhos = sorted(rho.corner_radius_m.unique())
        width = 0.8 / max(1, len(rhos))
        shades = [0.45, 0.7, 1.0]
        for j, r in enumerate(rhos):
            d = rho[rho.corner_radius_m == r].set_index("method_short").reindex(METHODS)
            ax.bar(
                np.arange(len(METHODS)) + (j - (len(rhos) - 1) / 2) * width,
                d.velocity_jerk_rms.values,
                width,
                color=[COLORS[m] for m in METHODS],
                alpha=shades[j % 3],
                edgecolor="black",
                linewidth=0.4,
                label=f"ρ = {r:g} m",
            )
        ax.set_xticks(range(len(METHODS)))
        ax.set_xticklabels(METHODS)
        ax.set_ylabel("velocity_jerk_rms [m/s²]")
        ax.set_title("(c) ρ ablation on S4 (corner grazing)")
        ax.set_ylim(0, rho.velocity_jerk_rms.max() * 1.32)
        from matplotlib.patches import Patch

        ax.legend(
            handles=[Patch(facecolor="0.35", alpha=shades[j % 3], edgecolor="black", lw=0.4, label=f"ρ = {r:g} m")
                     for j, r in enumerate(rhos)],
            frameon=False, loc="upper center", ncol=len(rhos), fontsize=6, handlelength=1.2, columnspacing=0.8,
        )
    fig.tight_layout()
    save(fig, out, "fig4_s6_scalability_rho_ablation")


def fig_solve_time(core: pd.DataFrame, out: Path) -> None:
    """Per-call solve() cost (mean and p99) for every method over all core runs."""
    agg = core.groupby("method_short").agg(
        mean=("solve_time_mean_us", "mean"),
        p95=("solve_time_p95_us", "mean"),
        p99=("solve_time_p99_us", "mean"),
        contact=("solve_contact_time_mean_us", "mean"),
    ).reindex(METHODS)
    fig, ax = plt.subplots(figsize=(ACM_SINGLE, 2.2))
    x = np.arange(len(METHODS))
    ax.bar(x - 0.2, agg["mean"], 0.38, color=[COLORS[m] for m in METHODS], label="mean")
    ax.bar(x + 0.2, agg["p99"], 0.38, color=[COLORS[m] for m in METHODS], alpha=0.45, hatch="//", label="p99")
    ax.set_xticks(x)
    ax.set_xticklabels(METHODS)
    ax.set_yscale("log")
    ax.set_ylabel("solve() time [µs] (K = 1000)")
    ax.set_title("Per-call solve() cost, all S1–S5 runs")
    ax.legend(frameon=False)
    fig.tight_layout()
    save(fig, out, "fig_solve_time_per_call")


def fig_hard_block(var: pd.DataFrame, out: Path) -> None:
    hb = var[var.blocking_mode == "HARD_BLOCK"]
    if hb.empty:
        return
    fig, ax = plt.subplots(figsize=(ACM_SINGLE, 2.2))
    omegas = sorted(hb.omega_deg.unique())
    width = 0.8 / len(omegas)
    for j, om in enumerate(omegas):
        d = hb[hb.omega_deg == om].set_index("method_short").reindex(METHODS)
        ax.bar(
            np.arange(len(METHODS)) + (j - (len(omegas) - 1) / 2) * width,
            d.angular_blocking_err_deg.values,
            width,
            color=[COLORS[m] for m in METHODS],
            alpha=0.5 + 0.5 * j / max(1, len(omegas) - 1),
            edgecolor="black",
            linewidth=0.4,
            label=f"ω = {om:g}°/s",
        )
    ax.set_xticks(range(len(METHODS)))
    ax.set_xticklabels(METHODS)
    ax.set_ylabel("angular_blocking_err [deg]")
    ax.set_title("S1 HARD_BLOCK: |ideal − actual| stop angle")
    from matplotlib.patches import Patch

    ax.legend(
        handles=[Patch(facecolor="0.35", alpha=0.5 + 0.5 * j / max(1, len(omegas) - 1), edgecolor="black", lw=0.4,
                       label=f"ω = {om:g}°/s") for j, om in enumerate(omegas)],
        frameon=False,
    )
    fig.tight_layout()
    save(fig, out, "fig_hard_block_error")


def fig_frame_time(res: Path, out: Path) -> None:
    """frame_time_ms (browser, Phase 5 'Frame-time bench' button) — optional input results/frame_time.csv."""
    path = res / "frame_time.csv"
    if not path.exists():
        print("  (skip frame-time figure: results/frame_time.csv not found — use the Frame-time bench button)")
        return
    ft = pd.read_csv(path).set_index("method_short").reindex(METHODS).dropna(subset=["frame_time_ms"])
    if ft.empty:
        return
    fig, ax = plt.subplots(figsize=(ACM_SINGLE, 2.1))
    x = np.arange(len(ft))
    ax.bar(x - 0.2, ft.frame_time_ms, 0.38, yerr=ft.frame_time_std_ms, capsize=2,
           color=[COLORS[m] for m in ft.index], label="frame interval")
    ax.bar(x + 0.2, ft.render_cpu_ms, 0.38, yerr=ft.render_cpu_std_ms, capsize=2,
           color=[COLORS[m] for m in ft.index], alpha=0.45, hatch="//", label="render CPU")
    ax.axhline(1000 / 60, color="gray", lw=0.8, ls="--")
    ax.text(len(ft) - 0.5, 1000 / 60, "60 FPS", fontsize=6, color="gray", va="bottom", ha="right")
    ax.set_xticks(x)
    ax.set_xticklabels(ft.index)
    ax.set_ylabel("ms (mean ± std)")
    ax.set_title("frame_time_ms, S1 replay, split-screen + GLSL")
    ax.legend(frameon=False, fontsize=6)
    fig.tight_layout()
    save(fig, out, "fig_frame_time")


def fig_heatmap(core: pd.DataFrame, out: Path) -> None:
    """Max penetration per scenario x tick for every method (all networks pooled)."""
    fig, axes = plt.subplots(1, 4, figsize=(ACM_DOUBLE, 1.9), sharey=True)
    vmax = max(1e-6, core.max_penetration_cm.max())
    for ax, m in zip(axes, METHODS):
        d = core[core.method_short == m].pivot_table(
            index="scenario", columns="tick_hz", values="max_penetration_cm", aggfunc="max"
        ).reindex(index=SCENARIOS, columns=TICKS)
        im = ax.imshow(d.values, cmap="magma_r", vmin=0, vmax=vmax, aspect="auto")
        for (r, c), v in np.ndenumerate(d.values):
            if np.isfinite(v):
                ax.text(c, r, f"{v:.1f}", ha="center", va="center", fontsize=6, color="white" if v > vmax * 0.55 else "black")
        ax.set_xticks(range(len(TICKS)))
        ax.set_xticklabels([f"{t}" for t in TICKS])
        ax.set_yticks(range(len(SCENARIOS)))
        ax.set_yticklabels(SCENARIOS)
        ax.set_title(METHOD_LABEL[m])
        ax.set_xlabel("tick [Hz]")
        ax.grid(False)
    fig.colorbar(im, ax=axes, shrink=0.85, label="max pen. [cm]")
    save(fig, out, "fig_penetration_heatmap")


# ---------------------------------------------------------------------------
# Tables & statistics
# ---------------------------------------------------------------------------

TABLE1_COLS = [
    ("tunneling_rate", "Tunnel. [%]", 2),
    ("max_penetration_cm", "Max pen. [cm]", 2),
    ("mean_penetration_cm", "Mean pen. [cm]", 2),
    ("stuck_incidents", "Stuck", 0),
    ("velocity_jerk_rms", "Jerk RMS [m/s²]", 1),
    ("max_correction_spike_cm", "Max spike [cm]", 1),
    ("desync_posttick_p95_cm", "Desync p95 [cm]", 2),
    ("solve_time_mean_us", "Solve [µs]", 1),
]


def table1(core: pd.DataFrame, res: Path) -> pd.DataFrame:
    rows = []
    for sc in SCENARIOS:
        hz, net = NOMINAL[sc]
        for m in METHODS:
            d = core[(core.scenario == sc) & (core.method_short == m) & (core.tick_hz == hz) & (core.network == net)]
            if d.empty:
                continue
            r = d.iloc[0]
            rows.append({"scenario": sc, "condition": f"{hz} Hz, {net}", "method": m, **{c: r[c] for c, _, _ in TABLE1_COLS}})
    t = pd.DataFrame(rows)
    if t.empty:
        return t
    t.to_csv(res / "table1_metrics.csv", index=False)
    print(f"  table   {res / 'table1_metrics.csv'}")

    def tex_escape(s: str) -> str:
        return s.replace("%", r"\%").replace("µ", r"$\mu$").replace("²", r"$^2$")

    lines = [
        r"% Auto-generated by scripts/plot_results.py — do not edit by hand.",
        r"\begin{table*}[t]",
        r"\caption{Metrics of S1--S5 across M1--M4 at each scenario's nominal condition "
        r"(S1, S3, S4: 20\,Hz LAN; S2: 10\,Hz LAN, $\omega=360^\circ$/s; S5: 20\,Hz asymmetric 20/150\,ms). "
        r"Best value per scenario in bold (lower is better).}",
        r"\label{tab:metrics}",
        r"\small",
        r"\begin{tabular}{ll" + "r" * len(TABLE1_COLS) + "}",
        r"\toprule",
        "Scen. & Method & " + " & ".join(tex_escape(h) for _, h, _ in TABLE1_COLS) + r" \\",
        r"\midrule",
    ]
    for sc in SCENARIOS:
        block = t[t.scenario == sc]
        if block.empty:
            continue
        best = {c: block[c].min() for c, _, _ in TABLE1_COLS}
        for k, (_, r) in enumerate(block.iterrows()):
            cells = []
            for c, _, dec in TABLE1_COLS:
                v = f"{r[c]:.{dec}f}"
                cells.append(rf"\textbf{{{v}}}" if np.isclose(r[c], best[c]) and len(block) > 1 else v)
            lead = sc if k == 0 else ""
            lines.append(f"{lead} & {r['method']} & " + " & ".join(cells) + r" \\")
        lines.append(r"\midrule" if sc != SCENARIOS[-1] else r"\bottomrule")
    lines += [r"\end{tabular}", r"\end{table*}", ""]
    (res / "table1_metrics.tex").write_text("\n".join(lines), encoding="utf-8")
    print(f"  table   {res / 'table1_metrics.tex'}")
    return t


OVERVIEW_METRICS = [
    "tunneling_rate",
    "max_penetration_cm",
    "mean_penetration_cm",
    "stuck_incidents",
    "velocity_jerk_rms",
    "max_correction_spike_cm",
    "desync_posttick_p95_cm",
    "solve_time_mean_us",
    "solve_time_p99_us",
]


def method_overview(core: pd.DataFrame, res: Path) -> pd.DataFrame:
    rows = []
    for m in METHODS:
        d = core[core.method_short == m]
        if d.empty:
            continue
        for col in OVERVIEW_METRICS:
            v = d[col].to_numpy(dtype=float)
            lo, hi = bootstrap_ci(v)
            rows.append(
                {"method": m, "metric": col, "runs": v.size, "mean": v.mean(), "std": v.std(ddof=1) if v.size > 1 else 0.0,
                 "median": float(np.median(v)), "ci95_lo": lo, "ci95_hi": hi, "max": v.max()}
            )
    o = pd.DataFrame(rows)
    o.to_csv(res / "method_overview.csv", index=False)
    print(f"  table   {res / 'method_overview.csv'}")
    return o


def paired_vs_m4(core: pd.DataFrame, res: Path) -> pd.DataFrame:
    """Paired comparison over identical (scenario, tick, network) cells: Mx - M4."""
    key = ["scenario", "tick_hz", "network"]
    rows = []
    m4 = core[core.method_short == "M4"].set_index(key)
    for m in ["M1", "M2", "M3"]:
        other = core[core.method_short == m].set_index(key)
        joined = other.join(m4, lsuffix="_x", rsuffix="_m4", how="inner")
        if joined.empty:
            continue
        for col in OVERVIEW_METRICS:
            diff = (joined[f"{col}_x"] - joined[f"{col}_m4"]).to_numpy(dtype=float)
            lo, hi = bootstrap_ci(diff)
            rows.append(
                {
                    "comparison": f"{m} - M4",
                    "metric": col,
                    "pairs": diff.size,
                    "mean_diff": diff.mean(),
                    "ci95_lo": lo,
                    "ci95_hi": hi,
                    "m4_better_pairs": int((diff > 1e-12).sum()),
                    "m4_worse_pairs": int((diff < -1e-12).sum()),
                    "ties": int((np.abs(diff) <= 1e-12).sum()),
                }
            )
    p = pd.DataFrame(rows)
    p.to_csv(res / "stats_paired_vs_M4.csv", index=False)
    print(f"  table   {res / 'stats_paired_vs_M4.csv'}")
    return p


def write_summary(df: pd.DataFrame, core: pd.DataFrame, s6: pd.DataFrame, overview: pd.DataFrame, res: Path) -> None:
    lines = ["# Benchmark summary (auto-generated by scripts/plot_results.py)", ""]
    lines.append(f"- Runs in summary_benchmark.csv: **{len(df)}** "
                 f"({', '.join(f'{g}: {n}' for g, n in df.group.value_counts().sort_index().items())})")
    lines.append(f"- Core matrix S1–S5 + S6: **{len(core) + len(s6)}** runs (specification: 336)")
    lines.append("")
    if not core.empty:
        lines.append("## Core runs (S1–S5, 4 tick rates × 4 networks), mean over runs")
        lines.append("")
        lines.append("| metric | " + " | ".join(METHODS) + " |")
        lines.append("|---|" + "---|" * len(METHODS))
        for col in OVERVIEW_METRICS:
            vals = []
            for m in METHODS:
                r = overview[(overview.method == m) & (overview.metric == col)]
                vals.append("–" if r.empty else f"{r['mean'].iloc[0]:.3g} [{r['ci95_lo'].iloc[0]:.3g}, {r['ci95_hi'].iloc[0]:.3g}]")
            lines.append(f"| {col} | " + " | ".join(vals) + " |")
        lines.append("")
        lines.append("Brackets: bootstrap 95% CI of the mean (2000 resamples, seed 421337).")
        tun = core.groupby("method_short").tunneled.mean().reindex(METHODS) * 100
        lines.append("")
        lines.append("Runs with at least one tunneling event: " + ", ".join(f"{m} {v:.1f}%" for m, v in tun.items()))
    if not s6.empty:
        lines.append("")
        lines.append("## S6 scalability (solve µs per server tick)")
        lines.append("")
        piv = s6.pivot_table(index="crowd_n", columns="method_short", values="solve_time_per_tick_us").reindex(columns=METHODS)
        lines.append("| N | " + " | ".join(METHODS) + " |")
        lines.append("|---|" + "---|" * len(METHODS))
        for n, r in piv.iterrows():
            lines.append(f"| {n} | " + " | ".join(f"{v:.1f}" for v in r.values) + " |")
    lines.append("")
    (res / "summary_stats.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"  report  {res / 'summary_stats.md'}")


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=root / "results")
    ap.add_argument("--out", type=Path, default=None, help="figure directory (default RESULTS/figures)")
    args = ap.parse_args()
    res: Path = args.results
    out: Path = args.out or res / "figures"
    path = res / "summary_benchmark.csv"
    if not path.exists():
        print(f"missing {path} — run `npm run bench` first", file=sys.stderr)
        return 1
    df = pd.read_csv(path)
    numeric = df.select_dtypes(include=[np.number])
    bad = int(numeric.isna().sum().sum() + np.isinf(numeric.to_numpy()).sum())
    if bad:
        print(f"ERROR: {bad} NaN/Inf numeric cells in {path}", file=sys.stderr)
        return 2
    print(f"Loaded {len(df)} runs from {path} (no NaN / Inf)")

    core = df[df.group == "core"]
    s6 = df[df.group == "s6"]
    var = df[df.group == "variant"]
    abl = df[df.group == "ablation_rho"]
    stress = df[df.group == "rq1_stress"]

    if not core.empty:
        fig3_tick_and_latency(core, stress, res, out)
        fig_solve_time(core, out)
        fig_heatmap(core, out)
        table1(core, res)
    fig4_scalability_and_ablation(s6, abl, res, out, df[df.group == "s6_mesh5k"])
    fig_hard_block(var, out)
    fig_frame_time(res, out)
    overview = method_overview(core, res) if not core.empty else pd.DataFrame()
    if not core.empty:
        paired_vs_m4(core, res)
    write_summary(df, core, s6, overview, res)
    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
