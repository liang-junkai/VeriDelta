#!/usr/bin/env python3
"""Generate publication-quality PVLDB Vol. 20 vector figures at true 1:1 physical dimensions."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OKABE = {
    "veridelta": "#009E73",
    "light":     "#56B4E9",
    "merkle":    "#E69F00",
    "blue":      "#0072B2",
    "orange":    "#D55E00",
    "purple":    "#CC79A7",
    "gray":      "#5B6573",
    "black":     "#1F2937",
}


def setup_rc():
    # Designed at exact 1:1 PVLDB width (7.02 in full, 3.35 in single-column)
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 8.6,
        "axes.titlesize": 8.9,
        "axes.labelsize": 8.6,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.65,
        "grid.linewidth": 0.45,
        "grid.alpha": 0.35,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 300,
    })


def save_multi(fig, out_base: Path):
    out_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_base) + ".pdf", bbox_inches="tight", pad_inches=0.03)
    png_path = str(out_base) + ".png"
    fig.savefig(png_path, dpi=220, bbox_inches="tight", pad_inches=0.03)
    try:
        from PIL import Image
        Image.open(png_path).convert("L").save(str(out_base) + "_gray.png")
    except Exception:
        pass
    plt.close(fig)
    print(f"Saved {out_base.name}.pdf / .png / _gray.png")


def mean_sd(vals):
    arr = np.asarray(vals, dtype=float)
    return float(np.mean(arr)), float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0


def plot_fig3_tpch_e2e(res_dir: Path, fig_dir: Path):
    p = res_dir / "exp1_tpch_e2e.json"
    if not p.exists():
        return
    data = json.loads(p.read_text())
    sub = [r for r in data if r["scale_n"] == 100_000 and abs(r["rho"] - 0.001) < 1e-6]
    queries = [q for q in ["Q1", "Q3", "Q4", "Q5", "Q6", "Q7", "Q9", "Q10", "Q12", "Q14"]
               if any(r["query_id"] == q for r in sub)]
    methods = ["Full-Reprove", "IncrCommit-FullProve", "VeriDelta", "VeriDelta-Light", "Merkle-Gap-IVM"]
    labels = {
        "Full-Reprove": "Full-Reprove (Proxy)",
        "IncrCommit-FullProve": "IncrCommit (Proxy)",
        "VeriDelta": "VeriDelta-KZG",
        "VeriDelta-Light": "VeriDelta-Light",
        "Merkle-Gap-IVM": "VeriDelta-Merkle",
    }
    colors = {
        "Full-Reprove": OKABE["orange"],
        "IncrCommit-FullProve": OKABE["blue"],
        "VeriDelta": OKABE["veridelta"],
        "VeriDelta-Light": OKABE["light"],
        "Merkle-Gap-IVM": OKABE["merkle"],
    }
    hatches = {
        "Full-Reprove": "//",
        "IncrCommit-FullProve": "\\\\",
        "VeriDelta": "",
        "VeriDelta-Light": "..",
        "Merkle-Gap-IVM": "",
    }

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.02, 1.92), gridspec_kw={"width_ratios": [2.05, 1.0]},
    )
    x = np.arange(len(queries))
    w = 0.165
    ymax, ymin = 1.0, 1e9
    for idx, m in enumerate(methods):
        means, sds = [], []
        for q in queries:
            vals = [r["commit_ms"] + r["prove_ms"] for r in sub if r["query_id"] == q and r["method"] == m]
            mu, sd = mean_sd(vals) if vals else (0.0, 0.0)
            means.append(max(mu, 0.05))
            sds.append(sd)
            if mu > 0:
                ymax = max(ymax, mu + sd)
                ymin = min(ymin, mu)
        ax1.bar(
            x + (idx - 2) * w, means, w,
            yerr=sds, capsize=1.0, error_kw={"lw": 0.45, "ecolor": OKABE["black"]},
            color=colors[m], edgecolor=OKABE["black"], linewidth=0.35,
            hatch=hatches[m], label=labels[m],
        )
    ax1.set_yscale("log")
    ax1.set_ylim(max(0.05, ymin * 0.45), ymax * 2.2)
    ax1.set_xticks(x)
    ax1.set_xticklabels(queries)
    ax1.set_xlabel("(a) 10 Dynamic TPC-H Queries ($N=10^5, \\rho=0.1\\%$)", labelpad=4)
    ax1.set_ylabel("Commit + Prove (ms)")
    ax1.grid(axis="y", linestyle="--")

    scales_all = sorted({r["scale_n"] for r in data})
    markers = {"Full-Reprove": "s", "IncrCommit-FullProve": "^", "VeriDelta": "o", "VeriDelta-Light": "d", "Merkle-Gap-IVM": "v"}
    lstyles = {"Full-Reprove": "--", "IncrCommit-FullProve": "-.", "VeriDelta": "-", "VeriDelta-Light": "-", "Merkle-Gap-IVM": ":"}
    for m in methods:
        xs, mus, sds = [], [], []
        for sc in scales_all:
            vals = [r["commit_ms"] + r["prove_ms"] for r in data
                    if r["scale_n"] == sc and abs(r["rho"] - 0.001) < 1e-6 and r["query_id"] == "Q3" and r["method"] == m]
            if vals:
                mu, sd = mean_sd(vals)
                xs.append(sc); mus.append(mu); sds.append(sd)
        if xs:
            ax2.errorbar(
                xs, mus, yerr=sds, marker=markers[m], linestyle=lstyles[m],
                color=colors[m], markersize=4.0, linewidth=1.15, capsize=1.6,
            )
    ax2.set_xscale("log"); ax2.set_yscale("log")
    ax2.set_ylim(0.12, 1.0e6)
    ax2.set_xlabel("Base Table Size $N$ (rows)\n(b) 2-Join Q3 Scaling ($\\rho=0.1\\%$)", labelpad=3)
    ax2.set_ylabel("Commit + Prove (ms)")
    ax2.grid(True, which="both", linestyle="--", alpha=0.28)

    # Single shared full-width legend across both panels
    handles, leg_labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles, leg_labels, loc="upper center", bbox_to_anchor=(0.51, 1.01),
        ncol=5, frameon=False, fontsize=7.8, handlelength=1.4, columnspacing=1.15,
    )
    fig.subplots_adjust(left=0.075, right=0.992, top=0.84, bottom=0.26, wspace=0.23)
    save_multi(fig, fig_dir / "fig3_tpch_e2e")


def plot_fig4_plan_flips(res_dir: Path, fig_dir: Path):
    p = res_dir / "exp2_plan_flips.json"
    if not p.exists():
        return
    data = json.loads(p.read_text())
    fig = plt.figure(figsize=(7.02, 2.48))
    gs = fig.add_gridspec(
        2, 2,
        width_ratios=[2.45, 1.15],
        height_ratios=[1.10, 0.90],
        hspace=0.17,
        wspace=0.21,
    )
    ax_a1 = fig.add_subplot(gs[0, 0])
    ax_a2 = fig.add_subplot(gs[1, 0], sharex=ax_a1)
    ax_b = fig.add_subplot(gs[:, 1])

    ordered = sorted(
        data,
        key=lambda r: (
            -r.get("speedup_vs_plain_ops", 1.0),
            -r["speedup_vs_plain"],
            -r["speedup_vs_static"],
        ),
    )
    ids = [r["workload_id"] for r in ordered]
    x = np.arange(len(ids))
    sp_plain = [r["speedup_vs_plain"] for r in ordered]
    sp_po = [r.get("speedup_vs_plain_ops", 1.0) for r in ordered]
    sp_static = [r["speedup_vs_static"] for r in ordered]

    # Top tier: incremental baselines (linear scale from zero baseline)
    w = 0.36
    ax_a1.bar(
        x - w / 2, sp_plain, w,
        color=OKABE["orange"], edgecolor=OKABE["black"], lw=0.4,
        label="vs. Plaintext Plan (PlainOpt)",
    )
    ax_a1.bar(
        x + w / 2, sp_po, w,
        color=OKABE["light"], edgecolor=OKABE["black"], lw=0.4,
        hatch="..", label="vs. Fixed Order (Plain+Ops)",
    )
    ax_a1.axhline(1.0, color=OKABE["black"], linestyle=":", lw=0.85)
    ax_a1.set_ylim(0.0, 2.60)
    ax_a1.set_yticks([0.0, 1.0, 2.0])
    ax_a1.set_yticklabels(["0$\\times$", "1$\\times$", "2$\\times$"], fontsize=7.4)
    ax_a1.set_ylabel("vs. Incr.", fontsize=7.9)
    ax_a1.tick_params(axis="x", labelbottom=False)
    ax_a1.set_xlim(-0.65, len(ids) - 0.35)
    ax_a1.grid(axis="y", linestyle="--", alpha=0.35)

    # Bottom tier: StaticProofOpt (log scale)
    ax_a2.bar(
        x, sp_static, width=0.56,
        color=OKABE["blue"], edgecolor=OKABE["black"], lw=0.4,
        label="vs. Static Planner (StaticOpt)",
    )
    ax_a2.axhline(1.0, color=OKABE["black"], linestyle=":", lw=0.85)
    ax_a2.set_yscale("log")
    ax_a2.set_ylim(0.75, 580.0)
    ax_a2.set_yticks([1, 10, 100])
    ax_a2.set_ylabel("vs. Static", fontsize=7.9)
    ax_a2.set_xticks(x)
    ax_a2.set_xticklabels(ids, rotation=40, ha="right", rotation_mode="anchor", fontsize=7.0)
    ax_a2.set_xlim(-0.65, len(ids) - 0.35)
    ax_a2.grid(axis="y", linestyle="--", alpha=0.35)

    # Combined 3-item legend above ax_a1
    h1, l1 = ax_a1.get_legend_handles_labels()
    h2, l2 = ax_a2.get_legend_handles_labels()
    ax_a1.legend(
        h1 + h2, l1 + l2,
        frameon=False, loc="lower center", bbox_to_anchor=(0.50, 0.99),
        ncol=3, fontsize=6.8, handlelength=1.1, columnspacing=0.68,
    )

    # Right panel (b): Plan-Flip Frequency
    n_tot = len(data)
    cats = ["Any Flip\nvs. Plain", "Order Flip\nvs. Plain", "Any Flip\nvs. Static", ">1% Gain\nFixed Ord."]
    counts = [
        sum(1 for r in data if r["flip_plain_vs_vd"]),
        sum(1 for r in data if r["flip_order_plain_vs_vd"]),
        sum(1 for r in data if r["flip_static_vs_vd"]),
        sum(1 for r in data if r.get("speedup_vs_plain_ops", 1.0) > 1.01),
    ]
    pcts = [100.0 * c / n_tot for c in counts]
    bars = ax_b.bar(
        np.arange(len(cats)), pcts,
        color=[OKABE["orange"], OKABE["merkle"], OKABE["blue"], OKABE["veridelta"]],
        edgecolor=OKABE["black"], lw=0.45, width=0.58,
    )
    for b, c, pct in zip(bars, counts, pcts):
        lbl = f"{c}/{n_tot}\n({pct:.0f}%)"
        ax_b.text(
            b.get_x() + b.get_width() / 2, pct + 2.5, lbl,
            ha="center", va="bottom", fontsize=6.8,
        )
    ax_b.set_ylim(0, 128)
    ax_b.set_xticks(np.arange(len(cats)))
    ax_b.set_xticklabels(cats, fontsize=6.5)
    ax_b.set_ylabel("Share of Workloads (%)", fontsize=8.1)
    ax_b.grid(axis="y", linestyle="--", alpha=0.35)

    fig.subplots_adjust(left=0.075, right=0.992, top=0.87, bottom=0.29)
    fig.text(0.38, 0.015, "(a) Modeled Speedup Across 22 Multi-Join Workloads", ha="center", va="bottom", fontsize=8.5)
    fig.text(0.835, 0.015, "(b) Plan-Flip Frequency", ha="center", va="bottom", fontsize=8.5)
    save_multi(fig, fig_dir / "fig4_plan_flips")


def plot_fig5_phase_transition(res_dir: Path, fig_dir: Path):
    p = res_dir / "exp3_phase_transition.json"
    if not p.exists():
        return
    data = json.loads(p.read_text())
    fig, ax = plt.subplots(figsize=(3.35, 2.15))
    sub50 = [r for r in data if r["scale_n"] == 50_000]
    alphas = sorted({r["alpha_p_target"] for r in sub50})
    palette = {0.05: OKABE["veridelta"], 0.15: OKABE["blue"], 0.50: OKABE["purple"]}
    markers = {0.05: "o", 0.15: "^", 0.50: "D"}

    ref = [r for r in sub50 if abs(r["alpha_p_target"] - 0.15) < 1e-6]
    rhos = sorted({r["rho"] for r in ref})
    sm_mu, sm_sd = zip(*[mean_sd([r["sort_merge_prove_ms"] for r in ref if abs(r["rho"] - rh) < 1e-9]) for rh in rhos])
    x_pct = [r * 100.0 for r in rhos]
    ax.errorbar(x_pct, sm_mu, yerr=sm_sd, marker="s", linestyle="--", color=OKABE["orange"],
                lw=1.15, ms=3.2, capsize=1.2, label="Sort-Merge ($\\alpha_p$=0.15)")

    for ap in alphas:
        cfg = [r for r in sub50 if abs(r["alpha_p_target"] - ap) < 1e-6]
        pred_tau = cfg[0]["predicted_tau"]
        dl_mu, dl_sd = zip(*[mean_sd([r["delta_lookup_total_ms"] for r in cfg if abs(r["rho"] - rh) < 1e-9]) for rh in rhos])
        c = palette.get(round(ap, 2), OKABE["blue"])
        mk = markers.get(round(ap, 2), "o")
        ax.errorbar(x_pct, dl_mu, yerr=dl_sd, marker=mk, linestyle="-", color=c,
                    lw=1.1, ms=3.3, capsize=1.2, label=f"Delta-Lookup ($\\alpha_p$={ap:.2f})")
        ax.axvline(pred_tau * 100.0, color=c, linestyle=":", lw=0.85, alpha=0.85)

    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Update Ratio $\\rho = |\\Delta|/N$ (%)")
    ax.set_ylabel("Commit + Prove (ms)")
    ax.grid(True, which="both", linestyle="--", alpha=0.28)
    ax.legend(
        frameon=False, loc="lower center", bbox_to_anchor=(0.48, 1.01),
        ncol=2, fontsize=7.0, handlelength=1.25, columnspacing=0.65,
    )
    fig.subplots_adjust(left=0.19, right=0.975, top=0.79, bottom=0.20)
    save_multi(fig, fig_dir / "fig5_phase_transition")


def plot_fig6_pmv_and_stress(res_dir: Path, fig_dir: Path):
    p4 = res_dir / "exp4_pmv_reuse.json"
    p5s = res_dir / "exp5_scalability.json"
    p5m = res_dir / "exp5_max_deletion_stress.json"
    if not (p4.exists() and p5s.exists() and p5m.exists()):
        return
    d4 = json.loads(p4.read_text())
    d5s = json.loads(p5s.read_text())
    d5m = json.loads(p5m.read_text())
    pk = res_dir / "exp5_root_k_sweep.json"
    dk = json.loads(pk.read_text()) if pk.exists() else None

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.02, 1.92))

    # Panel (a): Real 1/2-join Static PMV Reuse (cold 1st batch vs. warm 2nd+ refresh)
    ms = sorted({r["batch_size"] for r in d4})
    x = np.arange(len(ms))
    w = 0.26
    none_mu, none_sd, pmv_b_mu, pmv_q_mu, pmv_t_sd, pmv_q_sd = [], [], [], [], [], []
    for m in ms:
        sub = [r for r in d4 if r["batch_size"] == m]
        mu1, s1 = mean_sd([r["no_reuse_prove_ms"] for r in sub])
        mub, _ = mean_sd([r["pmv_build_ms"] for r in sub])
        muq, sq = mean_sd([r["pmv_queries_ms"] for r in sub])
        _, st = mean_sd([r["pmv_total_ms"] for r in sub])
        none_mu.append(mu1); none_sd.append(s1)
        pmv_b_mu.append(mub); pmv_q_mu.append(muq); pmv_t_sd.append(st); pmv_q_sd.append(sq)
    ax1.bar(x - w, none_mu, w, yerr=none_sd, capsize=1.2, error_kw={"lw": 0.45},
            color=OKABE["orange"], edgecolor=OKABE["black"], lw=0.4, hatch="//", label="No Reuse")
    ax1.bar(x, pmv_b_mu, w, color=OKABE["purple"], edgecolor=OKABE["black"], lw=0.4, label="1st: Build")
    ax1.bar(x, pmv_q_mu, w, bottom=pmv_b_mu, yerr=pmv_t_sd, capsize=1.2, error_kw={"lw": 0.45},
            color=OKABE["veridelta"], edgecolor=OKABE["black"], lw=0.4, label="1st: +Queries")
    ax1.bar(x + w, pmv_q_mu, w, yerr=pmv_q_sd, capsize=1.2, error_kw={"lw": 0.45},
            color=OKABE["light"], edgecolor=OKABE["black"], lw=0.4, hatch="..", label="Warm Reuse")
    top_y = max(
        max(n + s for n, s in zip(none_mu, none_sd)),
        max(b + q + s for b, q, s in zip(pmv_b_mu, pmv_q_mu, pmv_t_sd)),
    )
    ax1.set_xticks(x); ax1.set_xticklabels([str(m) for m in ms])
    ax1.set_ylim(0, top_y * 1.24)
    ax1.text(0.03, 0.96, "2-join view at $m$=16\n(wins from 2nd run)",
             transform=ax1.transAxes, ha="left", va="top", fontsize=6.4,
             bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#D1D5DB", lw=0.45))
    ax1.set_xlabel("Concurrent Queries $m$\n(a) Multi-Query PMV Reuse", labelpad=3)
    ax1.set_ylabel("Prove Time (ms)")
    ax1.grid(axis="y", linestyle="--")
    ax1.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.48, 1.01), ncol=2, fontsize=6.9, handlelength=1.0, columnspacing=0.65)

    # Panel (b): Root-K O(uK) scaling sweep
    if dk:
        ks = sorted({r["root_k"] for r in dk})
        xk = np.arange(len(ks))
        ro = np.array([mean_sd([r["root_open_ms"] for r in dk if r["root_k"] == k])[0] for k in ks])
        so = np.array([mean_sd([r["slot_open_ms"] for r in dk if r["root_k"] == k])[0] for k in ks])
        lu = np.array([mean_sd([r["range_logup_ms"] for r in dk if r["root_k"] == k])[0] for k in ks])
        rf = np.array([mean_sd([r["root_ifft_ms"] for r in dk if r["root_k"] == k])[0] for k in ks])
        ax2.bar(xk, ro, width=0.56, color=OKABE["blue"], edgecolor=OKABE["black"], lw=0.4, label="Root Open")
        ax2.bar(xk, so, width=0.56, bottom=ro, color=OKABE["light"], edgecolor=OKABE["black"], lw=0.4, label="Slot Open")
        ax2.bar(xk, lu, width=0.56, bottom=ro + so, color=OKABE["veridelta"], edgecolor=OKABE["black"], lw=0.4, label="LogUp")
        ax2.bar(xk, rf, width=0.56, bottom=ro + so + lu, color=OKABE["purple"], edgecolor=OKABE["black"], lw=0.4, label="Root IFFT")
        ax2.set_xticks(xk)
        ax2.set_xticklabels([f"{k//1024}k" for k in ks])
        ax2.set_xlabel("Root Domain $K$ ($|\\Delta|$=96)\n(b) Directory Scaling vs. $K$", labelpad=3)
        ax2.set_ylabel("Latency (ms)")
        ax2.set_ylim(0, float(np.max(ro + so + lu + rf)) * 1.18)
        ax2.grid(axis="y", linestyle="--")
        ax2.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.48, 1.01), ncol=2, fontsize=6.9, handlelength=1.0, columnspacing=0.65)
    else:
        scs = sorted({r["scale_n"] for r in d5s})
        xs = np.arange(len(scs))
        ro = np.array([mean_sd([r["root_open_ms"] for r in d5s if r["scale_n"] == s])[0] for s in scs])
        lu = np.array([mean_sd([r["range_logup_ms"] for r in d5s if r["scale_n"] == s])[0] for s in scs])
        ax2.bar(xs, ro, width=0.56, color=OKABE["blue"], edgecolor=OKABE["black"], lw=0.4, label="Root Open")
        ax2.bar(xs, lu, width=0.56, bottom=ro, color=OKABE["veridelta"], edgecolor=OKABE["black"], lw=0.4, label="LogUp")
        ax2.set_xticks(xs); ax2.set_xticklabels([f"{s//1000}k" if s < 1_000_000 else "1M" for s in scs])
        ax2.set_xlabel("Base Table Size $N$"); ax2.set_ylabel("Latency (ms)")
        ax2.set_title("(b) Phase Breakdown vs. $N$", pad=24)

    # Panel (c): Live-group MAX(r.val) fallback cost benchmark
    hrs = sorted({r["extremum_hit_rate"] for r in d5m})
    hx = np.arange(len(hrs))
    ba = np.array([mean_sd([r["delta_prove_ms"] for r in d5m if abs(r["extremum_hit_rate"] - h) < 1e-6])[0] for h in hrs])
    fa = np.array([mean_sd([r.get("fallback_prove_ms", r.get("fallback_extra_ms", 0.0)) for r in d5m if abs(r["extremum_hit_rate"] - h) < 1e-6])[0] for h in hrs])
    tot_s = np.array([mean_sd([r["total_ms"] for r in d5m if abs(r["extremum_hit_rate"] - h) < 1e-6])[1] for h in hrs])
    ax3.bar(hx, ba, width=0.56, color=OKABE["blue"], edgecolor=OKABE["black"], lw=0.45, label="Incremental Base")
    ax3.bar(hx, fa, width=0.56, bottom=ba, yerr=tot_s, capsize=1.5, error_kw={"lw": 0.5},
            color=OKABE["orange"], edgecolor=OKABE["black"], lw=0.45, hatch="//", label="MAX Delete Fallback")
    ax3.set_xticks(hx); ax3.set_xticklabels([f"{int(h*100)}%" for h in hrs])
    ax3.set_ylim(0, float(np.max(ba + fa + tot_s)) * 1.18)
    ax3.set_xlabel("Deleted-Maximum Rate\n(c) MAX Delete Fallback", labelpad=3)
    ax3.set_ylabel("Latency (ms)")
    ax3.grid(axis="y", linestyle="--")
    ax3.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.48, 1.01), ncol=1, fontsize=7.0, handlelength=1.2)

    fig.subplots_adjust(left=0.085, right=0.992, top=0.80, bottom=0.27, wspace=0.31)
    save_multi(fig, fig_dir / "fig6_pmv_breakdown_stress")


def main():
    setup_rc()
    root = Path(__file__).resolve().parent.parent
    res_dir = root / "benchmarks" / "results"
    fig_dir = root / "paper" / "figures"
    plot_fig3_tpch_e2e(res_dir, fig_dir)
    plot_fig4_plan_flips(res_dir, fig_dir)
    plot_fig5_phase_transition(res_dir, fig_dir)
    plot_fig6_pmv_and_stress(res_dir, fig_dir)


if __name__ == "__main__":
    main()
