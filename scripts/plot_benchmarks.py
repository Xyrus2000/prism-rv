"""Generate publication-grade 4-panel comparison figure for docs/NCM_RV_V9_MOE.md
directly from archived benchmark JSONs and the saved v9-moe checkpoint.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from prism_rv.backend import load_prism_rv_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate 4-panel PRISM-RV benchmark comparison figure.")
    parser.add_argument(
        "--backend",
        type=str,
        default="auto",
        choices=["auto", "numpy", "torch"],
        help="PRISM-RV compute core used to load the checkpoint (default: auto).",
    )
    args = parser.parse_args()

    bench = json.loads((REPO_ROOT / "checkpoints" / "benchmark_summary.json").read_text(encoding="utf-8"))
    v9 = bench["v9_moe"]
    v95 = bench["v95_cahk"]
    eng = load_prism_rv_checkpoint(REPO_ROOT / "checkpoints" / "prism_rv_v95_cahk.json", backend=args.backend)
    ew_raw = eng.model.expert_weights
    ew = ew_raw.detach().cpu().numpy() if hasattr(ew_raw, "detach") else np.asarray(ew_raw, dtype=np.float64)  # [3, 7]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=180)
    plt.rcParams.update({"font.size": 9})

    # === Panel A: 10-Year HARPS-N Solar Cycle 25 Held-Out Test RMS (2023-2025 Max) ===
    ax = axes[0, 0]
    models_a = [
        "SERVAL\n(15 ord)",
        "Geneva CCF\n(69 ord)",
        "v7-pure\n(7p lin)",
        "v9-moe\n(21p)",
        "v9.5 +CaHK\n(24p MoE)",
        "v6.5 Solar*\n(46p tuned)",
    ]
    vals_a = [2.567, 2.548, 2.507, v9["solar"]["test"], v95["solar"]["test"], 1.950]
    cols_a = ["#888888", "#4e79a7", "#76b7b2", "#e15759", "#d62728", "#2ca02c"]
    bars = ax.bar(models_a, vals_a, color=cols_a, edgecolor="#333333", linewidth=0.6)
    ax.axhline(2.567, color="#888888", ls="--", lw=0.8, alpha=0.7)
    ax.axhline(2.548, color="#4e79a7", ls=":", lw=0.9, alpha=0.8)
    for b, v in zip(bars, vals_a):
        ax.text(b.get_x() + b.get_width() / 2.0, v + 0.025, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold" if v <= 2.25 else "normal")
    ax.set_ylim(1.70, 2.75)
    ax.set_ylabel("Held-Out Solar Cycle 25 Max RMS [m/s]")
    ax.set_title("A. 10-Year HARPS-N Solar Cycle (2023–2025 Held-Out Test)")
    ax.tick_params(axis="x", labelsize=7.5)
    ax.grid(axis="y", alpha=0.25)

    # === Panel B: 12 Held-Out Quiet HARPS Standards (SERVAL vs v9-moe) ===
    ax = axes[0, 1]
    q_det = sorted(v9["quiet"]["details"], key=lambda r: r["serval_rms"])
    q_names = [r["star_id"].replace("_", " ") for r in q_det]
    q_s = [r["serval_rms"] for r in q_det]
    q_9 = [r["v9_rms"] for r in q_det]
    y = np.arange(len(q_names))
    h = 0.36
    ax.barh(y + h / 2, q_s, height=h, color="#999999", label=f"SERVAL (med={v9['quiet']['serval']:.3f} m/s)")
    ax.barh(y - h / 2, q_9, height=h, color="#d62728", label=f"PRISM-RV v9-moe (med={v9['quiet']['v9_moe']:.3f} m/s)")
    ax.set_yticks(y)
    ax.set_yticklabels(q_names, fontsize=7.8)
    ax.set_xlabel("Held-Out Test RV RMS [m/s]")
    ax.set_title("B. 12 Held-Out Quiet HARPS Standards (Zero-Shot)")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(axis="x", alpha=0.25)

    # === Panel C: 6 100%-Unseen Real HARPS Exoplanet Hosts ===
    ax = axes[1, 0]
    h_v9 = {r["star_id"]: r for r in v9["hosts"]["details"]}
    h_v95 = {r["star_id"]: r for r in v95["hosts"]["details"]}
    h_order = ["HD_10180", "HD_69830", "HD_40307", "HD_157172", "HD114853", "HD38858"]
    h_labels = ["HD 10180", "HD 69830", "HD 40307", "HD 157172", "HD 114853", "HD 38858"]
    x = np.arange(len(h_order))
    w = 0.26
    s_vals = [h_v9[k]["serval_resid"] for k in h_order]
    m_vals = [h_v9[k]["v9_resid"] for k in h_order]
    m95_vals = [h_v95[k]["v95_resid"] for k in h_order]
    ax.bar(x - w, s_vals, width=w, color="#999999", label="SERVAL")
    ax.bar(x, m_vals, width=w, color="#e15759", label="PRISM-RV v9-moe (21p)")
    ax.bar(x + w, m95_vals, width=w, color="#d62728", label="PRISM-RV v9.5 (+Ca II H&K, 24p)")
    ax.set_xticks(x)
    ax.set_xticklabels(h_labels, fontsize=8.2)
    ax.set_ylabel("Post-Planet Residual RMS [m/s]")
    ax.set_title("C. 6 Unseen Real HARPS Exoplanet Hosts (vs. SERVAL)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    # === Panel D: Learned Physics Inside the 3 Spectral-Type Experts (v9.5 +Ca II H&K) ===
    ax = axes[1, 1]
    f_labels = ["Chrom\nSlope", "Mean\nDepth", "Mean\nFWHM", "Mean\nBIS", "v_shal\n-v_deep", "Core\nFill-In", "Ca II H&K\nRel. S"]
    xf = np.arange(len(f_labels))
    wf = 0.26
    ax.bar(xf - wf, ew[0], width=wf, color="#4e79a7", label="F-star Expert (z = -1)")
    ax.bar(xf, ew[1], width=wf, color="#d62728", label="G/Sun Expert (z = 0)")
    ax.bar(xf + wf, ew[2], width=wf, color="#f28e2b", label="K-dwarf Expert (z = +1)")
    ax.axhline(0.0, color="k", lw=0.8)
    ax.set_xticks(xf)
    ax.set_xticklabels(f_labels, fontsize=7.4)
    ax.set_ylabel("Learned Linear Weight")
    ax.set_title("D. Learned Spectral-Type Expert Weights (v9.5 +Ca II H&K, 24p)")
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(axis="y", alpha=0.25)

    plt.suptitle("PRISM-RV v9.5 (+Ca II H&K) & v9-moe: Bounded-Gate Mixture of Linear Experts — Multi-Benchmark Comparison", fontsize=11.5, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.965])
    out = Path("docs/figures/prism_rv_benchmarks.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved publication figure -> {out}", flush=True)


if __name__ == "__main__":
    main()
