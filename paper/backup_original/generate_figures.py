"""Generate 4 publication-grade ACL vector PDF figures (+ PNG previews) from verified NB10/11/12 results."""
from __future__ import annotations

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

OUT_DIR = Path(__file__).resolve().parent / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PREVIEW_DIR = Path(r"C:\Users\29808\.gemini\antigravity\brain\fa06a2a7-914a-40c5-84e5-d3edd64a7ffb\scratch\fig_previews")
PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

# Clean ACL academic styling (Times-compatible serif/sans, muted Okabe-Ito-inspired palette)
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.0,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 200,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.06,
})

C_NAVY = "#1B365D"
C_TEAL = "#00798C"
C_CORAL = "#D1495B"
C_AMBER = "#EDAE49"
C_SLATE = "#6C7A89"
C_LIGHT = "#D9E2EC"
C_PURPLE = "#5B4B8A"
C_GREEN = "#2E7D32"


def save_both(fig: plt.Figure, stem: str) -> None:
    fig.savefig(OUT_DIR / f"{stem}.pdf", format="pdf")
    fig.savefig(PREVIEW_DIR / f"{stem}.png", format="png", dpi=180)
    plt.close(fig)
    print(f"Saved {stem}.pdf (+ preview PNG)")


# ---------------------------------------------------------------------------
# Figure 1: Unified Proactive Framework & Diagnostic Ablation Axes
# ---------------------------------------------------------------------------
def make_fig1_framework() -> None:
    fig, ax = plt.subplots(figsize=(10.4, 3.35))
    ax.set_xlim(0, 10.4)
    ax.set_ylim(0, 3.35)
    ax.axis("off")

    def draw_box(x, y, w, h, title, body, fc="#F7F9FC", ec=C_NAVY, title_color=C_NAVY, lw=1.3):
        box = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.06,rounding_size=0.10",
            facecolor=fc, edgecolor=ec, linewidth=lw,
        )
        ax.add_patch(box)
        ax.text(x + w / 2, y + h - 0.24, title, ha="center", va="top",
                fontsize=9.0, fontweight="bold", color=title_color)
        ax.text(x + w / 2, y + h - 0.56, body, ha="center", va="top",
                fontsize=7.8, color="#222222", linespacing=1.32)

    def draw_arrow(x1, y1, x2, y2, color=C_NAVY, rad=0.0, ls="-"):
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2),
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=5.5,head_width=3.2",
            color=color, linewidth=1.35, linestyle=ls,
        )
        ax.add_patch(arr)

    # Top banner label
    ax.text(5.2, 3.24, "Evaluated Three-Stage Proactive Intervention Framework & Ablation Probes",
            ha="center", va="top", fontsize=10.2, fontweight="bold", color="#111111")

    # Box 0: Input Stream
    draw_box(
        0.15, 0.95, 1.75, 1.92,
        "Input Context",
        "Group-Chat History\n(When2Speak)\n\nor Multi-Thread\nSlack Snapshot\n(Official-8 / PM-Hard)",
        fc="#F2F4F8", ec=C_SLATE, title_color="#2C3E50",
    )

    # Box 1: Stage 1
    draw_box(
        2.28, 0.95, 2.25, 1.92,
        "Stage 1: Triage & Slate",
        "Per-message decision-change\ntriage & recency skill priors\n\nBalanced Evidence Slate\n(-41.6% prompt tokens)\n+ Stage-1.5 Read-Only Recon\n(enterprise tools only)",
        fc="#EEF7F9", ec=C_TEAL, title_color=C_TEAL,
    )

    # Box 2: Stage 2
    draw_box(
        4.92, 0.95, 2.48, 1.92,
        "Stage 2: Gating & Calibration",
        "Modular Scoring Probes:\n• Single-Gate / ProACT / Combined\n• Advocate-Only / Skeptic-Only\n• Parallel vs. Seq. Adv→Skep\n\nMargin: $\\Delta = s_{\\mathrm{adv}} - \\lambda\\, s_{\\mathrm{skep}}$\nEqual Val Calibration + Platt",
        fc="#FFF8EB", ec="#B87300", title_color="#8C5400",
    )

    # Box 3: Stage 3
    draw_box(
        7.80, 0.95, 2.45, 1.92,
        "Stage 3: Execution & Audit",
        "If $\\Delta < \\tau$: SILENT (0 writes)\nElse: Draft / Tool Execution\n\nOptional Pre-Delivery\nSkeptic-Auditor Probe:\nAPPROVE / REVISE / VETO\n(tested vs. Solo Executor)",
        fc="#FDF1F3", ec=C_CORAL, title_color=C_CORAL,
    )

    draw_arrow(1.96, 1.91, 2.22, 1.91, color=C_SLATE)
    draw_arrow(4.59, 1.91, 4.86, 1.91, color=C_TEAL)
    draw_arrow(7.46, 1.91, 7.74, 1.91, color="#B87300")

    # Bottom diagnostic summary strip
    strip = FancyBboxPatch(
        (0.15, 0.12), 10.10, 0.62,
        boxstyle="round,pad=0.04,rounding_size=0.08",
        facecolor="#F8F9FA", edgecolor="#CBD5E1", linewidth=1.0,
    )
    ax.add_patch(strip)
    ax.text(
        5.20, 0.43,
        "Empirical Isolation Protocol:  (1) Equal 200-turn validation calibration for all timing baselines   |   "
        "(2) Unified cross-family Blinded Dual-Judge (gpt-5.4 + DeepSeek-V4.1-Flash)\n"
        "(3) Direct vs. Prompt-Matched Direct controls in enterprise sandboxes   |   "
        "(4) Paired Bootstrap / Exact Permutation + Holm-Bonferroni FWER control",
        ha="center", va="center", fontsize=7.15, color="#334155", linespacing=1.38,
    )

    save_both(fig, "fig1_framework")


# ---------------------------------------------------------------------------
# Figure 2: When2Speak FIR-MIR Pareto Frontier + AUPRC vs Cost
# ---------------------------------------------------------------------------
def make_fig2_w2s_pareto_cost() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.85), gridspec_kw={"width_ratios": [1.12, 1.0]})

    # --- Panel (a): FIR-MIR Pareto Frontier on gpt-5.6-terra ---
    pareto_fir = [0.033, 0.1365, 0.2085, 0.4477]
    pareto_mir = [0.747, 0.5422, 0.4699, 0.2651]
    ax1.plot(
        pareto_fir, pareto_mir, "-o", color=C_NAVY, linewidth=2.2, markersize=6.5,
        label="DIAL-Collab Pareto (gpt-5.6-terra)", zorder=4,
    )
    # Highlight calibrated point vs matched-FIR points
    ax1.annotate("Val-Cal.\n(0.033, 0.747)\nF1=0.637", (0.033, 0.747),
                 xytext=(0.06, 0.79), fontsize=7.6, color=C_NAVY, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=0.8))
    ax1.annotate("Matched FIR\n(0.136, 0.542)\nF1=0.634", (0.1365, 0.5422),
                 xytext=(0.175, 0.555), fontsize=7.5, color=C_NAVY,
                 arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=0.8))
    ax1.annotate("(0.208, 0.470)", (0.2085, 0.4699), xytext=(0.235, 0.465), fontsize=7.3, color=C_NAVY)
    ax1.annotate("(0.448, 0.265)", (0.4477, 0.2651), xytext=(0.315, 0.195), fontsize=7.3, color=C_NAVY,
                 arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=0.8))

    # Baselines on gpt-5.6-terra
    refs = [
        ("B0 Direct (terra)", 0.513, 0.313, "X", C_CORAL, (0.405, 0.365)),
        ("B1 Single-Gate (terra)", 0.116, 0.755, "s", C_SLATE, (0.145, 0.755)),
        ("B2 ProACT (terra)", 0.160, 0.683, "^", C_AMBER, (0.205, 0.695)),
        ("A4 Combined (terra)", 0.135, 0.683, "v", C_PURPLE, (0.015, 0.630)),
        ("A4 Advocate-Only (terra)", 0.114, 0.602, "D", C_TEAL, (0.010, 0.525)),
        ("When2Speak SFT+RL (8B)*", 0.059, 0.514, "*", C_GREEN, (0.015, 0.425)),
        ("GPT-4o Zero-Shot*", 0.448, 0.251, "P", "#555555", (0.315, 0.265)),
    ]
    for lbl, fx, my, mk, col, txt_xy in refs:
        ms = 110 if mk == "*" else 58
        ax1.scatter([fx], [my], marker=mk, s=ms, color=col, edgecolors="white", linewidths=0.6, zorder=5, label=lbl)

    # Clean direct annotations for key baselines
    ax1.annotate("B0 Direct\n(0.513, 0.313)", (0.513, 0.313), xytext=(0.415, 0.395),
                 fontsize=7.3, color=C_CORAL, arrowprops=dict(arrowstyle="->", color=C_CORAL, lw=0.75))
    ax1.annotate("SFT+RL 8B*", (0.059, 0.514), xytext=(0.012, 0.430),
                 fontsize=7.3, color=C_GREEN, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=0.75))
    ax1.annotate("B2 ProACT", (0.160, 0.683), xytext=(0.195, 0.635),
                 fontsize=7.3, color="#9C6B00", arrowprops=dict(arrowstyle="->", color="#9C6B00", lw=0.75))
    ax1.annotate("Advocate-Only", (0.114, 0.602), xytext=(0.010, 0.618),
                 fontsize=7.3, color=C_TEAL, arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.75))

    ax1.set_xlabel("False Interruption Rate (FIR) $\\downarrow$")
    ax1.set_ylabel("Missed Intervention Rate (MIR) $\\downarrow$")
    ax1.set_title("(a) FIR–MIR Pareto Frontier (gpt-5.6-terra, N=2,000)")
    ax1.set_xlim(-0.01, 0.56)
    ax1.set_ylim(0.15, 0.92)
    ax1.grid(True, linestyle="--", alpha=0.30)
    ax1.legend(loc="upper right", fontsize=6.9, ncol=1, frameon=True, framealpha=0.94, handletextpad=0.35)

    # --- Panel (b): AUPRC vs Cost per 1k Turns (log-x) ---
    mini_pts = [
        ("B0", 0.18, 0.165, 0.581),
        ("SC@3", 0.53, 0.200, 0.591),
        ("B1", 0.23, 0.193, 0.538),
        ("ProACT", 0.36, 0.164, 0.536),
        ("Comb", 3.67, 0.170, 0.555),
        ("Skep", 3.80, 0.208, 0.576),
        ("Adv", 3.85, 0.287, 0.618),
        ("Collab", 3.97, 0.298, 0.592),
        ("Par", 4.45, 0.309, 0.610),
    ]
    terra_pts = [
        ("B0", 1.40, 0.149, 0.447),
        ("B1", 1.30, 0.226, 0.563),
        ("ProACT", 2.02, 0.191, 0.563),
        ("Comb", 6.10, 0.222, 0.581),
        ("Adv", 6.74, 0.318, 0.630),
        ("Collab", 8.54, 0.351, 0.637),
    ]

    ax2.scatter([p[1] for p in mini_pts], [p[2] for p in mini_pts],
                s=52, color=C_TEAL, marker="o", alpha=0.88, edgecolors="white", lw=0.6, label="gpt-5.4-mini", zorder=4)
    ax2.scatter([p[1] for p in terra_pts], [p[2] for p in terra_pts],
                s=64, color=C_NAVY, marker="D", alpha=0.92, edgecolors="white", lw=0.6, label="gpt-5.6-terra", zorder=5)

    # Custom clean offsets to prevent any overlapping labels
    mini_offsets = {
        "B0": (-16, -12), "SC@3": (4, 5), "B1": (4, 4), "ProACT": (4, -10),
        "Comb": (-18, -12), "Skep": (-26, 2), "Adv": (-24, -10), "Collab": (-28, 4), "Par": (5, 4),
    }
    terra_offsets = {
        "B0": (5, -10), "B1": (-16, 6), "ProACT": (5, -4),
        "Comb": (5, -4), "Adv": (5, -2), "Collab": (-32, 6),
    }
    for lbl, cx, ay, _ in mini_pts:
        dx, dy = mini_offsets[lbl]
        ax2.annotate(lbl, (cx, ay), xytext=(dx, dy), textcoords="offset points", fontsize=7.2, color=C_TEAL)
    for lbl, cx, ay, _ in terra_pts:
        dx, dy = terra_offsets[lbl]
        ax2.annotate(lbl, (cx, ay), xytext=(dx, dy), textcoords="offset points", fontsize=7.4, color=C_NAVY, fontweight="bold")

    ax2.set_xscale("log")
    ax2.set_xlabel("Uncached Inference Cost ($\\$/1\\text{k}$ turns, log scale)")
    ax2.set_ylabel("Precision–Recall Area (AUPRC) $\\uparrow$")
    ax2.set_title("(b) Ranking Quality vs. Inference Cost (When2Speak)")
    ax2.set_xlim(0.12, 13.5)
    ax2.set_ylim(0.12, 0.39)
    ax2.grid(True, which="both", linestyle="--", alpha=0.25)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92)

    fig.tight_layout(w_pad=2.0)
    save_both(fig, "fig2_w2s_pareto_cost")


# ---------------------------------------------------------------------------
# Figure 3: Cross-Family & Cross-Generation Generalization (6 models)
# ---------------------------------------------------------------------------
def make_fig3_cross_family() -> None:
    models = [
        "gpt-5.6-terra\n(N=400)",
        "gpt-4o\n(N=400)",
        "DeepSeek-V4.1\n(N=400)",
        "GLM-5.3-flash\n(N=400)",
        "gpt-4.1-mini*\n(N=2000)",
        "gpt-4.1*\n(N=2000)",
    ]
    direct_f1 = [0.432, 0.486, 0.571, 0.608, 0.400, 0.577]
    dial_f1 = [0.648, 0.679, 0.637, 0.648, 0.613, 0.646]
    sig = ["***", "***", "n.s.", "n.s.", "***", "***"]

    direct_fir = [0.542, 0.000, 0.258, 0.169, 0.598, 0.071]
    dial_fir = [0.034, 0.086, 0.011, 0.034, 0.045, 0.082]

    x = np.arange(len(models))
    w = 0.36

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.55))

    b1 = ax1.bar(x - w / 2, direct_f1, width=w, color="#B0BEC5", edgecolor="white", label="Direct Chat (B0)")
    b2 = ax1.bar(x + w / 2, dial_f1, width=w, color=C_NAVY, edgecolor="white", label="Calibrated DIAL-Collab")
    for i, (d, o, s) in enumerate(zip(direct_f1, dial_f1, sig)):
        ax1.text(x[i] - w / 2, d + 0.012, f"{d:.2f}", ha="center", va="bottom", fontsize=7.2, color="#455A64")
        ax1.text(x[i] + w / 2, o + 0.012, f"{o:.2f}\n{s}", ha="center", va="bottom", fontsize=7.3,
                 color=C_NAVY, fontweight="bold")
    ax1.axvline(3.5, color="#90A4AE", linestyle=":", linewidth=1.1)
    ax1.text(4.5, 0.855, "Legacy Ref.", ha="center", fontsize=7.6, style="italic", color="#546E7A")
    ax1.set_xticks(x)
    ax1.set_xticklabels(models, fontsize=7.6)
    ax1.set_ylabel("Macro F1 $\\uparrow$")
    ax1.set_ylim(0.0, 0.92)
    ax1.set_title("(a) Macro F1 Across 5 Model Families")
    ax1.grid(True, axis="y", linestyle="--", alpha=0.28)
    ax1.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.94, fontsize=7.5)

    ax2.bar(x - w / 2, direct_fir, width=w, color=C_CORAL, alpha=0.85, edgecolor="white", label="Direct Chat FIR")
    ax2.bar(x + w / 2, dial_fir, width=w, color=C_TEAL, edgecolor="white", label="Calibrated DIAL-Collab FIR")
    for i, (d, o) in enumerate(zip(direct_fir, dial_fir)):
        ax2.text(x[i] - w / 2, d + 0.015, f"{d:.2f}", ha="center", va="bottom", fontsize=7.2, color=C_CORAL)
        ax2.text(x[i] + w / 2, o + 0.015, f"{o:.2f}", ha="center", va="bottom", fontsize=7.2, color=C_TEAL, fontweight="bold")
    ax2.axvline(3.5, color="#90A4AE", linestyle=":", linewidth=1.1)
    ax2.text(4.5, 0.725, "Legacy Ref.", ha="center", fontsize=7.6, style="italic", color="#546E7A")
    ax2.set_xticks(x)
    ax2.set_xticklabels(models, fontsize=7.6)
    ax2.set_ylabel("False Interruption Rate (FIR) $\\downarrow$")
    ax2.set_ylim(0.0, 0.80)
    ax2.set_title("(b) Speak-Bias Mitigation Across Model Families")
    ax2.grid(True, axis="y", linestyle="--", alpha=0.28)
    ax2.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.94, fontsize=7.5)

    fig.tight_layout(w_pad=2.0)
    save_both(fig, "fig3_cross_family")


# ---------------------------------------------------------------------------
# Figure 4: Enterprise Realism Gap (Official-8 vs PM-Hard) + Ablation Breakdown
# ---------------------------------------------------------------------------
def make_fig4_enterprise_realism() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.85), gridspec_kw={"width_ratios": [1.08, 1.0]})

    # --- Panel (a): Cross-Tier Scaling & Benchmark Realism Gap ---
    tiers = ["gpt-5.4-mini", "gpt-5.4", "gpt-5.6-terra"]
    x = np.arange(len(tiers))
    w = 0.25

    pmh_b0 = [2.578, 4.266, 4.516]
    pmh_pm = [2.891, 4.891, 4.891]
    pmh_dial = [7.344, 7.609, 7.641]

    off_b0 = [2.625, 4.125, 3.375]
    off_dial = [3.875, 3.750, 5.625]

    ax1.bar(x - w, pmh_b0, width=w, color="#CFD8DC", edgecolor="white", label="PM-Hard: B0 Direct")
    ax1.bar(x, pmh_pm, width=w, color="#90A4AE", edgecolor="white", label="PM-Hard: Prompt-Matched")
    ax1.bar(x + w, pmh_dial, width=w, color=C_NAVY, edgecolor="white", label="PM-Hard: DIAL-Collab Full")

    # Overlay Official-8 scores as distinct markers/lines to highlight the realism gap
    ax1.plot(x + w, off_dial, "--o", color=C_CORAL, linewidth=1.8, markersize=6.5,
             label="Official-8: DIAL-Collab Full", zorder=6)
    ax1.plot(x - w, off_b0, ":s", color="#8D6E63", linewidth=1.5, markersize=5.5,
             label="Official-8: B0 Direct", zorder=6)

    for i in range(len(tiers)):
        ax1.text(x[i] + w, pmh_dial[i] + 0.16, f"{pmh_dial[i]:.2f}**", ha="center", va="bottom",
                 fontsize=7.6, fontweight="bold", color=C_NAVY)
        y_b0_off = pmh_b0[i] + (0.28 if i == 2 else 0.16)
        ax1.text(x[i] - w, y_b0_off, f"{pmh_b0[i]:.2f}", ha="center", va="bottom",
                 fontsize=7.1, color="#546E7A")
        y_off = off_dial[i] + (0.32 if i != 1 else -0.68)
        off_str = f"{off_dial[i] + 1e-6:.2f}"
        ax1.text(x[i] + w + 0.03, y_off, off_str, ha="center", va="bottom",
                 fontsize=7.5, fontweight="bold", color=C_CORAL)

    ax1.set_xticks(x)
    ax1.set_xticklabels(tiers, fontsize=8.8)
    ax1.set_ylabel("Dual-Judge Overall Score (0–10) $\\uparrow$")
    ax1.set_ylim(0, 10.6)
    ax1.set_title("(a) Enterprise Scaling & Realism Gap (PM-Hard vs. Official-8)")
    ax1.grid(True, axis="y", linestyle="--", alpha=0.28)
    ax1.legend(loc="upper center", fontsize=6.9, ncol=2, frameon=True, framealpha=0.94, columnspacing=0.8)

    # --- Panel (b): Component Ablations & Online Adaptation on gpt-5.4 (PM-Hard) ---
    labels = [
        "B0 Direct",
        "Reflexion [Direct base]",
        "B0 Prompt-Matched",
        "A7 w/o Skill Routing",
        "DB-CSE [DIAL base]",
        "DIAL w/o Stage-3 Audit",
        "DIAL-Collab Full (v0)",
        "A4 Skeptic-Only Gate",
    ]
    scores = [4.266, 4.859, 4.891, 6.969, 7.203, 7.328, 7.609, 8.438]
    colors = [
        "#B0BEC5", "#D7A1A6", "#90A4AE",
        "#64B5F6", "#80CBC4", "#4A90E2", C_NAVY, C_TEAL,
    ]
    y = np.arange(len(labels))
    ax2.barh(y, scores, color=colors, height=0.62, edgecolor="white")
    for yi, sc in zip(y, scores):
        ax2.text(sc + 0.14, yi, f"{sc:.2f}", va="center", ha="left", fontsize=7.8,
                 fontweight="bold" if sc >= 7.5 else "normal", color="#222222")

    ax2.axhline(2.5, color="#90A4AE", linestyle="--", linewidth=0.9)
    ax2.text(9.45, 1.0, "Direct\nBase", ha="right", va="center", fontsize=7.4, style="italic", color="#546E7A")
    ax2.text(9.45, 5.2, "DIAL\nBase", ha="right", va="center", fontsize=7.4, style="italic", color=C_NAVY)

    ax2.set_yticks(y)
    ax2.set_yticklabels(labels, fontsize=8.0)
    ax2.set_xlabel("Dual-Judge Overall Score (0–10) $\\uparrow$")
    ax2.set_xlim(0, 9.7)
    ax2.set_title("(b) Component Ablation & Online Study (gpt-5.4, PM-Hard)")
    ax2.grid(True, axis="x", linestyle="--", alpha=0.28)

    fig.tight_layout(w_pad=2.0)
    save_both(fig, "fig4_enterprise_realism")


if __name__ == "__main__":
    make_fig1_framework()
    make_fig2_w2s_pareto_cost()
    make_fig3_cross_family()
    make_fig4_enterprise_realism()
    print("All 4 ACL figures generated cleanly!")
