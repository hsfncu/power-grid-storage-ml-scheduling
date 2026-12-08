# 圖 3（2026-12-08）：評估期結果。在 Ubuntu 執行：.venv/bin/python src/make_fig3_evaluation.py
# 來源：results/final_v6_test_report.json（各政策價值捕獲）與 results/final_v6_sens_report.json（替代設定的差值與 7 天區塊 95% CI）。
import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#666666",
                     "axes.labelcolor": "#191919", "xtick.color": "#666666", "ytick.color": "#666666", "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False})
C1, C2, C3, C4 = "#257de0", "#f47230", "#00b894", "#f2a600"
OUT = "manuscript/figs/"; import os; os.makedirs(OUT, exist_ok=True)
rep = json.load(open("results/final_v6_test_report.json")); sens = json.load(open("results/final_v6_sens_report.json"))
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.1), gridspec_kw=dict(width_ratios=[1.25, 1]))
pols = [("SAA", "Proposed (SAA)", C1), ("fixed", "Best fixed schedule", C2), ("LP_int80", "Interval-robust LP", C3), ("LP_point", "Point-forecast LP", C4)]
groups = [(p, e) for p in ("全期", "2-4月", "5-6月") for e in ("N", "S")]
lab = {"全期": "Feb–Jun", "2-4月": "Feb–Apr", "5-6月": "May–Jun"}
x = np.arange(len(groups)); w = 0.2
for j, (k, nm, col) in enumerate(pols):
    v = [rep[f"{p}|{e}"][k] for p, e in groups]
    ax[0].bar(x + (j - 1.5) * w, v, w * 0.92, color=col, label=nm)
for xi, (p, e) in zip(x, groups):
    ax[0].text(xi - 1.5 * w, rep[f"{p}|{e}"]["SAA"] + 1, f"{rep[f'{p}|{e}']['SAA']:.0f}", ha="center", fontsize=6.5, color="#191919")
ax[0].set_xticks(x); ax[0].set_xticklabels([f"{lab[p]}\n{e}" for p, e in groups], fontsize=7)
ax[0].set_ylabel("Value captured (%)"); ax[0].set_ylim(0, 100); ax[0].set_title("(a) Main case, 500 MW, 4 h (N/S = North/South end)", fontsize=8.5, loc="left")
fig.legend(*ax[0].get_legend_handles_labels(), fontsize=7, ncol=4, loc="upper left", bbox_to_anchor=(0.02, 1.0))
cfg = [("main", "Main (500 MW, 4 h)"), ("P250", "250 MW"), ("P1000", "1,000 MW"), ("H2", "2 h"), ("H6", "6 h"), ("RTE85", "Efficiency 0.85"),
       ("RTE92", "Efficiency 0.92"), ("L2000", "L = 2,000 MW"), ("L3000", "L = 3,000 MW"), ("compB", "Compensation B"), ("compEq", "Equal compensation")]
y = np.arange(len(cfg))[::-1]
for j, (end, col, off) in enumerate((("N", C1, 0.17), ("S", C2, -0.17))):
    m = np.array([sens[f"{c}|{end}"]["diff"] for c, _ in cfg]); ci = np.array([sens[f"{c}|{end}"]["ci7"] for c, _ in cfg])
    ax[1].errorbar(m, y + off, xerr=[m - ci[:, 0], ci[:, 1] - m], fmt="o", color=col, ms=4, lw=1.2, capsize=0, label="North end" if end == "N" else "South end")
ax[1].axvline(0, color="#191919", lw=0.8); ax[1].set_yticks(y); ax[1].set_yticklabels([c[1] for c in cfg], fontsize=7)
ax[1].set_xlabel("SAA − best fixed (MWh/day)"); ax[1].set_title("(b) Alternative settings", fontsize=9, loc="left"); ax[1].legend(fontsize=7, loc="center left")
fig.tight_layout(rect=(0, 0, 1, 0.92)); fig.savefig(OUT + "fig3_evaluation.pdf"); fig.savefig(OUT + "fig3_evaluation.png", dpi=200); plt.close(fig)
print("ok")
