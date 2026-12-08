# 圖 1（問題圖，2026-12-07）。在 Ubuntu 執行：.venv/bin/python src/make_fig1_problem.py
# (a)(b) 2024 與 2026 五–六月逐時平均潮流；(c) 測試期中北走廊超限時數與兩種排程的充放電時段；
# (d) 北端 500 MW 電池在各小時增減的超載（兩走廊合計；常規排程 vs 最佳固定排程），讀 results/exp46b_conventional_decompose.json
import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Patch
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#666666",
                     "axes.labelcolor": "#191919", "xtick.color": "#666666", "ytick.color": "#666666", "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False})
C1, C2, C3 = "#257de0", "#f47230", "#00b894"
GREY = "#9c9c9c"; OUT = "manuscript/figs/"; import os; os.makedirs(OUT, exist_ok=True); L = 2460
X = pd.read_csv("results/dataset_v2/hourly.csv.gz", usecols=["date", "hour", "y_flow_CN", "y_flow_SC"], parse_dates=["date"])
D = json.load(open("results/exp46b_conventional_decompose.json"))
fig, ax = plt.subplots(2, 2, figsize=(7.2, 5.0))
ax = ax.ravel()
for k, (c, nm) in enumerate((("y_flow_CN", "Central→North"), ("y_flow_SC", "South→Central"))):
    a = ax[k]
    for yr, col in ((2024, GREY), (2026, C1)):
        g = X[(X.date.dt.year == yr) & X.date.dt.month.isin([5, 6])].groupby("hour")[c].mean()
        a.plot(g.index, g.values, color=col, lw=2, label=f"May–Jun {yr}")
    a.axhline(L, color="#191919", lw=0.8, ls=":"); a.axhline(-L, color="#191919", lw=0.8, ls=":"); a.axhline(0, color="#666666", lw=0.6)
    a.set_title(f"({'ab'[k]}) {nm} flow", fontsize=9, loc="left")
    a.set_xlabel("Hour of day"); a.set_xticks([0, 6, 12, 18, 23]); a.set_ylim(-3400, 3400)
    if k == 0:
        a.set_ylabel("Mean flow (MW; − = reverse)"); a.legend(loc="upper left", fontsize=7, handlelength=1.5)
    a.text(23, L + 120, "+2,460 MW", ha="right", fontsize=7, color="#666666"); a.text(23, -L - 380, "−2,460 MW", ha="right", fontsize=7, color="#666666")
T = X[(X.date >= "2026-02-01") & (X.date <= "2026-06-30")]
cnt = T.assign(e=(T.y_flow_CN.abs() > L)).groupby("hour").e.sum()
a = ax[2]; a.bar(cnt.index, cnt.values, color=C1, width=0.8)
top = cnt.max() * 1.45
def win(a, s, e, col, hatch, y0, y1):
    a.fill_between([s - 0.5, e - 0.5], y0, y1, color=col, alpha=0.25, lw=0, hatch=hatch)
fx = D["fixed|N"]["rule"]
win(a, fx[0], fx[0] + fx[2], C3, None, top * 0.86, top); win(a, fx[1], fx[1] + fx[2], C2, None, top * 0.86, top)
win(a, 10, 14, C3, "///", top * 0.70, top * 0.84); win(a, 17, 21, C2, "///", top * 0.70, top * 0.84)
a.text(23.6, top * 0.93, "best fixed", ha="right", fontsize=6.5); a.text(23.6, top * 0.77, "usual", ha="right", fontsize=6.5)
a.set_ylim(0, top); a.set_xticks([0, 6, 12, 18, 23]); a.set_xlabel("Hour of day")
a.set_ylabel("Hours with |flow| > 2,460 MW")
a.set_title("(c) Central→North exceedance, Feb–Jun 2026", fontsize=9, loc="left")
a.legend(handles=[Patch(color=C3, alpha=0.4, label="charge"), Patch(color=C2, alpha=0.4, label="discharge")], fontsize=7, loc="center right", bbox_to_anchor=(1.0, 0.42))
a = ax[3]; h = np.arange(24)
u = np.array(D["conventional|N"]["CN_by_hour"]) + np.array(D["conventional|N"]["SC_by_hour"])
f = np.array(D["fixed|N"]["CN_by_hour"]) + np.array(D["fixed|N"]["SC_by_hour"])
a.bar(h - 0.2, u, width=0.4, color=C2, label="usual routine: +" + f"{D['conventional|N']['delta_total']:.0f} MWh/day")
a.bar(h + 0.2, f, width=0.4, color=C3, label="best fixed: −" + f"{-D['fixed|N']['delta_total']:.0f} MWh/day")
a.axhline(0, color="#666666", lw=0.6); a.set_xticks([0, 6, 12, 18, 23]); a.set_xlabel("Hour of day")
a.set_ylabel("Change in exceedance (MWh/day)")
a.set_title("(d) Effect of a 500 MW North-end battery", fontsize=9, loc="left"); a.legend(fontsize=7, loc="lower right")
fig.tight_layout(); fig.savefig(OUT + "fig1_problem.pdf"); fig.savefig(OUT + "fig1_problem.png", dpi=200); plt.close(fig)
print(json.dumps({k: (v["delta_total"], v["rule"]) for k, v in D.items() if "|" in k and "impact" not in k}))
