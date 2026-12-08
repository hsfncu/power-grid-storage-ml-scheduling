# 圖 4（2026-12-08）：儲能功率—效益曲線（測試期，H=4 h）。在 Ubuntu 執行：.venv/bin/python src/make_fig4_capacity.py
# 來源：results/exp44_capacity_test_summary.json（src/44_capacity_curve.py 的輸出）。
# (a)(b) 北／南端每日超限削減量（完美預知、SAA、最佳固定排程）隨功率變化；(c) 完美預知下每增加 1 MW 的邊際削減量（相鄰功率間的差分）。
import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#666666",
                     "axes.labelcolor": "#191919", "xtick.color": "#666666", "ytick.color": "#666666", "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False})
C1, C2, C3, C4 = "#257de0", "#f47230", "#00b894", "#f2a600"; GREY = "#9c9c9c"; OUT = "manuscript/figs/"; import os; os.makedirs(OUT, exist_ok=True)
R = json.load(open("results/exp44_capacity_test_summary.json"))["curve"]
P = np.array(sorted({int(k.split("|")[0]) for k in R}))
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.6))
for k, end in enumerate("NS"):
    a = ax[k]
    for pol, col, ls, mk, lab in (("perfect", GREY, "--", "s", "Perfect foresight"), ("SAA", C1, "-", "o", "Proposed (SAA, $S=100$)"),
                                  ("fixed", C2, "-", "^", "Best fixed (re-tuned)")):
        a.plot(P, [R[f"{p}|{end}"][f"red_{pol}"] for p in P], ls, marker=mk, color=col, lw=2 if pol != "perfect" else 1.4, ms=4, label=lab)
    a.axvline(500, color="#191919", lw=0.8, ls=":"); a.text(520, 80, "500 MW", fontsize=7, color="#666666")
    a.set_title(f"({'ab'[k]}) {'North' if end == 'N' else 'South'} end", fontsize=9, loc="left")
    a.set_xlabel("Storage power (MW), 4 h"); a.set_xticks([0, 1000, 2000]); a.set_xticks([500, 1500], minor=True); a.set_ylim(0, 2700)
    if k == 0: a.set_ylabel("Exceedance reduction (MWh/day)"); a.legend(loc="upper left", fontsize=6.5)
a = ax[2]
for end, col, mk in (("N", C3, "o"), ("S", C4, "s")):
    red = np.array([0] + [R[f"{p}|{end}"]["red_perfect"] for p in P]); pp = np.concatenate([[0], P])
    mid = (pp[1:] + pp[:-1]) / 2; a.plot(mid, np.diff(red) / np.diff(pp), "-", marker=mk, color=col, lw=2, ms=4, label=f"{'North' if end == 'N' else 'South'} end")
a.axvline(500, color="#191919", lw=0.8, ls=":")
a.set_title("(c) Marginal reduction", fontsize=9, loc="left"); a.set_xlabel("Storage power (MW), 4 h")
a.set_ylabel("MWh/day per added MW"); a.set_xticks([0, 1000, 2000]); a.set_xticks([500, 1500], minor=True); a.set_ylim(0, 2.0); a.legend(loc="lower left", fontsize=6.5)
fig.tight_layout(); fig.savefig(OUT + "fig4_capacity.pdf"); fig.savefig(OUT + "fig4_capacity.png", dpi=200); plt.close(fig)
print("ok")
