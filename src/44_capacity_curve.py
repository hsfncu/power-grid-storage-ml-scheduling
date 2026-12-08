# 容量—效益曲線（2026-12-02，回應「為什麼是 500 MW」）。
#   1) 超限規模統計（不需模型）：超限時段超出門檻多少 MW、每日超限能量多少 MWh，對照 500 MW／2,000 MWh。
#   2) 功率掃描 P ∈ {125,…,2000} MW（H=4 h，其餘同主設定）：none／perfect／fixed（用 trd 重挑）／SAA（凍結方法，dev S=30、test S=100）。
#      凍結的方法與參數不變，只改功率，性質同既有 250／1000 MW 敏感度；不用來挑任何東西。250／500／1000 須重現 final_v6_sens_report。
# 用法：.venv/bin/python src/44_capacity_curve.py <dev|test>
import sys, json, time, numpy as np, pandas as pd
sys.argv = [sys.argv[0], "small", "core", sys.argv[1] if len(sys.argv) > 1 else "test"]
import importlib.util
spec = importlib.util.spec_from_file_location("e43", "src/43_decision_experiments.py"); e43 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e43)                      # builds FOLD for the main config only (fixed rule for main)
from multiprocessing import Pool
MODE = e43.MODE; Y, DIDX, T = e43.Y, e43.DIDX, e43.T
PGRID = [125, 250, 375, 500, 750, 1000, 1500, 2000]
CFG = {P: {**e43.MAIN, "P": P} for P in PGRID}
S = 100 if MODE == "test" else 30

# re-tune the fixed rule for every power level on each fold's training days
FIX = []
for f, F in zip(e43.CACHE["folds"], e43.FOLD):
    tri = np.array([DIDX[d] for d in f["trd"]]); tri = tri[~np.isnan(Y[tri]).any(axis=(1, 2))]
    FIX.append({(P, end): e43.tune_rule(tri, e43.RIDX[end], CFG[P]) for P in PGRID for end in ("N", "S")})
    print("fixed tuned", F["name"], {k: v for k, v in FIX[-1].items() if k[0] == 500}, flush=True)

def task(arg):
    fi, d, end = arg; F = e43.FOLD[fi]; Q = F["Qv"][d]; y = Y[DIDX[d]]; r = e43.RIDX[end]; rows = []
    if np.isnan(y).any() or np.isnan(Q).any(): return rows
    SC = e43.scenarios(Q, d, F["lib"], "corr_scaled", S, 0)
    for P, cfg in CFG.items():
        L = cfg["L"]; base = dict(P=P, fold=F["name"], day=d, end=end)
        def add(pol, dl, thr=np.nan): rows.append({**base, "policy": pol, "exc": e43.exc(y, dl, L), "throughput": thr})
        add("none", np.zeros((2, T)), 0.0)
        add("perfect", *e43.lp([y], [y], r, cfg))
        add("fixed", e43.rule_delta(FIX[fi][(P, end)], r, cfg))
        add("SAA", *e43.lp(SC, SC, r, cfg))
    return rows

if __name__ == "__main__":
    # ---------- 1) exceedance magnitude statistics (observed flows, no storage) ----------
    days = [d for F in e43.FOLD for d in F["vad"]]
    Yv = np.stack([Y[DIDX[d]] for d in days]); ok = ~np.isnan(Yv).any(axis=(1, 2)); Yv = Yv[ok]; L = e43.MAIN["L"]
    ex = np.maximum(np.abs(Yv) - L, 0)                      # (days, 2, T)
    stats = {}
    for k, nm in enumerate(["CN", "SC"]):
        e = ex[:, k].ravel(); pos = e[e > 0]; daily = ex[:, k].sum(axis=1)
        stats[nm] = dict(days=int(len(daily)), exc_hours=int(len(pos)),
                         excess_MW_mean=round(float(pos.mean()), 1), excess_MW_median=round(float(np.median(pos)), 1),
                         excess_MW_p90=round(float(np.quantile(pos, 0.9)), 1), excess_MW_max=round(float(pos.max()), 1),
                         share_hours_excess_le_250=round(float((pos <= 250).mean()), 3), share_hours_excess_le_500=round(float((pos <= 500).mean()), 3),
                         share_hours_excess_le_1000=round(float((pos <= 1000).mean()), 3),
                         daily_MWh_mean=round(float(daily.mean()), 1), daily_MWh_mean_on_exc_days=round(float(daily[daily > 0].mean()), 1),
                         daily_MWh_median_on_exc_days=round(float(np.median(daily[daily > 0])), 1),
                         daily_MWh_p90_on_exc_days=round(float(np.quantile(daily[daily > 0], 0.9)), 1),
                         exc_days=int((daily > 0).sum()),
                         hours_per_exc_day_mean=round(float((ex[:, k] > 0).sum(axis=1)[daily > 0].mean()), 2))
    tot = ex.sum(axis=(1, 2)); stats["both_daily_MWh_mean"] = round(float(tot.mean()), 1)
    print(json.dumps(stats, indent=1), flush=True)

    # ---------- 2) power sweep ----------
    tasks = [(fi, d, end) for fi, F in enumerate(e43.FOLD) for d in F["vad"] for end in ("N", "S")]
    rows = []
    with Pool(18) as pool:
        for i, r_ in enumerate(pool.imap_unordered(task, tasks, chunksize=2)):
            rows += r_
            if i % 100 == 0: print(f"{i}/{len(tasks)} {time.time()-e43.t0:.0f}s", flush=True)
    R = pd.DataFrame(rows); R.to_csv(f"results/exp44_capacity_{MODE}_daily.csv.gz", index=False)
    W = R.pivot_table(index=["P", "end", "day"], columns="policy", values="exc").reset_index().sort_values(["P", "end", "day"])
    TH = R[R.policy.isin(["perfect", "SAA"])].pivot_table(index=["P", "end"], columns="policy", values="throughput", aggfunc="mean")
    rng = np.random.default_rng(0)
    def mbb(x, b=7, B=4000):
        n = len(x); k = int(np.ceil(n / b)); m = np.empty(B)
        for i in range(B): s = rng.integers(0, n - b + 1, k); m[i] = np.concatenate([x[j:j + b] for j in s])[:n].mean()
        return [round(float(v), 1) for v in np.percentile(m, [2.5, 97.5])]
    out = {"mode": MODE, "S": S, "L": L, "exceedance_stats": stats, "curve": {}}
    for (P, end), g in W.groupby(["P", "end"]):
        den = (g.none - g.perfect).sum(); o = dict(days=len(g), none=round(float(g.none.mean()), 1))
        for p in ["perfect", "fixed", "SAA"]:
            o[f"exc_{p}"] = round(float(g[p].mean()), 1); o[f"red_{p}"] = round(float((g.none - g[p]).mean()), 1)
            o[f"redpct_{p}"] = round(float(100 * (g.none - g[p]).sum() / g.none.sum()), 1)
        o["VC_fixed"] = round(float(100 * (g.none - g.fixed).sum() / den), 1); o["VC_SAA"] = round(float(100 * (g.none - g.SAA).sum() / den), 1)
        x = (g.SAA - g.fixed).values; o["diff_SAA_minus_fixed"] = round(float(x.mean()), 1); o["ci7"] = mbb(x)
        o["discharge_perfect"] = round(float(TH.loc[(P, end), "perfect"]), 1); o["discharge_SAA"] = round(float(TH.loc[(P, end), "SAA"]), 1)
        o["fixed_rule"] = [list(FIX[fi][(P, end)]) for fi in range(len(FIX))][:3]
        out["curve"][f"{P}|{end}"] = o
    json.dump(out, open(f"results/exp44_capacity_{MODE}_summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for k, o in out["curve"].items():
        print(k, {kk: o[kk] for kk in ["none", "red_perfect", "red_fixed", "red_SAA", "redpct_perfect", "VC_fixed", "VC_SAA", "diff_SAA_minus_fixed", "ci7"]}, flush=True)
