# 最終實驗（子問題 2、3）：時序切分 → 調參期 2025-11～2026-01 選參數 → 凍結 → 測試期 2026-02～06 只評一次。
# 模型：北/中/南三處儲能（4 h、往返效率 0.88、每日循環），每日 00:00 依預測排程，目標＝兩條走廊（中送北、南送中）
#       |潮流| 超過參考門檻 L 的電量總和。L=2,460 MW 為依 2016 年規劃 N-2 值設定的參考門檻，不是實際壅塞限制。
# 補償出力：放電與充電分開設權重（放電替代傍晚升載的機組、充電增加中午被擠下的機組），六種情境。
import numpy as np, pandas as pd, itertools, json
from multiprocessing import Pool
from scipy.optimize import linprog
from scipy.sparse import lil_matrix

T = 24; RTE = 0.88; ETA = np.sqrt(RTE); H = 4; EPS = 0.01; LREF = 2460
CO = ["中送北", "南送中"]
P = pd.read_csv("results/flow_forecast_v2_val_predictions.csv", parse_dates=["DATETIME"]).set_index("DATETIME")
EMP = json.load(open("results/compensation_shares.json", encoding="utf-8"))
w3 = lambda d: (d["N"], d["C"], d["S"])
SCEN = {"實證（通霄歸中）": (w3(EMP["2026-04～06|僅火力|通霄歸中"]["傍晚上升占比"]), w3(EMP["2026-04～06|僅火力|通霄歸中"]["中午下降占比"])),
        "實證（通霄歸北）": (w3(EMP["2026-04～06|僅火力|通霄歸北"]["傍晚上升占比"]), w3(EMP["2026-04～06|僅火力|通霄歸北"]["中午下降占比"])),
        "全在中區": ((0, 1, 0),) * 2, "全在北區": ((1, 0, 0),) * 2, "全在南區": ((0, 0, 1),) * 2, "三區平均": ((1 / 3,) * 3,) * 2}
MAIN = "實證（通霄歸中）"
LEVELS = ["0.05", "0.10", "0.20", "0.30"]
TUNE = ("2025-11-01", "2026-01-31"); TEST = ("2026-02-01", "2026-06-30")


def amat(w):
    A = np.zeros((2, 3))
    for r in range(3): A[0, r] = -((r == 0) - w[0]); A[1, r] = (r == 2) - w[2]
    return A


def solve(hi, lo, Ad, Ac, alloc, L):
    units = [r for r in range(3) if alloc[r] > 0]; nu = len(units); blk = 3 * T + 1
    ou = nu * blk; nv = ou + 4 * T
    cost = np.zeros(nv); cost[ou:] = 1
    for j in range(nu): cost[j * blk:j * blk + 2 * T] = EPS
    Aeq = lil_matrix((nu * (T + 1), nv)); row = 0
    for j in range(nu):
        o = j * blk
        for t in range(T):
            Aeq[row, o + 2 * T + t] = 1; Aeq[row, o + t] = -ETA; Aeq[row, o + T + t] = 1 / ETA
            Aeq[row, (o + 2 * T + t - 1) if t else o + 3 * T] = -1; row += 1
        Aeq[row, o + 3 * T - 1] = 1; Aeq[row, o + 3 * T] = -1; row += 1
    Aub = lil_matrix((4 * T, nv)); bub = np.zeros(4 * T)
    for k in range(2):
        for t in range(T):
            r1, r2 = 2 * k * T + t, 2 * k * T + T + t
            for j, r in enumerate(units):
                o = j * blk
                Aub[r1, o + T + t] = Ad[k, r]; Aub[r1, o + t] = -Ac[k, r]
                Aub[r2, o + T + t] = -Ad[k, r]; Aub[r2, o + t] = Ac[k, r]
            Aub[r1, ou + 2 * k * T + t] = -1; bub[r1] = L - hi[k][t]
            Aub[r2, ou + 2 * k * T + T + t] = -1; bub[r2] = L + lo[k][t]
    bnd = []
    for r in units: bnd += [(0, alloc[r])] * (2 * T) + [(0, H * alloc[r])] * (T + 1)
    bnd += [(0, None)] * (4 * T)
    res = linprog(cost, A_ub=Aub.tocsr(), b_ub=bub, A_eq=Aeq.tocsr(), b_eq=np.zeros(nu * (T + 1)), bounds=bnd, method="highs")
    assert res.status == 0, res.message
    c = np.zeros((3, T)); d = np.zeros((3, T))
    for j, r in enumerate(units): c[r] = res.x[j * blk:j * blk + T]; d[r] = res.x[j * blk + T:j * blk + 2 * T]
    return c, d


def rule(Pw, cs, ds, h):
    c = np.zeros(T); d = np.zeros(T)
    for i in range(h): c[(cs + i) % T] = Pw; d[(ds + i) % T] = Pw * RTE
    return c, d


def metrics(y, Ad, Ac, c, d, L, alloc):
    g = y + Ad @ d - Ac @ c; ex = np.maximum(np.abs(g) - L, 0)
    E = H * sum(alloc)
    return dict(exceed=float(ex.sum()), hours=int((ex > 0).sum()), maxex=float(ex.max()), thru=float(d.sum()), cycles=float(d.sum() / E) if E else 0.0)


# ---------- 資料 ----------
def day_data(a, b):
    out = []
    for day, g in P.loc[a:b + " 23:59"].groupby(P.loc[a:b + " 23:59"].index.normalize()):
        if len(g) != T: continue
        rec = {"day": day.date(), "y": np.array([g[c].values for c in CO]), "lag": np.array([P[c].shift(24)[g.index].values for c in CO]),
               "pt": np.array([g[f"{c}_pred"].values for c in CO])}
        for lv in LEVELS:
            q = np.array([g[f"{c}_q_aci_{lv}"].values for c in CO]); rec[f"ACI_{lv}"] = (rec["pt"] + q, rec["pt"] - q)
            rec[f"QR_{lv}"] = (np.array([g[f"{c}_qr_hi_{lv}"].values for c in CO]), np.array([g[f"{c}_qr_lo_{lv}"].values for c in CO]))
            rec[f"CQR_{lv}"] = (np.array([g[f"{c}_cqr_hi_{lv}"].values for c in CO]), np.array([g[f"{c}_cqr_lo_{lv}"].values for c in CO]))
        arrs = [rec["y"], rec["lag"], rec["pt"]] + [x for k, v in rec.items() if "_" in k and k != "day" for x in v]
        if any(np.isnan(x).any() for x in arrs): continue
        out.append(rec)
    return out


DTUNE, DTEST = day_data(*TUNE), day_data(*TEST)
CONFIGS = [(Pw, 0, 0) for Pw in (250, 500, 1000)] + [(0, 0, Pw) for Pw in (250, 500, 1000)]


def run_job(job):
    rec, alloc, scen, L, strat, fixed_rules = job
    Ad, Ac = amat(SCEN[scen][0]), amat(SCEN[scen][1]); y = rec["y"]
    if strat == "不加儲能": c = d = np.zeros((3, T))
    elif strat.startswith("固定"):
        c = np.zeros((3, T)); d = np.zeros((3, T))
        for r in range(3):
            if alloc[r]: c[r], d[r] = rule(alloc[r], *fixed_rules[r])
    else:
        hi, lo = {"完美預測": (y, y), "LGBM點預測": (rec["pt"], rec["pt"]), "持續法": (rec["lag"], rec["lag"])}.get(strat, None) or rec[strat]
        c, d = solve(hi, lo, Ad, Ac, alloc, L)
    return dict(day=rec["day"], N=alloc[0], C=alloc[1], S=alloc[2], scen=scen, L=L, strat=strat, **metrics(y, Ad, Ac, c, d, L, alloc))


def run(jobs):
    with Pool(12) as pool: return pd.DataFrame(pool.map(run_job, jobs, chunksize=20))


if __name__ == "__main__":
    print("調參期天數", len(DTUNE), "測試期天數", len(DTEST))
    # ---------- 1. 調參（只用調參期、主情境、L=2460、六種單點配置平均） ----------
    fams = {f: [f"{f}_{lv}" for lv in LEVELS] for f in ("ACI", "QR", "CQR")}
    R = run([(rec, a, MAIN, LREF, s, None) for rec in DTUNE for a in CONFIGS for s in sum(fams.values(), [])])
    R["month"] = pd.to_datetime(R.day).dt.to_period("M").astype(str)
    chosen, stab = {}, []
    for f, ss in fams.items():
        m = R[R.strat.isin(ss)].groupby("strat").exceed.mean(); chosen[f] = m.idxmin()
        for mo, g in R[R.strat.isin(ss)].groupby("month"): stab.append(dict(family=f, month=mo, best=g.groupby("strat").exceed.mean().idxmin()))
        print(f, m.round(1).to_dict(), "→", chosen[f])
    # 固定時段規則：每個位置各自在調參期找最佳（充電起點、放電起點、長度），向量化評估
    fixed_rules = {}
    for r in range(3):
        best = None
        for h in (2, 3, 4):
            for cs in range(T):
                for ds in range(T):
                    if len({(cs + i) % T for i in range(h)} & {(ds + i) % T for i in range(h)}): continue
                    alloc = [0, 0, 0]; alloc[r] = 500; Ad, Ac = amat(SCEN[MAIN][0]), amat(SCEN[MAIN][1])
                    c = np.zeros((3, T)); d = np.zeros((3, T)); c[r], d[r] = rule(500, cs, ds, h)
                    tot = sum(np.maximum(np.abs(rec["y"] + Ad @ d - Ac @ c) - LREF, 0).sum() for rec in DTUNE)
                    if best is None or tot < best[0]: best = (tot, (cs, ds, h))
        fixed_rules[r] = best[1]
    print("最佳固定時段（充電起點、放電起點、時數）N/C/S：", fixed_rules)
    json.dump(dict(chosen=chosen, fixed_rules={k: list(v) for k, v in fixed_rules.items()}, stability=stab), open("results/final_tuning.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    naive = {r: (10, 17, 4) for r in range(3)}

    # ---------- 2. 測試期：子問題 2（單點配置，主情境，L 三種） ----------
    S2 = ["完美預測", "LGBM點預測", chosen["ACI"], chosen["QR"], chosen["CQR"], "持續法", "固定時段（最佳化）", "固定時段（10–13充、17–20放）", "不加儲能"]
    jobs = []
    for rec in DTEST:
        for a in CONFIGS:
            for L in (2000, LREF, 3000):
                for s in S2: jobs.append((rec, a, MAIN, L, s, naive if s.startswith("固定時段（10") else fixed_rules))
    # 其他補償情境（L=2460）供附錄
    for rec in DTEST:
        for a in CONFIGS:
            for sc in SCEN:
                if sc == MAIN: continue
                for s in S2: jobs.append((rec, a, sc, LREF, s, naive if s.startswith("固定時段（10") else fixed_rules))
    D2 = run(jobs); D2.to_csv("results/final_q2_daily.csv", index=False, encoding="utf-8-sig")

    # ---------- 3. 測試期：子問題 3（1000 MW 配置 × 六情境） ----------
    ALLOC = [a for a in itertools.product(range(0, 1001, 250), repeat=3) if sum(a) == 1000]
    S3 = ["完美預測", chosen["ACI"], "持續法", "固定時段（最佳化）", "不加儲能"]
    D3 = run([(rec, a, sc, LREF, s, fixed_rules) for rec in DTEST for a in ALLOC for sc in SCEN for s in S3])
    D3.to_csv("results/final_q3_daily.csv", index=False, encoding="utf-8-sig")
    print("完成：results/final_q2_daily.csv、final_q3_daily.csv、final_tuning.json")
