# 決策實驗（2026-12-01）。讀 src/42 的預測快取，只用開發期（依時間順序 11 折）。
#   core：主設定下的基本政策（不加儲能、完美預知、固定時段〔每折只用訓練期重挑〕、點預測 LP、80% 區間 LP、情境 SAA）
#   scen：core＋情境消融（逐時獨立／相關未縮放／相關縮放〔主方法〕／依日型與季節條件抽樣）、情境數 10/30/100/200、S=30 的 5 個亂數種子、情境診斷
#   sens：一次只變一個因子的敏感度（功率 250/1000、時數 2/6 h、效率 0.85/0.92、門檻 2000/3000、補償情境 實證B／三區平均），
#         每個設定都用該折訓練期重挑固定時段；另列「主設定固定時段不重挑」作對照。
# 用法：.venv/bin/python src/43_decision_experiments.py <public|public_summer|small> <core|scen|sens> [dev|test]
import sys, pickle, json, time, importlib.util, numpy as np, pandas as pd
from multiprocessing import Pool
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
spec = importlib.util.spec_from_file_location("ft", "src/24_final_test.py"); ft = importlib.util.module_from_spec(spec); spec.loader.exec_module(ft)
FSET, GROUP = sys.argv[1], sys.argv[2]; MODE = sys.argv[3] if len(sys.argv) > 3 else "dev"
CACHE = pickle.load(open(f"results/cache/fc_{FSET}_{MODE}.pkl", "rb"))
DAYS = CACHE["days"]; Y = CACHE["Y"]; BD = CACHE["BD"]; DIDX = {d: i for i, d in enumerate(DAYS)}; T = 24; EPS = ft.EPS; t0 = time.time()
CALX = pd.read_csv("results/dataset_v2/hourly.csv.gz", usecols=["date", "hour", "f_cal_off_today", "f_cal_off_tomorrow"], parse_dates=["date"])
CALD = CALX[CALX.hour == 0].set_index("date")
# f_cal_off_tomorrow on row date d = target day d is a day off; f_cal_off_today = the previous day d−1 is a day off
TRANS = {d: 2 * int(CALD.loc[d, "f_cal_off_today"]) + int(CALD.loc[d, "f_cal_off_tomorrow"]) for d in DAYS}
RIDX = {"N": 0, "S": 2}

MAIN = dict(P=500, H=4, RTE=0.88, L=ft.LREF, comp=ft.MAIN)
COMPS = {"empB": "實證（通霄歸北）", "equal": "三區平均"}
SENS = {"main": {}, "P250": dict(P=250), "P1000": dict(P=1000), "H2": dict(H=2), "H6": dict(H=6), "RTE85": dict(RTE=0.85),
        "RTE92": dict(RTE=0.92), "L2000": dict(L=2000), "L3000": dict(L=3000), "compB": dict(comp=COMPS["empB"]), "compEq": dict(comp=COMPS["equal"])}
CONFIGS = {k: {**MAIN, **v} for k, v in (SENS.items() if GROUP == "sens" else [("main", {})])}
def amats(cfg): return ft.amat(ft.SCEN[cfg["comp"]][0]), ft.amat(ft.SCEN[cfg["comp"]][1])

def lp(U, Lo, r, cfg):
    """storage at region r; minimise mean exceedance of upper trajectories U (S,2,T) above L and lower trajectories Lo below −L.
    Daily cyclic state of charge with free initial level (same as all earlier experiments). Returns delta (2,T) and discharged MWh."""
    Ad, Ac = amats(cfg); P, H, L = cfg["P"], cfg["H"], cfg["L"]; eta = np.sqrt(cfg["RTE"])
    U, Lo = np.asarray(U, float), np.asarray(Lo, float); nU, nL = len(U), len(Lo)
    oc, od, oe = 0, T, 2 * T; ou = 3 * T + 1; ns = (nU + nL) * 2 * T; nv = ou + ns
    cost = np.zeros(nv); cost[oc:oc + 2 * T] = EPS; cost[ou:ou + nU * 2 * T] = 1.0 / nU; cost[ou + nU * 2 * T:] = 1.0 / nL
    # equality: e_t − e_{t−1} − eta c_t + d_t/eta = 0 (e_{−1} stored at index oe+T), and e_{T−1} = e_{−1}
    ri, ci, vv = [], [], []
    for t in range(T):
        ri += [t] * 4; ci += [oe + t, (oe + t - 1) if t else oe + T, oc + t, od + t]; vv += [1, -1, -eta, 1 / eta]
    ri += [T, T]; ci += [oe + T - 1, oe + T]; vv += [1, -1]
    Aeq = coo_matrix((vv, (ri, ci)), shape=(T + 1, nv)).tocsr()
    # inequality rows: for each trajectory s, corridor k, hour t: sign*(traj + Ad d − Ac c) − u ≤ L
    nrow = ns; k_ = np.tile(np.repeat(np.arange(2), T), nU + nL); t_ = np.tile(np.arange(T), 2 * (nU + nL))
    sign = np.concatenate([np.ones(nU * 2 * T), -np.ones(nL * 2 * T)]); rows = np.arange(nrow)
    adk, ack = Ad[k_, r], Ac[k_, r]
    Aub = coo_matrix((np.concatenate([sign * adk, -sign * ack, -np.ones(nrow)]),
                      (np.concatenate([rows, rows, rows]), np.concatenate([od + t_, oc + t_, ou + rows]))), shape=(nrow, nv)).tocsr()
    traj = np.concatenate([U.reshape(-1), Lo.reshape(-1)]); bub = L - sign * traj
    bnd = [(0, P)] * (2 * T) + [(0, H * P)] * (T + 1) + [(0, None)] * ns
    res = linprog(cost, A_ub=Aub, b_ub=bub, A_eq=Aeq, b_eq=np.zeros(T + 1), bounds=bnd, method="highs"); assert res.status == 0, res.message
    c, d = res.x[oc:oc + T], res.x[od:od + T]
    return Ad[:, r][:, None] * d[None] - Ac[:, r][:, None] * c[None], float(d.sum())
def exc(y, dl, L): return float(np.maximum(np.abs(y + dl) - L, 0).sum())

def rules(cfg):
    out = []
    for h in range(2, cfg["H"] + 1):
        for cs in range(T):
            for ds in range(T):
                if not ({(cs + i) % T for i in range(h)} & {(ds + i) % T for i in range(h)}): out.append((cs, ds, h))
    return out
def rule_delta(rl, r, cfg):
    Ad, Ac = amats(cfg); c = np.zeros(T); d = np.zeros(T); cs, ds, h = rl
    for i in range(h): c[(cs + i) % T] = cfg["P"]; d[(ds + i) % T] = cfg["P"] * cfg["RTE"]
    return Ad[:, r][:, None] * d[None] - Ac[:, r][:, None] * c[None]
def tune_rule(tri, r, cfg):
    R = rules(cfg); D = np.stack([rule_delta(rl, r, cfg) for rl in R]); best, bv = None, np.inf
    for j in range(0, len(R), 200):
        e = np.maximum(np.abs(Y[tri][:, None] + D[None, j:j + 200]) - cfg["L"], 0).sum(axis=(0, 2, 3)); k = int(e.argmin())
        if e[k] < bv: best, bv = R[j + k], e[k]
    return best

# ---------- per-fold preparation: interval calibration and residual library (training days only) ----------
def calibrate(Q, k):
    hw = np.maximum((Q[2] - Q[0]) / 2, 1.0); return np.stack([Q[1] - k * hw, Q[1], Q[1] + k * hw])
FOLD = []
for f in CACHE["folds"]:
    Qt = f["Qt"]; tr = [d for d in Qt]
    s = np.concatenate([(np.abs(Y[DIDX[d]] - Qt[d][1]) / np.maximum((Qt[d][2] - Qt[d][0]) / 2, 1.0)).ravel() for d in tr])
    k80 = float(np.nanquantile(s, 0.8))
    Qtc = {d: calibrate(Qt[d], k80) for d in tr}
    lib = dict(E=np.stack([Y[DIDX[d]] - Qtc[d][1] for d in tr]), W=np.array([np.maximum((Qtc[d][2] - Qtc[d][0]) / 2, 1.0).mean() for d in tr]),
               trans=np.array([TRANS[d] for d in tr]), doy=np.array([d.dayofyear for d in tr]))
    ok = ~np.isnan(lib["E"]).any(axis=(1, 2)); lib = {k: v[ok] for k, v in lib.items()}
    tri = np.array([DIDX[d] for d in f["trd"]]); tri = tri[~np.isnan(Y[tri]).any(axis=(1, 2))]
    fixed = {(cn, end): tune_rule(tri, RIDX[end], cfg) for cn, cfg in CONFIGS.items() for end in ("N", "S")}
    FOLD.append(dict(name=f["name"], vad=f["vad"], Qv={d: calibrate(q, k80) for d, q in zip(f["vad"], f["Qv"])}, k80=k80, lib=lib, fixed=fixed))
    print(f["name"], "k80 %.2f" % k80, "lib", len(lib["W"]), {k: v for k, v in fixed.items() if k[0] == "main"}, f"{time.time()-t0:.0f}s", flush=True)

def scenarios(Q, d, lib, variant, S, seed):
    rng = np.random.default_rng(DIDX[d] * 1000 + seed); hw = np.maximum((Q[2] - Q[0]) / 2, 1.0).mean()
    idx = np.arange(len(lib["W"]))
    if variant == "cond":
        dd = np.abs(lib["doy"] - d.dayofyear); dd = np.minimum(dd, 365 - dd)
        m = (lib["trans"] == TRANS[d]) & (dd <= 60)
        if m.sum() < 15: m = lib["trans"] == TRANS[d]
        if m.sum() >= 15: idx = idx[m]
    scale = lambda j: np.clip(hw / lib["W"][j], 0.5, 2.0)
    if variant == "indep":
        pick = rng.choice(idx, (S, 2, T)); kk, tt = np.meshgrid(np.arange(2), np.arange(T), indexing="ij")
        E = lib["E"][pick, kk[None], tt[None]] * scale(pick); return Q[1][None] + E
    pick = rng.choice(idx, S, replace=len(idx) < S)
    if variant == "corr_raw": return Q[1][None] + lib["E"][pick]
    return Q[1][None] + lib["E"][pick] * scale(pick)[:, None, None]

SCEN_RUNS = [("SAA", "corr_scaled", 100 if MODE == "test" else 30, 0)]          # frozen final test (v6): S=100
if GROUP == "final": SCEN_RUNS += [("SAA_S30", "corr_scaled", 30, 0), ("SAA_S200", "corr_scaled", 200, 0)]
if GROUP == "scen":
    SCEN_RUNS += [("SAA_indep", "indep", 30, 0), ("SAA_corr_raw", "corr_raw", 30, 0), ("SAA_cond", "cond", 30, 0),
                  ("SAA_S10", "corr_scaled", 10, 0), ("SAA_S100", "corr_scaled", 100, 0), ("SAA_S200", "corr_scaled", 200, 0)] + \
                 [(f"SAA_seed{s}", "corr_scaled", 30, s) for s in range(1, 5)]

def task(arg):
    fi, d, end = arg; F = FOLD[fi]; Q = F["Qv"][d]; y = Y[DIDX[d]]; r = RIDX[end]; rows, diag = [], []
    if np.isnan(y).any() or np.isnan(Q).any(): return rows, diag
    for cn, cfg in CONFIGS.items():
        L = cfg["L"]; base = dict(config=cn, fold=F["name"], day=d, end=end)
        def add(pol, dl, thr=np.nan): rows.append({**base, "policy": pol, "exc": exc(y, dl, L), "throughput": thr})
        add("none", np.zeros((2, T)), 0.0)
        add("perfect", *lp([y], [y], r, cfg))
        add("fixed", rule_delta(F["fixed"][(cn, end)], r, cfg))
        if cn != "main": add("fixed_mainrule", rule_delta(F["fixed"][("main", end)] if ("main", end) in F["fixed"] else (2, 11, 4), r, cfg))
        add("LP_point", *lp([Q[1]], [Q[1]], r, cfg))
        add("LP_int80", *lp([Q[2]], [Q[0]], r, cfg))
        for pol, var, S, seed in (SCEN_RUNS if cn == "main" else SCEN_RUNS[:1]):
            SC = scenarios(Q, d, F["lib"], var, S, seed); add(pol, *lp(SC, SC, r, cfg))
            if cn == "main" and S == SCEN_RUNS[0][2] and seed == 0 and end == "N":          # scenario diagnostics (independent of storage end)
                none_s = np.maximum(np.abs(SC) - L, 0).sum(axis=(1, 2)); mx = np.abs(SC).max(axis=2)
                e_real = y - Q[1]; e_sc = SC - Q[1][None]
                ac = lambda e: np.nanmean([np.corrcoef(e[k, :-1], e[k, 1:])[0, 1] for k in range(2)])
                diag.append(dict(fold=F["name"], day=d, variant=var,
                                 pit_exc=float((none_s < exc(y, 0, L)).mean() + 0.5 * (none_s == exc(y, 0, L)).mean()),
                                 pit_max_CN=float((mx[:, 0] < np.abs(y[0]).max()).mean()), pit_max_SC=float((mx[:, 1] < np.abs(y[1]).max()).mean()),
                                 ac1_real=ac(e_real), ac1_scen=float(np.nanmean([ac(e) for e in e_sc])),
                                 xcor_real=float(np.corrcoef(e_real[0], e_real[1])[0, 1]),
                                 xcor_scen=float(np.nanmean([np.corrcoef(e[0], e[1])[0, 1] for e in e_sc]))))
    return rows, diag

if __name__ == "__main__":
    tasks = [(fi, d, end) for fi, F in enumerate(FOLD) for d in F["vad"] for end in ("N", "S")]
    rows, diag = [], []
    with Pool(18) as pool:
        for i, (r_, g_) in enumerate(pool.imap_unordered(task, tasks, chunksize=2)):
            rows += r_; diag += g_
            if i % 100 == 0: print(f"{i}/{len(tasks)} {time.time()-t0:.0f}s", flush=True)
    tag = f"{FSET}_{GROUP}_{MODE}"
    R = pd.DataFrame(rows); R.to_csv(f"results/exp43_{tag}_daily.csv.gz", index=False)
    if diag: pd.DataFrame(diag).to_csv(f"results/exp43_{tag}_scen_diag.csv", index=False)
    # summary: value captured (pooled) and paired difference vs the re-tuned fixed rule with moving-block bootstrap (7-day blocks)
    W = R.pivot_table(index=["config", "end", "day"], columns="policy", values="exc").reset_index().sort_values(["config", "end", "day"])
    rng = np.random.default_rng(0)
    def mbb(x, b=7, B=2000):
        n = len(x); k = int(np.ceil(n / b)); m = np.empty(B)
        for i in range(B): s = rng.integers(0, n - b + 1, k); m[i] = np.concatenate([x[j:j + b] for j in s])[:n].mean()
        return [round(float(v), 1) for v in np.percentile(m, [2.5, 97.5])]
    out = {}
    pols = [c for c in W.columns if c not in ("config", "end", "day", "none", "perfect")]
    for (cn, end), g in W.groupby(["config", "end"]):
        den = (g.none - g.perfect).sum(); o = dict(days=len(g), none=round(float(g.none.mean()), 1), perfect=round(float(g.perfect.mean()), 1))
        for p in pols:
            o[f"VC_{p}"] = round(float(100 * (g.none - g[p]).sum() / den), 1)
            if p != "fixed": x = (g[p] - g.fixed).values; o[f"diff_{p}_minus_fixed"] = round(float(x.mean()), 1); o[f"ci7_{p}_minus_fixed"] = mbb(x)
        out[f"{cn}|{end}"] = o
    if diag:
        D = pd.DataFrame(diag)
        out["scenario_diagnostics"] = {v: dict(pit_exc_in_10_90=round(float(g.pit_exc.between(0.1, 0.9).mean()), 3),
                                               pit_maxCN_in_10_90=round(float(g.pit_max_CN.between(0.1, 0.9).mean()), 3),
                                               ac1_real=round(float(g.ac1_real.mean()), 3), ac1_scen=round(float(g.ac1_scen.mean()), 3),
                                               xcor_real=round(float(g.xcor_real.mean()), 3), xcor_scen=round(float(g.xcor_scen.mean()), 3))
                                           for v, g in D.groupby("variant")}
    json.dump(out, open(f"results/exp43_{tag}_summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1)[:6000])
