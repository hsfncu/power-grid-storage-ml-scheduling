# 預測快取（2026-12-01）：只用可公開的資料，
# 依時間順序在開發期 11 個月產生樣本外分位數預測，並為每一折產生訓練期交叉擬合預測（供校準與情境誤差庫）。
# 用法：.venv/bin/python src/42_forecast_cache.py <small|public|public_summer> [test]
#   test：凍結後才用——訓練 ≤2026-01-24，只預測測試期 2026-02～06。
import sys, pickle, os
FSET = sys.argv[1]; MODE = sys.argv[2] if len(sys.argv) > 2 else "dev"
import importlib.util, json, time, numpy as np, pandas as pd, lightgbm as lgb, xgboost as xgb, torch, torch.nn as nn, warnings
warnings.filterwarnings("ignore")
spec = importlib.util.spec_from_file_location("ft", "src/24_final_test.py"); ft = importlib.util.module_from_spec(spec); spec.loader.exec_module(ft)
T, L, P, H = 24, ft.LREF, 500, ft.H
Ad, Ac = ft.amat(ft.SCEN[ft.MAIN][0]), ft.amat(ft.SCEN[ft.MAIN][1])
dev = torch.device("cuda"); t0 = time.time(); COR = ("CN", "SC"); RIDX = {"N": 0, "S": 2}
X = pd.read_csv("results/dataset_v2/hourly.csv.gz", parse_dates=["date"])
if MODE != "test": X = X[X.split != "test_used"]
X = X.sort_values(["date", "hour"]).reset_index(drop=True)
LOADPTS = ["taipei", "north", "central", "south", "kaohsiung"]; PVPTS = ["yunlin", "chiayi", "pingtung", "south", "central"]
wx = lambda p, v: pd.to_numeric(X[f"f_wx_{p}__{v}"], errors="coerce")
X["f_su_cdh_hour"] = np.mean([np.maximum(wx(p, "apparent_temperature") - 26, 0) for p in LOADPTS], 0)       # cooling degree (apparent temp > 26 °C)
aft = X.hour.between(12, 17)
day = lambda s: s.groupby(X.date).transform("sum"); dmax = lambda s: s.groupby(X.date).transform("max"); dstd = lambda s: s.groupby(X.date).transform("std")
X["f_su_cdh_day"] = day(X.f_su_cdh_hour); X["f_su_cdh_peak"] = dmax(X.f_su_cdh_hour)
conv = np.mean([wx(p, "cape") * wx(p, "relative_humidity_2m") / 100 for p in PVPTS], 0)
X["f_su_conv_aft"] = dmax(pd.Series(np.where(aft, conv, np.nan)))                                                 # afternoon thunderstorm potential
cc = pd.Series(np.mean([wx(p, "cloud_cover") for p in PVPTS], 0))
X["f_su_cloud_aft_std"] = dstd(cc.where(aft)); X["f_su_cloud_jump"] = dmax(cc.diff().abs().where(aft & (X.hour > 12)))  # cloud swings
X["f_su_rain_aft"] = day(pd.Series(np.mean([wx(p, "precipitation") for p in PVPTS], 0)).where(aft).fillna(0))
ALL = [c for c in X.columns if c.startswith("f_") and X[c].nunique(dropna=True) > 1 and not c.startswith("f_tw24")]   # public data only
SMALLP = ("f_cal_", "f_flow_", "f_wxd_", "f_wcat_", "f_cap_")
FEATS = {"small": [c for c in ALL if c.startswith(SMALLP)],
         "public": [c for c in ALL if not c.startswith("f_su_")],
         "public_summer": ALL}[FSET]
print(FSET, "features:", len(FEATS), flush=True)
for c in FEATS:
    if X[c].dtype == object: X[c] = pd.to_numeric(X[c], errors="coerce")
DAYS = sorted(X.date.unique()); NDAY = len(DAYS); DIDX = {d: i for i, d in enumerate(DAYS)}
Y = np.stack([X[["y_flow_CN", "y_flow_SC"]].values[i * T:(i + 1) * T].T for i in range(NDAY)])
BASE = {c: X[f"f_flow_{c}_lagsame"].fillna(X[f"f_flow_{c}_lag24"]).fillna(X[f"f_flow_{c}_lag168"]).fillna(X[f"f_flow_{c}_week_mean"]).fillna(0.0).values for c in COR}
BD = np.stack([np.vstack([BASE[c][i * T:(i + 1) * T] for c in COR]) for i in range(NDAY)])          # (n,2,24)
TGT = {c: X[f"y_flow_{c}"].values - BASE[c] for c in COR}
QS = (0.1, 0.5, 0.9)

# ---------- sequences for the TCN ----------
S = np.load("results/dataset_v2/sequences.npz", allow_pickle=True); sd = pd.to_datetime(S["dates"])
pos = {d: i for i, d in enumerate(sd)}; sel = np.array([pos[d] for d in DAYS])
Hraw, Fraw = S["hist"][sel], S["fut"][sel]

class TCN(nn.Module):
    def __init__(s, dh, df, hid=128, drop=0.0135):
        super().__init__(); s.enc = nn.Sequential(nn.Conv1d(dh, hid, 3, padding=1), nn.GELU(), nn.Dropout(drop))
        s.dec = nn.Sequential(nn.Conv1d(df + 2 + hid, hid, 3, padding=1), nn.GELU(), nn.Conv1d(hid, hid, 3, padding=1), nn.GELU()); s.out = nn.Linear(hid, 6)
    def forward(s, h, f, b):
        z = s.enc(h.transpose(1, 2))[:, :, -1:].expand(-1, -1, T)
        y = s.dec(torch.cat([f.transpose(1, 2), b, z], dim=1)); return s.out(y.transpose(1, 2)).transpose(1, 2).reshape(len(h), 3, 2, T)
def norm_stats(a, m):
    mu = np.nanmean(a[m], axis=(0, 1), keepdims=True); sdv = np.nanstd(a[m], axis=(0, 1), keepdims=True) + 1e-6; return mu, sdv
def tcn_fit_predict(tr_d, te_d, seeds=(0, 1, 2)):
    tri, tei = np.array([DIDX[d] for d in tr_d]), np.array([DIDX[d] for d in te_d]); m = np.zeros(NDAY, bool); m[tri] = True
    hm, hs = norm_stats(Hraw, m); fm, fs = norm_stats(Fraw, m)
    Hn = np.nan_to_num((Hraw - hm) / hs).astype(np.float32); Fn = np.nan_to_num((Fraw - fm) / fs).astype(np.float32)
    Hn = np.concatenate([Hn, np.isnan(Hraw[..., :4]).astype(np.float32)], 2)
    R = Y - BD; rs = np.nanstd(R[tri]); Rn = (R / rs).astype(np.float32); Bn = (BD / 1000).astype(np.float32)
    tt = lambda a, i: torch.tensor(a[i], device=dev)
    h, f, b, y = tt(Hn, tri), tt(Fn, tri), tt(Bn, tri), tt(Rn, tri); ym = ~torch.isnan(y); y = torch.nan_to_num(y)
    q = torch.tensor(QS, device=dev).view(1, 3, 1, 1); preds = []
    for sd_ in seeds:
        torch.manual_seed(sd_); net = TCN(Hn.shape[2], Fn.shape[2]).to(dev); opt = torch.optim.AdamW(net.parameters(), lr=3.76e-4, weight_decay=6.9e-4)
        for ep in range(20):
            perm = torch.randperm(len(h), device=dev)
            for i in range(0, len(h), 32):
                j = perm[i:i + 32]; p = net(h[j], f[j], b[j]); e = y[j].unsqueeze(1) - p
                loss = (torch.maximum(q * e, (q - 1) * e) * ym[j].unsqueeze(1)).sum() / ym[j].sum(); opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad(): preds.append(net(tt(Hn, tei), tt(Fn, tei), tt(Bn, tei)).cpu().numpy() * rs)
    p = np.mean(preds, 0); return BD[tei][:, None] + np.sort(p, axis=1)           # (n,3,2,24) quantiles in MW
XP = dict(n_estimators=868, learning_rate=0.0219, max_depth=5, min_child_weight=19.85, subsample=0.605, colsample_bytree=0.833, reg_lambda=0.00127, tree_method="hist", device="cuda")
def xgb_fit_predict(tr_d, te_d):
    tr = X.index[X.date.isin(tr_d)].values; te = X.index[X.date.isin(te_d)].values; out = np.zeros((len(te_d), 3, 2, T))
    for k, c in enumerate(COR):
        ok = ~np.isnan(TGT[c][tr])
        for qi, qq in enumerate(QS):
            m = xgb.XGBRegressor(**XP, objective="reg:quantileerror", quantile_alpha=qq); m.fit(X.loc[tr[ok], FEATS], TGT[c][tr][ok])
            out[:, qi, k] = (BASE[c][te] + m.predict(X.loc[te, FEATS])).reshape(len(te_d), T)
    return np.sort(out, axis=1)
from catboost import CatBoostRegressor
CP = dict(iterations=596, learning_rate=0.0428, depth=6, l2_leaf_reg=1.432, loss_function="RMSE", verbose=0, task_type="GPU", devices="0")
def cat_fit_predict(tr_d, te_d):
    tr = X.index[X.date.isin(tr_d)].values; te = X.index[X.date.isin(te_d)].values; out = np.zeros((len(te_d), 2, T))
    for k, c in enumerate(COR):
        ok = ~np.isnan(TGT[c][tr]); m = CatBoostRegressor(**CP); m.fit(X.loc[tr[ok], FEATS], TGT[c][tr][ok])
        out[:, k] = (BASE[c][te] + m.predict(X.loc[te, FEATS])).reshape(len(te_d), T)
    return out
def stage1(tr_d, te_d):
    """v3 ensemble: quantiles from XGBoost + TCN; median = mean of XGBoost, TCN and CatBoost (best single model in src/36)"""
    qx, qt, cm = xgb_fit_predict(tr_d, te_d), tcn_fit_predict(tr_d, te_d), cat_fit_predict(tr_d, te_d)
    Q = (qx + qt) / 2; Q[:, 1] = (qx[:, 1] + qt[:, 1] + cm) / 3; return np.sort(Q, axis=1)

# ---------- folds ----------
months = pd.Series(DAYS).dt.to_period("M")
if MODE == "test":
    FOLDS = [("TEST", [d for d in DAYS if d < pd.Timestamp("2026-01-25")], [d for d in DAYS if d >= pd.Timestamp("2026-02-01")])]
else:
    FOLDS = [(str(vm), [d for d in DAYS if d < vm.start_time - pd.Timedelta(days=7)], [d for d in DAYS if pd.Period(d, "M") == vm])
             for vm in sorted(m for m in months.unique() if m >= pd.Period("2024-09", "M"))]
out = dict(fset=FSET, mode=MODE, nfeat=len(FEATS), days=DAYS, Y=Y, BD=BD, folds=[])
for name, trd, vad in FOLDS:
    Qv = stage1(trd, vad)
    trm = sorted(set(pd.Period(d, "M") for d in trd)); Qt = {}
    for g in [trm[i::4] for i in range(4)]:
        gd = [d for d in trd if pd.Period(d, "M") in g]
        if not gd: continue
        edges = [(m.start_time - pd.Timedelta(days=7), m.end_time + pd.Timedelta(days=7)) for m in g]
        fitd = [d for d in trd if pd.Period(d, "M") not in g and not any(a <= d <= b for a, b in edges)]
        if len(fitd) < 30:
            for d in gd: Qt[d] = np.repeat(BD[DIDX[d]][None], 3, 0)
            continue
        for d, q in zip(gd, stage1(fitd, gd)): Qt[d] = q
    out["folds"].append(dict(name=name, trd=trd, vad=vad, Qv=Qv, Qt=Qt))
    yv = np.stack([Y[DIDX[d]] for d in vad]); print(name, f"{time.time()-t0:.0f}s MAE {np.nanmean(np.abs(Qv[:, 1] - yv)):.1f}", flush=True)
os.makedirs("results/cache", exist_ok=True)
pickle.dump(out, open(f"results/cache/fc_{FSET}_{MODE}.pkl", "wb"))
print("saved", flush=True)
