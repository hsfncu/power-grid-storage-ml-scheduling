# 預測模型搜尋（使用者 2026-12-01：要找到好模型；加入特徵學習＝深度學習並比較）。只用開發期，測試期不碰。
# 家族：LightGBM、XGBoost、CatBoost、ElasticNet（表格特徵）；MLP（表格）；GRU、TCN、Transformer（原始序列＝特徵學習）。
# 挑選：用 ≤2025-10-24 的開發資料訓練，在調參期 2025-11～2026-01 算 MAE（兩條走廊平均）；Optuna 搜尋參數。
# 目標：y − 最近同類型日同一小時（殘差）；評估以 MW。在 Ubuntu 執行：.venv/bin/python src/36_forecast_model_search.py [trials_scale]
import sys, json, time, numpy as np, pandas as pd, optuna, warnings
warnings.filterwarnings("ignore"); optuna.logging.set_verbosity(optuna.logging.WARNING)
SCALE = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
MODE = sys.argv[2] if len(sys.argv) > 2 else "all"      # tab | dl | all — run tabular (CPU/GPU trees) and deep learning (GPU) as separate processes
t0 = time.time(); T = 24
X = pd.read_csv("results/dataset_v2/hourly.csv.gz", parse_dates=["date"])
X = X[X.split != "test_used"].sort_values(["date", "hour"]).reset_index(drop=True)
FEATS = [c for c in X.columns if c.startswith("f_") and X[c].nunique(dropna=True) > 1]
for c in FEATS:
    if X[c].dtype == object: X[c] = pd.to_numeric(X[c], errors="coerce")
COR = ("CN", "SC")
BASE = {c: X[f"f_flow_{c}_lagsame"].fillna(X[f"f_flow_{c}_lag24"]).fillna(X[f"f_flow_{c}_lag168"]).fillna(X[f"f_flow_{c}_week_mean"]).fillna(0.0).values for c in COR}
TGT = {c: X[f"y_flow_{c}"].values - BASE[c] for c in COR}
TR = X.date < pd.Timestamp("2025-10-25"); VA = (X.date >= pd.Timestamp("2025-11-01")) & (X.date <= pd.Timestamp("2026-01-31"))
tr_idx, va_idx = np.where(TR)[0], np.where(VA)[0]
def mae(pred, idx): return float(np.mean([np.nanmean(np.abs(BASE[c][idx] + pred[c] - X[f"y_flow_{c}"].values[idx])) for c in COR]))
BASELINES = {"persistence": float(np.mean([np.nanmean(np.abs(X[f"f_flow_{c}_lag24"].values[va_idx] - X[f"y_flow_{c}"].values[va_idx])) for c in COR])),
             "same_type": float(np.mean([np.nanmean(np.abs(BASE[c][va_idx] - X[f"y_flow_{c}"].values[va_idx])) for c in COR]))}
print("baselines", BASELINES, "features", len(FEATS), flush=True)
RESULTS = {}

# ---------------- tabular families ----------------
import lightgbm as lgb, xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.linear_model import ElasticNet
from sklearn.preprocessing import StandardScaler
Xtr, Xva = X.loc[tr_idx, FEATS], X.loc[va_idx, FEATS]
def run_tab(make):
    pred = {}
    for c in COR:
        ok = ~np.isnan(TGT[c][tr_idx]); m = make(); m.fit(Xtr[ok], TGT[c][tr_idx][ok]); pred[c] = m.predict(Xva)
    return mae(pred, va_idx)
def obj_lgb(t): return run_tab(lambda: lgb.LGBMRegressor(n_estimators=t.suggest_int("n", 200, 1500, log=True), learning_rate=t.suggest_float("lr", 0.01, 0.1, log=True),
        num_leaves=t.suggest_int("leaves", 8, 127, log=True), min_child_samples=t.suggest_int("mcs", 10, 200, log=True), subsample=t.suggest_float("ss", 0.5, 1.0), subsample_freq=1,
        colsample_bytree=t.suggest_float("cs", 0.1, 0.9), reg_lambda=t.suggest_float("l2", 1e-3, 30, log=True), objective=t.suggest_categorical("obj", ["l2", "l1", "huber"]), verbose=-1, n_jobs=8))
def obj_xgb(t): return run_tab(lambda: xgb.XGBRegressor(n_estimators=t.suggest_int("n", 200, 1500, log=True), learning_rate=t.suggest_float("lr", 0.01, 0.1, log=True),
        max_depth=t.suggest_int("depth", 3, 10), min_child_weight=t.suggest_float("mcw", 1, 50, log=True), subsample=t.suggest_float("ss", 0.5, 1.0),
        colsample_bytree=t.suggest_float("cs", 0.1, 0.9), reg_lambda=t.suggest_float("l2", 1e-3, 30, log=True), tree_method="hist", device="cuda", n_jobs=8))
def obj_cat(t): return run_tab(lambda: CatBoostRegressor(iterations=t.suggest_int("n", 300, 2000, log=True), learning_rate=t.suggest_float("lr", 0.01, 0.15, log=True),
        depth=t.suggest_int("depth", 4, 10), l2_leaf_reg=t.suggest_float("l2", 1, 30, log=True), loss_function=t.suggest_categorical("loss", ["RMSE", "MAE"]),   # rsm not supported on GPU
        verbose=0, task_type="GPU", devices="0"))
med = Xtr.median(); sc = StandardScaler().fit(Xtr.fillna(med))
Ztr, Zva = sc.transform(Xtr.fillna(med)), sc.transform(Xva.fillna(med)); Ztr = np.nan_to_num(Ztr); Zva = np.nan_to_num(Zva)
def obj_en(t):
    a, l1 = t.suggest_float("alpha", 1e-3, 30, log=True), t.suggest_float("l1", 0.05, 1.0); pred = {}
    for c in COR:
        ok = ~np.isnan(TGT[c][tr_idx]); m = ElasticNet(alpha=a, l1_ratio=l1, max_iter=5000).fit(Ztr[ok], TGT[c][tr_idx][ok]); pred[c] = m.predict(Zva)
    return mae(pred, va_idx)
FAMS = sys.argv[3].split(",") if len(sys.argv) > 3 else ["XGBoost", "CatBoost", "LightGBM", "ElasticNet"]
for name, obj, n in ([f for f in (("XGBoost", obj_xgb, 30), ("CatBoost", obj_cat, 20), ("LightGBM", obj_lgb, 40), ("ElasticNet", obj_en, 10)) if f[0] in FAMS] if MODE in ("tab", "all") else ()):
    st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=0)); st.optimize(obj, n_trials=max(3, int(n * SCALE)))
    RESULTS[name] = dict(MAE=round(st.best_value, 1), params=st.best_params, trials=len(st.trials)); print(name, RESULTS[name], f"{time.time()-t0:.0f}s", flush=True)

# ---------------- deep learning (GPU) ----------------
import torch, torch.nn as nn
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); print("torch device", dev, flush=True)
S = np.load("results/dataset_v2/sequences.npz", allow_pickle=True)
sdates = pd.to_datetime(S["dates"]); keep = np.isin(sdates, X.date.unique())
H, Fu, Yf = S["hist"][keep], S["fut"][keep], S["y_flow"][keep][:, :2, :]               # (n,168,24), (n,24,375), (n,2,24)
dd = sdates[keep]; dtr = dd < pd.Timestamp("2025-10-25"); dva = (dd >= pd.Timestamp("2025-11-01")) & (dd <= pd.Timestamp("2026-01-31"))
def day_base(dates):
    out = np.zeros((len(dates), 2, T))
    for j, d in enumerate(dates):
        rows = np.where(X.date.values == np.datetime64(d))[0]
        for k, c in enumerate(COR): out[j, k] = BASE[c][rows]
    return out
B = day_base(dd); R = Yf - B
def norm(a, m):
    mu = np.nanmean(a[m], axis=tuple(range(a.ndim - 1)), keepdims=True); sd = np.nanstd(a[m], axis=tuple(range(a.ndim - 1)), keepdims=True) + 1e-6
    z = (a - mu) / sd; mask = np.isnan(z).astype(np.float32); return np.nan_to_num(z).astype(np.float32), mask
Hn, Hm = norm(H, dtr); Fn, Fm = norm(Fu, dtr)
Hin = np.concatenate([Hn, Hm[..., :4]], axis=2); Fin = np.concatenate([Fn, Fm.mean(axis=2, keepdims=True)], axis=2)
Bn = (B / 1000).astype(np.float32); rs = np.nanstd(R[dtr]); Rn = (R / rs).astype(np.float32)
# tabular day-level matrix for the MLP (all hourly rows of a day flattened would be huge) → use hourly rows
class Seq(nn.Module):
    def __init__(s, kind, hid, layers, drop):
        super().__init__(); s.kind = kind; dh, df = Hin.shape[2], Fin.shape[2] + 2
        if kind == "gru": s.enc = nn.GRU(dh, hid, layers, batch_first=True, dropout=drop if layers > 1 else 0); s.dec = nn.GRU(df, hid, layers, batch_first=True, dropout=drop if layers > 1 else 0)
        elif kind == "tcn":
            s.enc = nn.Sequential(*[m for i in range(layers) for m in (nn.Conv1d(dh if i == 0 else hid, hid, 3, padding=2 ** i, dilation=2 ** i), nn.GELU(), nn.Dropout(drop))])
            s.dec = nn.Sequential(nn.Conv1d(df + hid, hid, 3, padding=1), nn.GELU(), nn.Conv1d(hid, hid, 3, padding=1), nn.GELU())
        else:
            s.ph, s.pf = nn.Linear(dh, hid), nn.Linear(df, hid); s.pos = nn.Parameter(torch.zeros(1, 168 + 24, hid))
            s.tr = nn.TransformerEncoder(nn.TransformerEncoderLayer(hid, 4, hid * 2, drop, batch_first=True), layers)
        s.out = nn.Linear(hid, 2)
    def forward(s, h, f, b):
        f = torch.cat([f, b.transpose(1, 2)], dim=2)
        if s.kind == "gru": _, z = s.enc(h); y, _ = s.dec(f, z); return s.out(y).transpose(1, 2)
        if s.kind == "tcn":
            z = s.enc(h.transpose(1, 2))[:, :, -1:].expand(-1, -1, T); y = s.dec(torch.cat([f.transpose(1, 2), z], dim=1)); return s.out(y.transpose(1, 2)).transpose(1, 2)
        z = s.tr(torch.cat([s.ph(h), s.pf(f)], dim=1) + s.pos); return s.out(z[:, -T:]).transpose(1, 2)
def train_seq(kind, hid, layers, drop, lr, wd, epochs, seed=0):
    torch.manual_seed(seed); m = Seq(kind, hid, layers, drop).to(dev); opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=wd)
    tens = lambda a: torch.tensor(a, device=dev)
    h, f, b, y = (tens(a[dtr]) for a in (Hin, Fin, Bn, Rn)); hv, fv, bv = (tens(a[dva]) for a in (Hin, Fin, Bn))
    ymask = ~torch.isnan(y); y = torch.nan_to_num(y); n = len(h)
    for ep in range(epochs):
        m.train(); perm = torch.randperm(n, device=dev)
        for i in range(0, n, 32):
            j = perm[i:i + 32]; p = m(h[j], f[j], b[j]); loss = (torch.abs(p - y[j]) * ymask[j]).sum() / ymask[j].sum()
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    m.eval()
    with torch.no_grad(): pv = m(hv, fv, bv).cpu().numpy() * rs
    return float(np.nanmean(np.abs(B[dva] + pv - Yf[dva])))
def obj_seq(kind):
    def f(t):
        return train_seq(kind, t.suggest_categorical("hid", [32, 64, 128]), t.suggest_int("layers", 1, 3), t.suggest_float("drop", 0.0, 0.4),
                         t.suggest_float("lr", 1e-4, 3e-3, log=True), t.suggest_float("wd", 1e-6, 1e-2, log=True), t.suggest_int("epochs", 20, 120, step=20))
    return f
# MLP on hourly tabular rows
Zt = torch.tensor(Ztr, dtype=torch.float32, device=dev); Zv = torch.tensor(Zva, dtype=torch.float32, device=dev)
Yt = torch.tensor(np.stack([np.nan_to_num(TGT[c][tr_idx]) for c in COR], 1) / rs, dtype=torch.float32, device=dev)
def obj_mlp(t):
    hid, nl, drop = t.suggest_categorical("hid", [64, 128, 256, 512]), t.suggest_int("layers", 1, 4), t.suggest_float("drop", 0.0, 0.5)
    lr, wd, ep = t.suggest_float("lr", 1e-4, 3e-3, log=True), t.suggest_float("wd", 1e-6, 1e-2, log=True), t.suggest_int("epochs", 10, 60, step=10)
    torch.manual_seed(0); layers, d = [], Zt.shape[1]
    for i in range(nl): layers += [nn.Linear(d, hid), nn.GELU(), nn.Dropout(drop)]; d = hid
    m = nn.Sequential(*layers, nn.Linear(d, 2)).to(dev); opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=wd)
    for e in range(ep):
        perm = torch.randperm(len(Zt), device=dev)
        for i in range(0, len(Zt), 256):
            j = perm[i:i + 256]; loss = torch.abs(m(Zt[j]) - Yt[j]).mean(); opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    with torch.no_grad(): p = m(Zv).cpu().numpy() * rs
    return mae({c: p[:, k] for k, c in enumerate(COR)}, va_idx)
for name, obj, n in ((("MLP（表格）", obj_mlp, 25), ("GRU（序列）", obj_seq("gru"), 20), ("TCN（序列）", obj_seq("tcn"), 20), ("Transformer（序列）", obj_seq("transformer"), 15)) if MODE in ("dl", "all") else ()):
    st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=0)); st.optimize(obj, n_trials=max(3, int(n * SCALE)))
    RESULTS[name] = dict(MAE=round(st.best_value, 1), params=st.best_params, trials=len(st.trials)); print(name, RESULTS[name], f"{time.time()-t0:.0f}s", flush=True)

out = dict(note="selection on tuning months 2025-11..2026-01, training ≤2025-10-24; MAE averaged over CN and SC (MW); test period not used",
           baselines={k: round(v, 1) for k, v in BASELINES.items()}, models=RESULTS)
json.dump(out, open(f"results/forecast_model_search_{MODE}_{'_'.join(FAMS) if MODE == 'tab' else 'all'}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
print(json.dumps(out, ensure_ascii=False, indent=1, default=str))
