# 走廊潮流次日預測 v2：修正日曆編碼（2025 年檔為 Big5）、加入太陽能估計特徵、改預測與前一日之差、
# 不確定區間比較「固定符合預測」與「自適應符合預測 ACI（Gibbs & Candès, 2021）」：每日以前一日實際誤差更新 α
import pandas as pd, numpy as np, glob, json, lightgbm as lgb, warnings
warnings.filterwarnings("ignore")
F = pd.read_csv("results/flows_10min_all.csv", parse_dates=["DATETIME"]).set_index("DATETIME").resample("1h").mean()
F.columns = [c.replace("潮流", "") for c in F.columns]
targets = ["中送北", "南送中", "中送東", "南送東"]
W = []
for f in sorted(glob.glob("data_raw/weather_forecast/openmeteo_prevday1_*.csv")):
    n = f.split("prevday1_")[1][:-4]; w = pd.read_csv(f, parse_dates=["time"]).set_index("time")
    w.columns = [n + "_" + c.replace("_previous_day1", "") for c in w.columns]; W.append(w)
W = pd.concat(W, axis=1)
hol = []
for f in sorted(glob.glob("data_raw/gaps/14718_*.csv")):
    for enc in ("utf-8-sig", "big5"):
        try:
            c = pd.read_csv(f, encoding=enc)
            if "西元日期" in c.columns: hol.append(c[["西元日期", "是否放假"]])
            break
        except Exception: continue
hol = pd.concat(hol).drop_duplicates("西元日期"); hol["d"] = pd.to_datetime(hol["西元日期"].astype(str)); hol = hol.set_index("d")["是否放假"].astype(int)
cap = pd.read_csv("data_raw/gaps/160061_00.csv", encoding="utf-8-sig"); cap["ym"] = pd.to_datetime(cap["日期(年/月)"].astype(str), format="%Y%m")
cap = cap.set_index("ym")["再生能源發電裝置_太陽光電(數值)"].astype(float)
cap = cap.reindex(pd.date_range(cap.index.min(), "2026-12-01", freq="MS")).ffill()
df = F[targets].copy()
df["hour"] = df.index.hour; df["dow"] = df.index.dayofweek; df["month"] = df.index.month
d = df.index.normalize(); known = d.isin(hol.index)
df["holiday"] = np.where(known, (d.map(hol).fillna(0) == 2).astype(int), (df["dow"] >= 5).astype(int)); df["calendar_known"] = known.astype(int)
df["solar_cap_MW"] = cap.reindex(df.index.to_period("M").to_timestamp()).values
df = df.join(W, how="left")
rad = [c for c in W.columns if "shortwave" in c and not c.startswith("north")]
df["solar_est_MW"] = df[rad].mean(axis=1) / 1000 * df["solar_cap_MW"] * 0.8          # 日射量預報（kW/m²）× 裝置容量 × 0.8（固定系統效率假設）
df["solar_est_lag24"] = df["solar_est_MW"].shift(24); df["solar_est_delta"] = df["solar_est_MW"] - df["solar_est_lag24"]
for t in targets:
    for L in (24, 48, 168): df[f"{t}_lag{L}"] = df[t].shift(L)
    df[f"{t}_mean24"] = df[t].shift(24).rolling(24).mean()
wcols = list(W.columns) + ["solar_est_MW", "solar_est_delta"]
train_blocks = [("2024-05-01", "2024-10-31"), ("2024-12-01", "2025-02-28"), ("2025-07-01", "2025-09-30")]
sel = lambda rngs: pd.concat([df.loc[a:b + " 23:59"] for a, b in rngs])
TR = sel(train_blocks); VA = df.loc["2025-11-01":"2026-06-30 23:59"]; TR12 = sel(train_blocks[:2]); CAL = sel(train_blocks[2:])
def fit(X, feats, y, quantile=None):
    kw = dict(objective="quantile", alpha=quantile) if quantile else {}
    k = ~np.isnan(y); m = lgb.LGBMRegressor(**kw, n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=30, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)
    m.fit(X.loc[k, feats], y[k]); return m
def met(y, p):
    k = ~(np.isnan(y) | np.isnan(p)); y, p = y[k], p[k]
    return dict(MAE=float(np.mean(np.abs(y - p))), RMSE=float(np.sqrt(np.mean((y - p) ** 2))), sign=float(np.mean(np.sign(y) == np.sign(p))), n=int(k.sum()))
rows, res, pred = [], {}, pd.DataFrame(index=VA.index)
ALPHA, GAMMA = 0.10, 0.02
for t in targets:
    base = ["hour", "dow", "month", "holiday", "solar_cap_MW", f"{t}_lag24", f"{t}_lag48", f"{t}_lag168", f"{t}_mean24"]
    feats = base + wcols; r = {}
    r["persistence(前一日)"] = met(VA[t].values, VA[f"{t}_lag24"].values)
    m1 = fit(TR, base, TR[t].values); r["LGBM_無天氣"] = met(VA[t].values, m1.predict(VA[base]))
    m2 = fit(TR, feats, TR[t].values); r["LGBM_天氣預報"] = met(VA[t].values, m2.predict(VA[feats]))
    # 差值模型：預測 y − y(前一日同時)
    m3 = fit(TR, feats, (TR[t] - TR[f"{t}_lag24"]).values); p3 = VA[f"{t}_lag24"].values + m3.predict(VA[feats])
    r["LGBM_天氣預報_差值"] = met(VA[t].values, p3); pred[f"{t}_pred"] = p3; pred[t] = VA[t]
    # 不確定區間：校準殘差（區塊 1–2 擬合、區塊 3 校準）
    mc = fit(TR12, feats, (TR12[t] - TR12[f"{t}_lag24"]).values)
    c = CAL.dropna(subset=[t, f"{t}_lag24"]); cal_res = list(np.abs(c[t].values - (c[f"{t}_lag24"].values + mc.predict(c[feats]))))
    y = VA[t].values; static_q = np.quantile(cal_res, 1 - ALPHA)
    cov_s, w_s, cov_a, w_a = [], [], [], []
    hist = list(cal_res); a_t = ALPHA
    for day, idx in pd.Series(np.arange(len(VA)), index=VA.index).groupby(VA.index.normalize()):
        ii = idx.values; q_a = np.quantile(hist[-2000:], min(max(1 - a_t, 0.0), 1.0))
        pred.loc[VA.index[ii], f"{t}_q_aci"] = q_a                                  # 當日開始前就決定的區間半寬（給決策實驗用）
        yy, pp = y[ii], p3[ii]; ok = ~(np.isnan(yy) | np.isnan(pp))
        if ok.sum() == 0: continue
        e = np.abs(yy[ok] - pp[ok])
        cov_s += list(e <= static_q); w_s += [2 * static_q] * ok.sum()
        cov_a += list(e <= q_a); w_a += [2 * q_a] * ok.sum()
        err_rate = np.mean(e > q_a); a_t = a_t + GAMMA * (ALPHA - err_rate)       # ACI 更新（當日結束後才用到實際值）
        hist += list(e)
    r["LGBM_天氣預報_差值"].update(固定區間覆蓋率=float(np.mean(cov_s)), 固定區間寬度=float(np.mean(w_s)), ACI覆蓋率=float(np.mean(cov_a)), ACI寬度=float(np.mean(w_a)))
    # 逐時區間：分位數迴歸（QR，5%/95%）與符合化分位數迴歸（CQR，Romano et al., 2019；區塊 1–2 擬合、區塊 3 校準）
    dTR, dTR12 = (TR[t] - TR[f"{t}_lag24"]).values, (TR12[t] - TR12[f"{t}_lag24"]).values
    lag_va = VA[f"{t}_lag24"].values
    qlo = lag_va + fit(TR, feats, dTR, ALPHA / 2).predict(VA[feats]); qhi = lag_va + fit(TR, feats, dTR, 1 - ALPHA / 2).predict(VA[feats])
    m_lo, m_hi = fit(TR12, feats, dTR12, ALPHA / 2), fit(TR12, feats, dTR12, 1 - ALPHA / 2)
    sc = np.maximum((c[f"{t}_lag24"].values + m_lo.predict(c[feats])) - c[t].values, c[t].values - (c[f"{t}_lag24"].values + m_hi.predict(c[feats])))
    Qc = np.quantile(sc, min(1.0, np.ceil((len(sc) + 1) * (1 - ALPHA)) / len(sc)))
    clo = lag_va + m_lo.predict(VA[feats]) - Qc; chi = lag_va + m_hi.predict(VA[feats]) + Qc
    pred[f"{t}_qr_lo"], pred[f"{t}_qr_hi"], pred[f"{t}_cqr_lo"], pred[f"{t}_cqr_hi"] = qlo, qhi, clo, chi
    ok = ~(np.isnan(y) | np.isnan(qlo))
    r["LGBM_天氣預報_差值"].update(QR覆蓋率=float(np.mean((y[ok] >= qlo[ok]) & (y[ok] <= qhi[ok]))), QR寬度=float(np.mean(qhi[ok] - qlo[ok])),
                              CQR覆蓋率=float(np.mean((y[ok] >= clo[ok]) & (y[ok] <= chi[ok]))), CQR寬度=float(np.mean(chi[ok] - clo[ok])))
    # 決策實驗用：多個名目水準（只輸出區間，不改上面主表）。ACI 與上面同一套更新規則，只換 α；QR/CQR 換分位數水準
    for a_nom in (0.05, 0.10, 0.20, 0.30):
        hist2 = list(cal_res); a2 = a_nom
        for day, idx in pd.Series(np.arange(len(VA)), index=VA.index).groupby(VA.index.normalize()):
            ii = idx.values; q2 = np.quantile(hist2[-2000:], min(max(1 - a2, 0.0), 1.0))
            pred.loc[VA.index[ii], f"{t}_q_aci_{a_nom:.2f}"] = q2
            yy, pp = y[ii], p3[ii]; ok2 = ~(np.isnan(yy) | np.isnan(pp))
            if ok2.sum() == 0: continue
            e = np.abs(yy[ok2] - pp[ok2]); a2 = a2 + GAMMA * (a_nom - np.mean(e > q2)); hist2 += list(e)
        if a_nom == 0.10: continue                                              # 0.10 已在上面
        lo_m, hi_m = fit(TR, feats, dTR, a_nom / 2), fit(TR, feats, dTR, 1 - a_nom / 2)
        pred[f"{t}_qr_lo_{a_nom:.2f}"], pred[f"{t}_qr_hi_{a_nom:.2f}"] = lag_va + lo_m.predict(VA[feats]), lag_va + hi_m.predict(VA[feats])
        l12, h12 = fit(TR12, feats, dTR12, a_nom / 2), fit(TR12, feats, dTR12, 1 - a_nom / 2)
        sc2 = np.maximum((c[f"{t}_lag24"].values + l12.predict(c[feats])) - c[t].values, c[t].values - (c[f"{t}_lag24"].values + h12.predict(c[feats])))
        Q2 = np.quantile(sc2, min(1.0, np.ceil((len(sc2) + 1) * (1 - a_nom)) / len(sc2)))
        pred[f"{t}_cqr_lo_{a_nom:.2f}"], pred[f"{t}_cqr_hi_{a_nom:.2f}"] = lag_va + l12.predict(VA[feats]) - Q2, lag_va + h12.predict(VA[feats]) + Q2
    for nm in ("qr_lo", "qr_hi", "cqr_lo", "cqr_hi"): pred[f"{t}_{nm}_0.10"] = pred[f"{t}_{nm}"]
    res[t] = r
    for k, v in r.items():
        rows.append((t, k, round(v["MAE"]), round(v["RMSE"]), round(v["sign"] * 100, 1),
                     *(round(v[x] * (100 if "率" in x else 1), 1) if x in v else None for x in ["固定區間覆蓋率", "固定區間寬度", "ACI覆蓋率", "ACI寬度", "QR覆蓋率", "QR寬度", "CQR覆蓋率", "CQR寬度"])))
out = pd.DataFrame(rows, columns=["走廊", "方法", "MAE", "RMSE", "方向正確%", "固定區間覆蓋%", "固定寬度", "ACI覆蓋%", "ACI寬度", "QR覆蓋%", "QR寬度", "CQR覆蓋%", "CQR寬度"])
out.to_csv("results/flow_forecast_v2_metrics.csv", index=False, encoding="utf-8-sig"); pred.to_csv("results/flow_forecast_v2_val_predictions.csv")
json.dump(res, open("results/flow_forecast_v2_metrics.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("日曆對應比例：訓練 %.2f、驗證 %.2f" % (TR.calendar_known.mean(), VA.calendar_known.mean()))
print(out.to_string(index=False))
