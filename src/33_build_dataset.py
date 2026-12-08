# 建立「全部可用資料」的特徵＋標註資料集（使用者 2026-12-01 指示：先整理資料集，特徵學習之後再做）。
# 在 Ubuntu 執行：.venv/bin/python src/33_build_dataset.py
# 輸出 results/dataset/：
#   hourly.csv.gz        每列＝決策日 D 的某一小時；欄位前綴 f_ 特徵、y_ 標註、key 欄位（date, hour, split）
#   sequences.npz        給深度學習（特徵學習）：過去 168 小時原始序列、決策日 24 小時已知輸入、標註
#   data_dictionary.csv  每個欄位的來源、對齊方式（相對 D 的哪一天）、單位、授權
# 時間對齊原則：每個特徵都必須在 D 的前一晚 24:00 之前就拿得到（見 data_dictionary 的 align 欄）。
import importlib.util, glob, json, os, re, numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
spec = importlib.util.spec_from_file_location("ft", "src/24_final_test.py"); ft = importlib.util.module_from_spec(spec); spec.loader.exec_module(ft)
T, L = 24, ft.LREF
OUT = "results/dataset"; os.makedirs(OUT, exist_ok=True)
D0, D1 = pd.Timestamp("2024-05-01"), pd.Timestamp("2026-06-30")
DICT = []
def note(col, source, align, unit, license="政府資料開放授權第 1 版", remark=""):
    DICT.append(dict(column=col, source=source, align=align, unit=unit, license=license, remark=remark))

# ---------- 1. corridor flows (hourly) ----------
F = pd.read_csv("results/flows_10min_all.csv", parse_dates=["DATETIME"]).set_index("DATETIME").resample("1h").mean()
F.columns = ["CN", "CE", "SC", "SE"]      # 中送北, 中送東, 南送中, 南送東
COR = ["CN", "SC", "CE", "SE"]
Y = {}
for d in pd.date_range("2024-04-01", D1, freq="D"):
    x = F.loc[d:d + pd.Timedelta(hours=23), COR]
    if len(x) == T and not x.isna().any().any(): Y[d] = x.values.T       # (4,24)

# ---------- 2. calendar ----------
hol = []
for f in sorted(glob.glob("data_raw/gaps/14718_*.csv")):
    for enc in ("utf-8-sig", "big5"):
        try:
            c = pd.read_csv(f, encoding=enc)
            if "西元日期" in c.columns: hol.append(c[["西元日期", "是否放假"]]); break
        except Exception: continue
hol = pd.concat(hol).drop_duplicates("西元日期"); hol.index = pd.to_datetime(hol["西元日期"].astype(str))
OFFS = (hol["是否放假"].astype(int) == 2)
def off(d): return bool(OFFS.get(d, d.dayofweek >= 5))
def streak(d):
    k = 0
    while off(d - pd.Timedelta(days=k)) and k < 15: k += 1
    return k
def season(m): return {12: 0, 1: 0, 2: 0, 3: 1, 4: 1, 5: 1, 6: 2, 7: 2, 8: 2, 9: 3, 10: 3, 11: 3}[m]

# ---------- 3. weather forecast (Open-Meteo previous_day1, for D) ----------
WF = []
# the five points available when the frozen dataset was built; the 12-point files are read by src/34
for f in [f"data_raw/weather_forecast/openmeteo_prevday1_{p}.csv" for p in ("central", "east", "north", "offshore_changhua", "south")]:
    n = f.split("prevday1_")[1][:-4]; w = pd.read_csv(f, parse_dates=["time"]).set_index("time")
    w.columns = [f"{n}_{c.replace('_previous_day1', '')}" for c in w.columns]; WF.append(w)
WF = pd.concat(WF, axis=1)

# ---------- 4. weather observed (NASA POWER hourly, LST) ----------
WO = []
for pt in ("north", "central", "south", "east", "offshore_changhua"):
    parts = []
    for f in sorted(glob.glob(f"data_raw/weather/nasapower_{pt}_*.csv")):
        lines = open(f, encoding="utf-8").read().splitlines(); k = [i for i, l in enumerate(lines) if "END HEADER" in l][0]
        x = pd.read_csv(f, skiprows=k + 1); x.index = pd.to_datetime(dict(year=x.YEAR, month=x.MO, day=x.DY, hour=x.HR))
        parts.append(x[["ALLSKY_SFC_SW_DWN", "WS50M", "WS10M", "T2M"]])
    x = pd.concat(parts); x = x[~x.index.duplicated()].replace(-999, np.nan); x.columns = [f"{pt}_{c}" for c in x.columns]; WO.append(x)
WO = pd.concat(WO, axis=1)

# ---------- 5. electricity trading platform (day-ahead, hourly for D) ----------
def etp(name):
    xs = [pd.read_csv(f, encoding="utf-8-sig") for f in sorted(glob.glob(f"data_raw/etp/{name}_*.csv"))]
    x = pd.concat(xs); return x
sp = etp("ExportSettlePrice"); sp.index = pd.to_datetime(dict(year=sp["年度"], month=sp["月份"], day=sp["日期"])) + pd.to_timedelta(sp["時間"].str[:2].astype(int), unit="h")
sp = sp.iloc[:, 4:].apply(pd.to_numeric, errors="coerce"); sp.columns = ["price_dReg", "price_realtime", "price_supp", "price_EdReg"]
def capt(name, label):
    x = etp(name); x.index = pd.to_datetime(dict(year=x["年度"], month=x["月份"], day=x["日期"])) + pd.to_timedelta(x["時間"].str[:2].astype(int), unit="h")
    vals = x.iloc[:, 5:].apply(pd.to_numeric, errors="coerce"); vals.columns = [f"{label}_{c.split('(')[0]}" for c in vals.columns]
    vals["who"] = x["身份別"].values; out = vals.groupby([vals.index, "who"]).sum().unstack("who")
    out.columns = [f"{a}_{b}" for a, b in out.columns]; return out
awd = capt("ExportAwardedCapacity", "award"); bid = capt("ExportBiddingCapacity", "bid")
ETPH = pd.concat([sp, awd, bid], axis=1); ETPH = ETPH[~ETPH.index.duplicated()]
def etpd(name):
    x = etp(name); x.index = pd.to_datetime(dict(year=x["年度"], month=x["月份"], day=x["日期"])); return x
tpc = etpd("ExportTPCBaseInformation").iloc[:, 3:].apply(pd.to_numeric, errors="coerce"); tpc.columns = ["tpc_" + c.split("(")[0] for c in tpc.columns]
qse = etpd("ExportQSEBaseInformation").iloc[:, 3:].apply(pd.to_numeric, errors="coerce"); qse.columns = ["qse_" + c.split("(")[0] for c in qse.columns]
reg = etpd("ExportQSERegistrationCapacity"); reg["v"] = pd.to_numeric(reg["註冊參與容量(MW)"], errors="coerce")
reg = reg.groupby([reg.index, "資源類別"])["v"].sum().unstack(); reg.columns = ["reg_" + c for c in reg.columns]
ETPD = pd.concat([tpc[~tpc.index.duplicated()], qse[~qse.index.duplicated()], reg], axis=1)

# ---------- 6. Taipower daily supply & demand (D-2) ----------
sd = pd.read_csv("data_raw/taipower_daily_supply_demand_001.csv", encoding="utf-8-sig"); sd.index = pd.to_datetime(sd["日期"].astype(str))
sd = sd.drop(columns=["日期"]).apply(pd.to_numeric, errors="coerce"); sd.columns = ["sd_" + re.sub(r"[()（）%#\s]", "_", c) for c in sd.columns]

# ---------- 7. monthly statistics (month m-2) and PV capacity (m-1) ----------
def monthly(path, prefix):
    x = pd.read_csv(path, encoding="utf-8-sig"); x.index = pd.to_datetime(x.iloc[:, 0].astype(str), format="%Y%m")
    x = x.drop(columns=[x.columns[0], "單位"]).apply(pd.to_numeric, errors="coerce"); x.columns = [prefix + re.sub(r"\(數值\)|\s", "", c) for c in x.columns]; return x
MG = monthly("data_raw/moeaea_monthly_generation_by_source.csv", "mgen_"); MR = monthly("data_raw/moeaea_monthly_RE_generation.csv", "mre_")
cap = pd.read_csv("data_raw/gaps/160061_00.csv", encoding="utf-8-sig"); cap.index = pd.to_datetime(cap["日期(年/月)"].astype(str), format="%Y%m")
capcols = [c for c in cap.columns if "(數值)" in c]; CAP = cap[capcols].apply(pd.to_numeric, errors="coerce"); CAP.columns = ["cap_" + c.replace("(數值)", "") for c in capcols]


# ---------- build rows ----------
def last_same_type(d):
    for k in range(1, 15):
        e = d - pd.Timedelta(days=k)
        if e in Y and off(e) == off(d): return Y[e]
    return None
def get(dct, d): return dct.get(d)
days = [d for d in pd.date_range(D0, D1, freq="D") if d in Y]
def split(d):
    if d >= pd.Timestamp("2026-02-01"): return "test_used"
    if d >= pd.Timestamp("2025-11-01"): return "tune"
    return "train"
rows = []
nanb = np.full((4, T), np.nan)
for d in days:
    y1, y2, y7, y8 = (Y.get(d - pd.Timedelta(days=k), nanb) for k in (1, 2, 7, 8))
    ys = last_same_type(d); ys = nanb if ys is None else ys
    hrs = pd.date_range(d, periods=T, freq="h")
    wf = WF.reindex(hrs); wo = WO.reindex(hrs - pd.Timedelta(days=2)); eh = ETPH.reindex(hrs)
    ed = ETPD.reindex([d - pd.Timedelta(days=1)]).iloc[0]; sdd = sd.reindex([d - pd.Timedelta(days=2)]).iloc[0]
    m2 = (pd.Timestamp(d.year, d.month, 1) - pd.DateOffset(months=2)); m1 = (pd.Timestamp(d.year, d.month, 1) - pd.DateOffset(months=1))
    mg = MG.reindex([m2]).iloc[0]; mr = MR.reindex([m2]).iloc[0]; cp = CAP.reindex([m1]).iloc[0]
    wk = [Y.get(d - pd.Timedelta(days=k)) for k in range(1, 8)]; wk = np.stack([w for w in wk if w is not None]) if any(w is not None for w in wk) else None
    base = dict(date=d.date(), split=split(d),
                f_cal_dow=d.dayofweek, f_cal_month=d.month, f_cal_doy=d.dayofyear, f_cal_season=season(d.month), f_cal_warm=int(5 <= d.month <= 10),
                f_cal_off_tomorrow=int(off(d)), f_cal_off_today=int(off(d - pd.Timedelta(days=1))), f_cal_off_dayafter=int(off(d + pd.Timedelta(days=1))),
                f_cal_transition=2 * int(off(d - pd.Timedelta(days=1))) + int(off(d)), f_cal_off_streak=streak(d), f_cal_off_streak_prev=streak(d - pd.Timedelta(days=1)))
    for k, c in enumerate(COR):
        base.update({f"f_flow_{c}_prev_mean": np.nanmean(y1[k]), f"f_flow_{c}_prev_std": np.nanstd(y1[k]), f"f_flow_{c}_prev_min": np.nanmin(y1[k]),
                     f"f_flow_{c}_prev_max": np.nanmax(y1[k]), f"f_flow_{c}_prev_maxabs": np.nanmax(np.abs(y1[k])),
                     f"f_flow_{c}_prev_rev_hours": float(np.sum(y1[k] < 0)), f"f_flow_{c}_prev_exc_hours": float(np.sum(np.abs(y1[k]) > L)),
                     f"f_flow_{c}_prev_last": y1[k, -1], f"f_flow_{c}_week_mean": np.nanmean(wk[:, k]) if wk is not None else np.nan})
    for c in ETPD.columns: base["f_etpd_" + c] = ed[c]
    for c in sd.columns: base["f_" + c] = sdd[c]
    for c in MG.columns: base["f_" + c] = mg[c]
    for c in MR.columns: base["f_" + c] = mr[c]
    for c in CAP.columns: base["f_" + c] = cp[c]
    rad_cols = [c for c in WF.columns if "shortwave" in c and not c.startswith("north")]
    for c in WF.columns: base[f"f_wf_daysum_{c}"] = wf[c].sum() if "shortwave" in c else wf[c].mean()
    for h in range(T):
        r = dict(base); r["hour"] = h; r["f_cal_hour"] = h
        for k, c in enumerate(COR):
            r.update({f"f_flow_{c}_lag24": y1[k, h], f"f_flow_{c}_lag48": y2[k, h], f"f_flow_{c}_lag168": y7[k, h], f"f_flow_{c}_lagsame": ys[k, h],
                      f"f_flow_{c}_d24": y1[k, h] - y2[k, h], f"f_flow_{c}_d168": y1[k, h] - y8[k, h]})
        for c in WF.columns: r["f_wf_" + c] = wf[c].values[h]
        for c in WO.columns: r["f_wo_" + c] = wo[c].values[h]
        for c in ETPH.columns: r["f_etph_" + c] = eh[c].values[h]
        r["f_pv_proxy"] = np.nanmean(wf[rad_cols].values[h]) / 1000 * cp.get("cap_再生能源發電裝置_太陽光電", np.nan) * 0.8
        for k, c in enumerate(COR):
            yv = Y[d][k, h]; r[f"y_flow_{c}"] = yv
        r["y_exceed_CN"] = int(abs(Y[d][0, h]) > L); r["y_exceed_SC"] = int(abs(Y[d][1, h]) > L)
        rows.append(r)
X = pd.DataFrame(rows)

# ---------- hindsight-optimal storage decisions (labels) ----------
Ad, Ac = ft.amat(ft.SCEN[ft.MAIN][0]), ft.amat(ft.SCEN[ft.MAIN][1])
for end, r in (("N", 0), ("S", 2)):
    for Pw in (250, 500, 1000):
        lab = {}
        for d in days:
            a = [0, 0, 0]; a[r] = Pw; c, dd = ft.solve(Y[d][:2], Y[d][:2], Ad, Ac, a, L); lab[d.date()] = dd[r] - c[r]
        col = f"y_opt_net_{end}{Pw}"
        X[col] = [lab[dt][h] for dt, h in zip(X.date, X.hour)]
        X[f"y_opt_class_{end}{Pw}"] = np.select([X[col] > 0.01 * Pw, X[col] < -0.01 * Pw], [1, -1], 0)
X.to_csv(f"{OUT}/hourly.csv.gz", index=False, compression="gzip")

# ---------- data dictionary ----------
for c in X.columns:
    if c in ("date", "split", "hour"): note(c, "key", "", "", "", "split: train / tune / test_used（測試期已用過一次，新方法不得用它挑選）"); continue
    if c.startswith("f_cal_"): note(c, "政府行政機關辦公日曆（14718）", "D 當天（事先已知）", "類別／數字")
    elif c.startswith("f_flow_"): note(c, "台電各區域間電力潮流（37326＋網頁封存）", "D−1 以前", "MW", remark="CN 中送北、SC 南送中、CE 中送東、SE 南送東")
    elif c.startswith("f_wf_"): note(c, "Open-Meteo Previous Runs（前一日預報）", "D 當天（D−1 發布的預報）", "W/m²、°C、km/h", "CC BY 4.0")
    elif c.startswith("f_wo_"): note(c, "NASA POWER 逐時實測（再分析）", "D−2（保守考量資料延遲）", "W/m²、m/s、°C", "NASA 公開資料")
    elif c.startswith("f_etph_"): note(c, "電力交易平台 日前市場（結清價格、得標／投標容量）", "D 當天（D−1 16:00 公布）", "元/MW、MW")
    elif c.startswith("f_etpd_"): note(c, "電力交易平台 每日資訊（台電能力上限、合格交易者、註冊容量）", "D−1", "MW、家數")
    elif c.startswith("f_sd_"): note(c, "台電 過去電力供需資訊（每日）", "D−2（保守）", "萬瓩、百萬度、%")
    elif c.startswith("f_mgen_") or c.startswith("f_mre_"): note(c, "能源署 每月發電量統計", "前兩個月", "百萬度／千度")
    elif c.startswith("f_cap_"): note(c, "能源署 再生能源裝置容量（160061）", "上個月", "MW")
    elif c == "f_pv_proxy": note(c, "推導：預報日射量（非北區平均）× 上月太陽光電裝置容量 × 0.8", "D 當天", "MW")
    elif c.startswith("y_flow_"): note(c, "台電各區域間電力潮流", "標註：D 當天實際", "MW")
    elif c.startswith("y_exceed_"): note(c, "推導：|實際潮流| > 2,460 MW", "標註", "0/1")
    elif c.startswith("y_opt_net_"): note(c, "推導：事後最佳排程（已知當天實際潮流的線性規劃；主補償情境；L=2,460）", "標註", "MW，正＝放電")
    elif c.startswith("y_opt_class_"): note(c, "推導：事後最佳排程的動作類別（1 放電、0 不動、−1 充電；門檻 1% 額定功率）", "標註", "類別")
pd.DataFrame(DICT).to_csv(f"{OUT}/data_dictionary.csv", index=False, encoding="utf-8-sig")

# ---------- sequences for representation learning ----------
hist_ch = COR + list(WO.columns)
fut_ch = list(WF.columns) + list(ETPH.columns) + ["off_tomorrow", "off_today", "hour_sin", "hour_cos"]
Hs, Fs, Ys, Os, Ds = [], [], [], [], []
for d in days:
    hrs_h = pd.date_range(d - pd.Timedelta(hours=168), periods=168, freq="h")
    fl = F.reindex(hrs_h)[COR].values; wo = WO.reindex(hrs_h - pd.Timedelta(days=1)).values      # obs weather lagged one more day (≈ D−2 at the end)
    Hs.append(np.concatenate([fl, wo], axis=1))
    hrs = pd.date_range(d, periods=T, freq="h"); h = np.arange(T)
    cal = np.stack([np.full(T, off(d)), np.full(T, off(d - pd.Timedelta(days=1))), np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24)], axis=1)
    Fs.append(np.concatenate([WF.reindex(hrs).values, ETPH.reindex(hrs).values, cal], axis=1))
    Ys.append(Y[d]); Ds.append(str(d.date()))
    Os.append(np.stack([X.loc[X.date == d.date(), f"y_opt_net_{e}{p}"].values for e in ("N", "S") for p in (250, 500, 1000)]))
np.savez_compressed(f"{OUT}/sequences.npz", hist=np.array(Hs, dtype=np.float32), fut=np.array(Fs, dtype=np.float32),
                    y_flow=np.array(Ys, dtype=np.float32), y_opt=np.array(Os, dtype=np.float32), dates=np.array(Ds),
                    hist_channels=np.array(hist_ch), fut_channels=np.array(fut_ch),
                    y_opt_order=np.array([f"{e}{p}" for e in ("N", "S") for p in (250, 500, 1000)]))

# ---------- summary ----------
feat = [c for c in X.columns if c.startswith("f_")]
grp = pd.Series([c.split("_")[1] if c.split("_")[1] not in ("flow",) else "flow" for c in feat]).value_counts()
summary = dict(rows=len(X), days=len(days), first=str(days[0].date()), last=str(days[-1].date()),
               split_days=X.groupby("split").date.nunique().to_dict(), n_features=len(feat), features_by_group=grp.to_dict(),
               n_labels=len([c for c in X.columns if c.startswith("y_")]),
               missing_share_by_group={g: round(float(X[[c for c in feat if (c.split('_')[1] == g)]].isna().mean().mean()), 3) for g in grp.index},
               seq_shapes=dict(hist=[len(days), 168, len(hist_ch)], fut=[len(days), T, len(fut_ch)]))
json.dump(summary, open(f"{OUT}/summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
print(json.dumps(summary, ensure_ascii=False, indent=1, default=str))
