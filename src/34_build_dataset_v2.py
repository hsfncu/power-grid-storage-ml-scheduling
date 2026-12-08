# 資料集 v2：在 v1（src/33）之外，加入「所有會影響發電量的氣象因子」（12 點 × 26 種前一日預報）、物理推算特徵、
# 氣象分類、發電種類特徵（使用者 2026-12-01 指示）。在 Ubuntu 執行：.venv/bin/python src/34_build_dataset_v2.py
# 輸出 results/dataset_v2/：hourly.csv.gz、sequences.npz、data_dictionary.csv、資料字典_v2.xlsx、summary.json
import glob, json, os, re, numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
OUT = "results/dataset_v2"; os.makedirs(OUT, exist_ok=True)
X = pd.read_csv("results/dataset/hourly.csv.gz", parse_dates=["date"])
X = X.drop(columns=[c for c in X.columns if c.startswith("f_wf_") or c == "f_pv_proxy"])   # 舊的 5 點 × 3 種預報由完整版取代
D1 = pd.read_csv("results/dataset/data_dictionary.csv"); D1 = D1[D1.column.isin(X.columns)]
DICT = D1.to_dict("records")
def note(col, source, align, unit, license="", remark=""):
    DICT.append(dict(column=col, source=source, align=align, unit=unit, license=license, remark=remark))
ts = X.date + pd.to_timedelta(X.hour, unit="h"); dd = X.date

# ---------- 1. full weather forecast: 12 points × 26 variables (hourly, for D) ----------
PTS = ["north", "central", "south", "east", "offshore_changhua", "taipei", "yunlin", "chiayi", "pingtung", "miaoli_offshore", "taichung_port", "kaohsiung"]
WF = []
for p in PTS:
    w = pd.read_csv(f"data_raw/weather_forecast/openmeteo_prevday1_full_{p}.csv", parse_dates=["time"]).set_index("time")
    w.columns = [f"{p}__{c}" for c in w.columns]; WF.append(w)
WF = pd.concat(WF, axis=1)
UNITS = dict(temperature_2m="°C", relative_humidity_2m="%", dew_point_2m="°C", apparent_temperature="°C", precipitation="mm", rain="mm",
             pressure_msl="hPa", surface_pressure="hPa", cloud_cover="%", wind_speed_10m="km/h", wind_speed_80m="km/h", wind_speed_120m="km/h",
             wind_speed_180m="km/h", wind_direction_10m="°", wind_direction_80m="°", wind_direction_120m="°", wind_gusts_10m="km/h",
             shortwave_radiation="W/m²", direct_radiation="W/m²", diffuse_radiation="W/m²", direct_normal_irradiance="W/m²",
             sunshine_duration="s", cape="J/kg", et0_fao_evapotranspiration="mm", vapour_pressure_deficit="kPa", weather_code="WMO code")
WH = WF.reindex(ts.values); WH.index = X.index
new = {}
for c in WF.columns:
    new["f_wx_" + c] = WH[c].values
    note("f_wx_" + c, "Open-Meteo Previous Runs（前一日預報，12 點 × 26 種）", "D 當天（D−1 發布的預報）", UNITS[c.split("__")[1]], "CC BY 4.0")
for p in PTS:   # wind direction as sin/cos (120 m)
    a = np.deg2rad(WH[f"{p}__wind_direction_120m"].values)
    new[f"f_wx_{p}__wdir120_sin"], new[f"f_wx_{p}__wdir120_cos"] = np.sin(a), np.cos(a)
    for s in ("sin", "cos"): note(f"f_wx_{p}__wdir120_{s}", "推導：120 m 風向的 sin／cos", "D 當天", "−1～1")

# ---------- 2. physics-derived features ----------
def col(p, v): return WH[f"{p}__{v}"].values
cap = X["f_cap_再生能源發電裝置_太陽光電"].values if "f_cap_再生能源發電裝置_太陽光電" in X else np.nan
capw = X[[c for c in X.columns if c.startswith("f_cap_") and "離岸" in c]].sum(axis=1).values if any("離岸" in c for c in X.columns) else np.nan
for p in PTS:
    rho = col(p, "surface_pressure") * 100 / (287.05 * (col(p, "temperature_2m") + 273.15))
    new[f"f_phys_air_density_{p}"] = rho; note(f"f_phys_air_density_{p}", "推導：空氣密度＝地面氣壓／(287.05×氣溫K)", "D 當天", "kg/m³")
def power_curve(v):  # generic offshore turbine, m/s → fraction of rated
    v = np.asarray(v, float); f = np.clip((v ** 3 - 3 ** 3) / (12 ** 3 - 3 ** 3), 0, 1); f[(v < 3) | (v > 25)] = 0; return f
for p in ("offshore_changhua", "miaoli_offshore", "taichung_port"):
    v = col(p, "wind_speed_120m") / 3.6; f = power_curve(v) * np.clip(new[f"f_phys_air_density_{p}"] / 1.225, 0.8, 1.2)
    new[f"f_phys_wind_cf_{p}"] = f; note(f"f_phys_wind_cf_{p}", "推導：120 m 風速經通用風機功率曲線（切入 3、額定 12、切出 25 m/s）× 空氣密度修正", "D 當天", "0～1 容量因數")
new["f_phys_wind_cf_offshore_mean"] = np.nanmean([new[f"f_phys_wind_cf_{p}"] for p in ("offshore_changhua", "miaoli_offshore")], axis=0)
note("f_phys_wind_cf_offshore_mean", "推導：彰化、苗栗外海容量因數平均", "D 當天", "0～1")
PV = ["south", "central", "yunlin", "chiayi", "pingtung", "kaohsiung"]
pvf = []
for p in PV:
    g = col(p, "shortwave_radiation"); tc = col(p, "temperature_2m") + g / 800 * 20      # cell temperature (NOCT approx.)
    f = g / 1000 * (1 - 0.004 * (tc - 25)); pvf.append(f)
    new[f"f_phys_pv_cf_{p}"] = f; note(f"f_phys_pv_cf_{p}", "推導：日射量/1000 ×（1−0.004×(電池溫度−25)），電池溫度＝氣溫＋日射/800×20", "D 當天", "相對出力")
new["f_phys_pv_mw_proxy"] = np.nanmean(pvf, axis=0) * cap * 0.8
note("f_phys_pv_mw_proxy", "推導：6 個太陽光電集中點的溫度修正出力平均 × 上月太陽光電裝置容量 × 0.8", "D 當天", "MW")
for p in ("taipei", "north", "kaohsiung"):
    new[f"f_phys_cdh_{p}"] = np.maximum(col(p, "temperature_2m") - 24, 0); note(f"f_phys_cdh_{p}", "推導：冷房度時 max(氣溫−24, 0)", "D 當天", "°C·h")

# ---------- 3. day-level weather aggregates and categories (from D forecast) ----------
W = pd.DataFrame(new, index=X.index); W["date"] = dd.values; W["hour"] = X.hour.values
daily = {}
for p in PTS:
    g = WF[[f"{p}__temperature_2m", f"{p}__relative_humidity_2m", f"{p}__cloud_cover", f"{p}__precipitation", f"{p}__shortwave_radiation", f"{p}__wind_speed_120m", f"{p}__wind_gusts_10m"]]
    agg = g.resample("D").agg(["mean", "max", "sum"])
    daily[f"f_wxd_{p}__temp_mean"] = agg[(f"{p}__temperature_2m", "mean")]; daily[f"f_wxd_{p}__temp_max"] = agg[(f"{p}__temperature_2m", "max")]
    daily[f"f_wxd_{p}__rh_mean"] = agg[(f"{p}__relative_humidity_2m", "mean")]; daily[f"f_wxd_{p}__cloud_mean"] = agg[(f"{p}__cloud_cover", "mean")]
    daily[f"f_wxd_{p}__precip_sum"] = agg[(f"{p}__precipitation", "sum")]; daily[f"f_wxd_{p}__ghi_sum"] = agg[(f"{p}__shortwave_radiation", "sum")]
    daily[f"f_wxd_{p}__wind120_mean"] = agg[(f"{p}__wind_speed_120m", "mean")]; daily[f"f_wxd_{p}__gust_max"] = agg[(f"{p}__wind_gusts_10m", "max")]
DY = pd.DataFrame(daily)
DY["_cloud_day_pv"] = WF[[f"{p}__cloud_cover" for p in PV]].between_time("08:00", "16:00").mean(axis=1).resample("D").mean()
for c in [c for c in DY.columns if not c.startswith("_")]:
    note(c, "推導：前一日預報的日統計（平均／最高／加總）", "D 當天", "同原變數")
def cut(x, edges, labels): return pd.cut(x, edges, labels=labels, right=False).astype("object")
CAT = pd.DataFrame(index=DY.index)
CAT["f_wcat_temp"] = cut(DY["f_wxd_taipei__temp_mean"], [-99, 16, 20, 24, 28, 99], [0, 1, 2, 3, 4])
CAT["f_wcat_humidity"] = cut(DY[[f"f_wxd_{p}__rh_mean" for p in PTS]].mean(axis=1), [0, 65, 80, 101], [0, 1, 2])
CAT["f_wcat_wind"] = cut((DY["f_wxd_offshore_changhua__wind120_mean"] + DY["f_wxd_miaoli_offshore__wind120_mean"]) / 2 / 3.6, [0, 5, 10, 99], [0, 1, 2])
CAT["f_wcat_sky"] = cut(DY["_cloud_day_pv"], [0, 30, 70, 101], [0, 1, 2])
CAT["f_wcat_rain"] = cut(DY[[f"f_wxd_{p}__precip_sum" for p in PTS]].mean(axis=1), [-1, 1, 10, 999], [0, 1, 2])
# gusts ≥ 62 km/h at any point flagged 278 of 606 days (offshore gusts are common) — use sustained land wind and low pressure instead
LAND = ["north", "central", "south", "east", "taipei", "yunlin", "chiayi", "pingtung", "kaohsiung"]
CAT["f_wcat_strong_wind"] = (WF[[f"{p}__wind_speed_10m" for p in LAND]].resample("D").max().max(axis=1) >= 39).astype(int)   # Beaufort ≥ 6 sustained, land
CAT["f_wcat_typhoon_low"] = (WF[[f"{p}__pressure_msl" for p in PTS]].resample("D").min().min(axis=1) < 990).astype(int)
wc = WF[[f"{p}__weather_code" for p in PV]].resample("D").max().max(axis=1)
CAT["f_wcat_weather_type"] = np.select([wc <= 3, wc <= 48, wc <= 67, wc <= 82, wc >= 95], [0, 1, 2, 3, 4], 2)   # 晴／多雲、霧、雨、陣雨、雷雨
CATDESC = {"f_wcat_temp": "溫度：台北日均溫 0 冷<16、1 涼16–20、2 溫和20–24、3 暖24–28、4 熱≥28 °C",
           "f_wcat_humidity": "濕度：12 點日均相對濕度 0 乾<65、1 中65–80、2 濕≥80 %",
           "f_wcat_wind": "風速：彰化＋苗栗外海 120 m 日均風速 0 弱<5、1 中5–10、2 強≥10 m/s",
           "f_wcat_sky": "天空：6 個太陽光電點 8–16 時平均雲量 0 晴<30、1 多雲30–70、2 陰≥70 %",
           "f_wcat_rain": "降雨：12 點日雨量平均 0 無雨<1、1 小雨1–10、2 大雨≥10 mm",
           "f_wcat_strong_wind": "強風：9 個陸上點任一點平均風速 ≥39 km/h（6 級）為 1",
           "f_wcat_typhoon_low": "颱風型低壓：12 點任一點海平面氣壓 <990 hPa 為 1",
           "f_wcat_weather_type": "天氣型態（太陽光電點當日最嚴重 WMO 代碼）：0 晴或多雲、1 霧、2 雨、3 陣雨、4 雷雨"}
for c, t in CATDESC.items(): note(c, "推導：前一日預報分類（固定區間）", "D 當天", "類別", "", t)
DAYF = pd.concat([DY.drop(columns=["_cloud_day_pv"]), CAT], axis=1); DAYF.index.name = "date"

# hourly temperature class at the load centre
new["f_wcat_temp_hourly"] = pd.cut(col("taipei", "temperature_2m"), [-99, 16, 20, 24, 28, 32, 99], labels=False, right=False)
note("f_wcat_temp_hourly", "推導：台北逐時氣溫分類 0<16、1 16–20、2 20–24、3 24–28、4 28–32、5 ≥32 °C", "D 當天", "類別")

# ---------- 4. generation-type features ----------
sd = pd.read_csv("data_raw/taipower_daily_supply_demand_001.csv", encoding="utf-8-sig"); sd.index = pd.to_datetime(sd["日期"].astype(str))
sd = sd.drop(columns=["日期"]).apply(pd.to_numeric, errors="coerce") * 10     # 萬瓩 → MW（比率欄位下面排除）
TYPEMAP = {  # (燃料別, 區域) — 區域依台電今日用電依區域別規則；通霄歸中（主情境 A）
 "核一": ("nuclear", "N"), "核二": ("nuclear", "N"), "核三": ("nuclear", "S"),
 "林口": ("coal", "N"), "台中": ("coal", "C"), "興達#": ("coal", "S"), "大林#": ("coal", "S"), "和平": ("coal", "N"), "麥寮": ("coal", "S"),
 "大潭": ("gas", "N"), "通霄": ("gas", "C"), "興達 (": ("gas", "S"), "南部": ("gas", "S"), "大林(": ("gas", "S"), "海湖": ("gas", "N"),
 "國光": ("gas", "N"), "新桃": ("gas", "N"), "星彰": ("gas", "C"), "星元": ("gas", "C"), "嘉惠": ("gas", "S"), "豐德": ("gas", "S"),
 "協和": ("oil", "N"), "氣渦輪": ("oil", "NA"), "離島": ("oil", "NA"), "汽電共生": ("cogen", "NA"),
 "德基": ("hydro", "C"), "青山": ("hydro", "C"), "谷關": ("hydro", "C"), "天輪": ("hydro", "C"), "馬鞍": ("hydro", "C"), "萬大": ("hydro", "C"),
 "大觀(": ("hydro", "C"), "鉅工": ("hydro", "C"), "卓蘭": ("hydro", "C"), "水里": ("hydro", "C"), "碧海": ("hydro", "N"), "立霧": ("hydro", "E"),
 "龍澗": ("hydro", "E"), "其他小水力": ("hydro", "NA"), "大觀二": ("pumped", "C"), "明潭": ("pumped", "C"), "風力發電": ("wind", "NA"), "太陽能發電": ("solar", "NA")}
def tmap(c):
    for k in sorted(TYPEMAP, key=len, reverse=True):
        if c.startswith(k): return TYPEMAP[k]
    return None
plant = {c: tmap(c) for c in sd.columns if tmap(c)}
unmapped = [c for c in sd.columns if c not in plant and "#" in c]
G = pd.DataFrame(index=sd.index)
for t in sorted({v[0] for v in plant.values()}):
    G[f"f_gen_type_{t}_peakMW"] = sd[[c for c, v in plant.items() if v[0] == t]].sum(axis=1, min_count=1)
    note(f"f_gen_type_{t}_peakMW", "推導：台電每日供需各電廠尖峰出力依燃料別加總", "D−2（保守）", "MW", "政府資料開放授權第 1 版")
for t in ("coal", "gas", "nuclear", "hydro"):
    for r in ("N", "C", "S"):
        cs = [c for c, v in plant.items() if v == (t, r)]
        if cs: G[f"f_gen_type_{t}_{r}_peakMW"] = sd[cs].sum(axis=1, min_count=1); note(f"f_gen_type_{t}_{r}_peakMW", "推導：同上，依區域分", "D−2（保守）", "MW", "政府資料開放授權第 1 版")
tot = G[[c for c in G.columns if c.count("_") == 4]].sum(axis=1)
for t in ("coal", "gas", "solar", "wind"):
    G[f"f_gen_share_{t}"] = G[f"f_gen_type_{t}_peakMW"] / tot; note(f"f_gen_share_{t}", "推導：尖峰出力占比", "D−2（保守）", "0～1")
G = G.shift(2, freq="D")    # D−2 alignment: value for date d comes from d−2
# annual capacity by type (previous year)
ac = pd.read_csv("data_raw/moeaea_annual_capacity.csv", encoding="utf-8-sig"); ac.index = ac["西元年"].astype(int)
keep = [c for c in ac.columns if c.endswith("_全國(統計數值)")]
AC = ac[keep].apply(pd.to_numeric, errors="coerce"); AC.columns = ["f_capyr_" + c.replace("_全國(統計數值)", "") for c in keep]
for c in AC.columns: note(c, "能源署 各發電種類裝置容量（年）", "前一年", "千瓩")

# ---------- merge ----------
X = pd.concat([X, pd.DataFrame(new, index=X.index)], axis=1)
X = X.merge(DAYF, left_on="date", right_index=True, how="left")
X = X.merge(G, left_on="date", right_index=True, how="left")
X = pd.concat([X, AC.reindex(X.date.dt.year - 1).set_axis(X.index)], axis=1)
X.to_csv(f"{OUT}/hourly.csv.gz", index=False, compression="gzip")

# ---------- dictionary, Excel ----------
DD = pd.DataFrame(DICT).drop_duplicates("column"); DD = DD[DD.column.isin(X.columns)]
DD["缺值比例"] = [round(float(X[c].isna().mean()), 3) for c in DD.column]
DD["建模可用"] = ["否（整欄空白或常數）" if c.startswith("f_") and X[c].nunique(dropna=True) <= 1 else ("是" if c.startswith("f_") else "") for c in DD.column]
GRP = {"cal": "日曆", "flow": "走廊潮流（過去）", "wx": "氣象預報（12點×26種）", "wxd": "氣象日統計", "wcat": "氣象分類", "phys": "物理推算",
       "wo": "天氣實測", "etph": "交易平台逐時", "etpd": "交易平台每日", "sd": "台電每日供需（各電廠）", "gen": "發電種類（燃料別／區域）",
       "mgen": "每月發電結構", "mre": "每月再生能源", "cap": "裝置容量（月）", "capyr": "裝置容量（年，依發電種類）"}
DD.insert(0, "類別", [(GRP.get(c.split("_")[1], "") if c.startswith("f_") else ("標註" if c.startswith("y_") else "索引")) for c in DD.column])
DD.to_csv(f"{OUT}/data_dictionary.csv", index=False, encoding="utf-8-sig")
S = DD[DD["類別"].isin(GRP.values())].groupby("類別").agg(欄位數=("column", "count"), 建模可用=("建模可用", lambda s: int((s == "是").sum())),
                                                         時間對齊=("align", "first"), 資料來源=("source", "first"))
with pd.ExcelWriter(f"{OUT}/資料字典_v2_20261201.xlsx", engine="openpyxl") as w:
    DD.rename(columns={"column": "欄位", "source": "資料來源", "align": "時間對齊（相對決策日 D）", "unit": "單位", "license": "授權", "remark": "備註"}).to_excel(w, index=False, sheet_name="欄位")
    S.to_excel(w, sheet_name="特徵群組摘要")
    pd.DataFrame([dict(分類=k, 說明=v) for k, v in CATDESC.items()] + [dict(分類="f_wcat_temp_hourly", 說明="台北逐時氣溫 6 類")]).to_excel(w, index=False, sheet_name="氣象分類定義")
    pd.DataFrame([dict(電廠欄位=k, 燃料別=v[0], 區域=v[1]) for k, v in plant.items()]).to_excel(w, index=False, sheet_name="電廠燃料區域對照")
    for sh, widths in (("欄位", [20, 46, 44, 26, 14, 34, 40, 10, 18]), ("特徵群組摘要", [30, 10, 10, 30, 56]), ("氣象分類定義", [24, 80]), ("電廠燃料區域對照", [30, 12, 8])):
        for i, wd in enumerate(widths): w.sheets[sh].column_dimensions[chr(65 + i)].width = wd

# ---------- sequences (representation learning) ----------
old = np.load("results/dataset/sequences.npz", allow_pickle=True)
dates = pd.to_datetime(old["dates"]); hrs_all = []
futc = list(WF.columns) + [k for k in new if k.startswith("f_phys_") or k.endswith("_sin") or k.endswith("_cos")]
FUT = []
for d in dates:
    hrs = pd.date_range(d, periods=24, freq="h"); a = WF.reindex(hrs).values
    sub = X.loc[X.date == d].sort_values("hour"); b = sub[[k for k in futc if k not in WF.columns]].values
    FUT.append(np.concatenate([a, b, old["fut"][list(dates).index(d)][:, -(old["fut"].shape[2] - 30):]], axis=1))
np.savez_compressed(f"{OUT}/sequences.npz", hist=old["hist"], fut=np.array(FUT, dtype=np.float32), y_flow=old["y_flow"], y_opt=old["y_opt"],
                    dates=old["dates"], hist_channels=old["hist_channels"],
                    fut_channels=np.array(futc + list(old["fut_channels"][30:])), y_opt_order=old["y_opt_order"])
feat = [c for c in X.columns if c.startswith("f_")]
summary = dict(rows=len(X), days=int(X.date.nunique()), n_features=len(feat), usable=int((DD["建模可用"] == "是").sum()),
               by_group=S["欄位數"].to_dict(), unmapped_plant_columns=unmapped,
               category_counts={c: X.drop_duplicates("date")[c].value_counts().sort_index().to_dict() for c in CATDESC},
               fut_shape=list(np.array(FUT).shape))
json.dump(summary, open(f"{OUT}/summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
print(json.dumps(summary, ensure_ascii=False, indent=1, default=str))
