# 補償出力的實證近似：儲能放電（或充電）時，被替代（或增加）的可調度出力在哪一區？
# 以台電 37331 機組 10 分鐘出力（2024-05～07、2026-04～06）計算各區可調度機組在傍晚 16–21 時的「上升量」占比。
# 只涵蓋台電自有機組（民營電廠不在 37331 內）；只是近似，不代表實際調度因果。
# 分區依電廠所在縣市與台電區域規則；通霄（苗栗）歸區未查到正式來源，北、中兩種都算。
import json, re, numpy as np, pandas as pd

FILES = {"2024-05～07": "data_raw/wayback/d006010_20241113022434_full.json", "2026-04～06": "data_raw/taipower_unit_10min_001.json"}
BASE = {"大潭": "N", "林口": "N", "協和": "N", "核一": "N", "核二": "N",
        "台中": "C", "明潭": "C", "大觀二": "C",
        "興達": "S", "大林": "S", "南部": "S", "核三": "S"}
THERMAL = ("燃煤", "燃氣", "燃油", "輕油")


def plant(name):
    for k in sorted(BASE.keys() | {"通霄"}, key=len, reverse=True):
        if name.startswith(k): return k
    return None


out = {}
for period, f in FILES.items():
    d = pd.DataFrame(json.load(open(f, encoding="utf-8-sig"))["records"]["NET_P"])
    d["MW"] = pd.to_numeric(d["NET_P"], errors="coerce"); d["t"] = pd.to_datetime(d["DATETIME"]); d["plant"] = d["UNIT_NAME"].map(plant)
    for incl_ph in (False, True):
        types = THERMAL + (("抽蓄發電",) if incl_ph else ())
        x = d[d.FUEL_TYPE.isin(types) & d.plant.notna()]
        for tx in ("C", "N"):
            reg = {**BASE, "通霄": tx}
            g = x.assign(r=x.plant.map(reg)).pivot_table(index="t", columns="r", values="MW", aggfunc="sum").resample("1h").mean()
            ramp = g.diff()
            ev = ramp[(ramp.index.hour >= 16) & (ramp.index.hour <= 21)].clip(lower=0).sum()      # 傍晚上升量
            md = (-ramp[(ramp.index.hour >= 8) & (ramp.index.hour <= 13)]).clip(lower=0).sum()     # 早上至中午下降量（太陽能上來時被擠下的出力）
            key = f"{period}|{'含抽蓄' if incl_ph else '僅火力'}|通霄歸{'中' if tx == 'C' else '北'}"
            out[key] = {"傍晚上升占比": (ev / ev.sum()).round(3).reindex(["N", "C", "S"]).fillna(0).to_dict(),
                        "中午下降占比": (md / md.sum()).round(3).reindex(["N", "C", "S"]).fillna(0).to_dict()}
json.dump(out, open("results/compensation_shares.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for k, v in out.items(): print(k, v)
