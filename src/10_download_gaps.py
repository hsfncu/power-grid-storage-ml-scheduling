# 補資料缺口：電廠位置（8934）、再生能源場址（17141）、縣市太陽光電容量（16423）、再生能源裝置容量月資料（160061）、
# 辦公日曆（14718）、能源指標（8308）；NASA POWER 2017–2022（配合 Zenodo 分區負載）
import json, time, urllib.request, os
UA = {"User-Agent": "research-data-download (academic use)"}
def get(url, timeout=300):
    for k in range(3):
        try: return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout).read()
        except Exception as e: err = e; time.sleep(3)
    raise err
os.makedirs("data_raw/gaps", exist_ok=True); os.makedirs("data_raw/weather", exist_ok=True)
for ds in [8934, 17141, 16423, 160061, 14718, 8308]:
    try:
        r = json.loads(get(f"https://data.gov.tw/api/v2/rest/dataset/{ds}"))["result"]
        print("##", ds, r["title"])
        for k, dist in enumerate(r["distribution"]):
            u = dist["resourceDownloadUrl"]; desc = (dist.get("resourceDescription") or "")[:40]
            ext = (dist.get("resourceFormat") or "dat").lower()
            fn = f"data_raw/gaps/{ds}_{k:02d}.{ext}"
            try:
                b = get(u); open(fn, "wb").write(b); print("  ok", fn, len(b), desc)
            except Exception as e: print("  FAIL", u, e)
            time.sleep(0.5)
    except Exception as e: print("dataset FAIL", ds, e)
pts = {"north": (25.00, 121.20), "central": (24.05, 120.45), "south": (22.95, 120.25), "east": (23.95, 121.60), "offshore_changhua": (24.10, 120.15)}
for name, (lat, lon) in pts.items():
    for y in range(2017, 2025):
        fn = f"data_raw/weather/nasapower_{name}_{y}0101_{y}1231.csv"
        if os.path.exists(fn): continue
        u = ("https://power.larc.nasa.gov/api/temporal/hourly/point?parameters=ALLSKY_SFC_SW_DWN,WS50M,WS10M,T2M"
             f"&community=RE&longitude={lon}&latitude={lat}&start={y}0101&end={y}1231&format=CSV&time-standard=LST")
        b = get(u); open(fn, "wb").write(b); print(fn, len(b)); time.sleep(1.5)
