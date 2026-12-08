# 補充公開資料：NASA POWER 逐時氣象（免金鑰）、Zenodo 7537890 台電 10 分鐘分區負載（CC-BY-4.0）
import json, time, urllib.request, urllib.parse, os
UA = {"User-Agent": "research-data-download (academic use)"}
def get(url, timeout=300):
    for k in range(3):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout).read()
        except Exception as e:
            err = e; time.sleep(3)
    raise err

os.makedirs("data_raw/weather", exist_ok=True); os.makedirs("data_raw/zenodo", exist_ok=True)
# 代表點：北（桃園沿海）、中（彰化）、南（台南／高雄）、東（花蓮）、離岸風場（彰化外海）
pts = {"north": (25.00, 121.20), "central": (24.05, 120.45), "south": (22.95, 120.25), "east": (23.95, 121.60), "offshore_changhua": (24.10, 120.15)}
for name, (lat, lon) in pts.items():
    for (s, e) in [("20250101", "20251231"), ("20260101", "20261120")]:
        u = ("https://power.larc.nasa.gov/api/temporal/hourly/point?parameters=ALLSKY_SFC_SW_DWN,WS50M,WS10M,T2M"
             f"&community=RE&longitude={lon}&latitude={lat}&start={s}&end={e}&format=CSV&time-standard=LST")
        b = get(u); fn = f"data_raw/weather/nasapower_{name}_{s}_{e}.csv"; open(fn, "wb").write(b); print(fn, len(b)); time.sleep(2)

for f in json.loads(get("https://zenodo.org/api/records/7537890"))["files"]:
    if f["key"].startswith("loadarea"):
        b = get(f["links"]["self"], timeout=600); open("data_raw/zenodo/" + f["key"], "wb").write(b); print(f["key"], len(b))
