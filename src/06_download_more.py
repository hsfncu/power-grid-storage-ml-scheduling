# 下載補充資料：電力交易平台公開市場資料（含儲能、輔助服務）、能源署各能源別月發電量與裝置容量、台電自建再生能源與風機資料
import json, time, os, hashlib, urllib.request
os.makedirs("data_raw/etp", exist_ok=True)
def get(url, path):
    for k in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (research data download)"})
            with urllib.request.urlopen(req, timeout=120) as r: b = r.read()
            open(path, "wb").write(b); return len(b)
        except Exception as e:
            err = e; time.sleep(2)
    print("FAIL", url, err); return -1

base = "https://etp.taipower.com.tw/web/public_download/market_data"
m = json.load(open("data_raw/etp/fileMetadata.json", encoding="utf-8"))
rows = []
for c in m["categories"]:
    for it in c["items"]:
        for f in it["files"]:
            fn = f'{c["key"]}_{it["key"]}_{f["year"]}.{f["ext"]}'
            n = get(f"{base}/{fn}", f"data_raw/etp/{fn}")
            rows.append((fn, c["cht"], it["cht"], n)); time.sleep(0.3)
for r in rows: print(*r, sep="\t")

others = {
    "moeaea_monthly_generation_by_source.csv": "https://www.moeaea.gov.tw/ECW//populace/opendata/wHandOpenData_File.ashx?set_id=171",
    "moeaea_monthly_RE_generation.csv": "https://www.moeaea.gov.tw/ECW/populace/opendata/wHandOpenData_File.ashx?set_id=48",
    "moeaea_annual_capacity.csv": "https://www.moeaea.gov.tw/ECW/populace/opendata/wHandOpenData_File.ashx?set_id=69",
    "taipower_own_RE_generation.csv": "https://service.taipower.com.tw/data/opendata/apply/file/d693001/001.csv",
    "taipower_wind_turbine_stats.csv": "https://service.taipower.com.tw/data/opendata/apply/file/d693004/001.csv",
}
for fn, u in others.items():
    print(fn, get(u, "data_raw/" + fn))
