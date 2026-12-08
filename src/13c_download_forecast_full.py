# 下載「所有會影響發電量與用電量的氣象因子」的前一日預報（使用者 2026-12-01 指示）。Open-Meteo Previous Runs API，previous_day1。
# 11 個點：原 5 點＋負載中心與發電集中地。在 Ubuntu 執行，輸出 data_raw/weather_forecast/openmeteo_prevday1_full_<點>.csv
import json, time, os, urllib.request, pandas as pd
PTS = {"north": (25.00, 121.20), "central": (24.05, 120.45), "south": (22.95, 120.25), "east": (23.95, 121.60), "offshore_changhua": (24.10, 120.15),
       "taipei": (25.05, 121.55),            # 負載中心
       "yunlin": (23.75, 120.25), "chiayi": (23.40, 120.20), "pingtung": (22.55, 120.55),   # 太陽光電集中
       "miaoli_offshore": (24.65, 120.70), "taichung_port": (24.25, 120.50),                  # 風電（離岸／陸域）與台中火力
       "kaohsiung": (22.60, 120.30)}         # 南部負載與燃氣電廠
VARS = ["temperature_2m", "relative_humidity_2m", "dew_point_2m", "apparent_temperature", "precipitation", "rain", "pressure_msl", "surface_pressure",
        "cloud_cover", "wind_speed_10m", "wind_speed_80m", "wind_speed_120m", "wind_speed_180m", "wind_direction_10m", "wind_direction_80m",
        "wind_direction_120m", "wind_gusts_10m", "shortwave_radiation", "direct_radiation", "diffuse_radiation", "direct_normal_irradiance",
        "sunshine_duration", "cape", "et0_fao_evapotranspiration", "vapour_pressure_deficit", "weather_code"]
Q = ",".join(v + "_previous_day1" for v in VARS)
for n, (la, lo) in PTS.items():
    out = f"data_raw/weather_forecast/openmeteo_prevday1_full_{n}.csv"
    if os.path.exists(out): continue
    parts = []
    for s, e in [("2024-04-01", "2024-12-31"), ("2025-01-01", "2025-12-31"), ("2026-01-01", "2026-11-20")]:
        u = f"https://previous-runs-api.open-meteo.com/v1/forecast?latitude={la}&longitude={lo}&hourly={Q}&start_date={s}&end_date={e}&timezone=Asia%2FTaipei"
        for k in range(4):
            try: j = json.loads(urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "academic-research"}), timeout=300).read()); break
            except Exception as ex: err = ex; time.sleep(15)
        else: print("FAIL", n, s, err); continue
        parts.append(pd.DataFrame(j["hourly"])); time.sleep(3)
    d = pd.concat(parts); d.columns = [c.replace("_previous_day1", "") for c in d.columns]; d.to_csv(out, index=False)
    print(n, "saved", d.shape, "missing", round(float(d.drop(columns=["time"]).isna().mean().mean()), 3))
