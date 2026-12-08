# 拆解北／南端排程相對不裝電池的超載變化，依走廊、依時段（最終測試期 150 天）：
# 常規排程（充 10–14、放 17–21）與最佳化固定排程（測試期凍結規則）。只讀既有快取，不改任何結果。
# 用法：.venv/bin/python src/46b_decompose.py  → results/exp46b_conventional_decompose.json
import sys, json, numpy as np
sys.argv = [sys.argv[0], "small", "core", "test"]
import importlib.util
spec = importlib.util.spec_from_file_location("e43", "src/43_decision_experiments.py"); e43 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e43)
Y, DIDX, T, cfg = e43.Y, e43.DIDX, e43.T, e43.MAIN
L = cfg["L"]
out = {}
for end in ("N", "S"):
    r = e43.RIDX[end]
    for pol in ("conventional", "fixed"):
        acc = np.zeros((2, T)); n = 0; rule = None
        for F in e43.FOLD:
            rule = (10, 17, 4) if pol == "conventional" else F["fixed"][("main", end)]
            dl = e43.rule_delta(rule, r, cfg)
            for d in F["vad"]:
                y = Y[DIDX[d]]
                if np.isnan(y).any():
                    continue
                acc += np.maximum(np.abs(y + dl) - L, 0) - np.maximum(np.abs(y) - L, 0); n += 1
        acc /= n
        out[f"{pol}|{end}"] = dict(days=n, rule=list(rule), delta_total=round(float(acc.sum()), 1),
                                   delta_by_corridor={"CN": round(float(acc[0].sum()), 1), "SC": round(float(acc[1].sum()), 1)},
                                   CN_by_hour=[round(float(v), 2) for v in acc[0]], SC_by_hour=[round(float(v), 2) for v in acc[1]])
    dl = e43.rule_delta((10, 17, 4), r, cfg)
    out[f"impact_per_MW|{end}"] = dict(discharge={"CN": round(float(dl[0, 17] / (cfg["P"] * cfg["RTE"])), 3), "SC": round(float(dl[1, 17] / (cfg["P"] * cfg["RTE"])), 3)},
                                       charge={"CN": round(float(dl[0, 10] / cfg["P"]), 3), "SC": round(float(dl[1, 10] / cfg["P"]), 3)})
json.dump(out, open("results/exp46b_conventional_decompose.json", "w"), indent=1)
