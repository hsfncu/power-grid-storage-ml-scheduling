# 傳統「中午充、傍晚放」固定排程在最終測試期的表現（2026-12-07）。
# 只多評估一條基準（充 10:00–14:00、放 17:00–21:00，500 MW、4 h），不改任何模型、參數或既有結果。
# 同時重算 none／perfect／optimized fixed，與 final_v6_test_report 對照以確認計算一致。
# 用法：.venv/bin/python src/46_conventional_rule.py
import sys, json, numpy as np, pandas as pd
sys.argv = [sys.argv[0], "small", "core", "test"]
import importlib.util
spec = importlib.util.spec_from_file_location("e43", "src/43_decision_experiments.py"); e43 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e43)
Y, DIDX, T, cfg = e43.Y, e43.DIDX, e43.T, e43.MAIN
CONV = (10, 17, 4)
rows = []
for F in e43.FOLD:
    for d in F["vad"]:
        y = Y[DIDX[d]]
        if np.isnan(y).any():
            continue
        for end in ("N", "S"):
            r = e43.RIDX[end]
            dl_p, _ = e43.lp([y], [y], r, cfg)
            rows.append(dict(day=d, end=end,
                             none=e43.exc(y, np.zeros((2, T)), cfg["L"]),
                             perfect=e43.exc(y, dl_p, cfg["L"]),
                             fixed=e43.exc(y, e43.rule_delta(F["fixed"][("main", end)], r, cfg), cfg["L"]),
                             conventional=e43.exc(y, e43.rule_delta(CONV, r, cfg), cfg["L"]),
                             fixed_rule=str(F["fixed"][("main", end)])))
R = pd.DataFrame(rows)
R.to_csv("results/exp46_conventional_test_daily.csv.gz", index=False)
rng = np.random.default_rng(0)
def mbb(x, b=7, B=4000):
    n = len(x); k = int(np.ceil(n / b)); m = np.empty(B)
    for i in range(B):
        s = rng.integers(0, n - b + 1, k); m[i] = np.concatenate([x[j:j + b] for j in s])[:n].mean()
    return [round(float(v), 1) for v in np.percentile(m, [2.5, 97.5])]
out = {}
for end, g in R.groupby("end"):
    den = (g.none - g.perfect).sum()
    o = dict(days=len(g), fixed_rule=g.fixed_rule.iloc[0])
    for p in ("none", "perfect", "fixed", "conventional"):
        o[f"E_{p}"] = round(float(g[p].mean()), 1)
    for p in ("fixed", "conventional"):
        o[f"VC_{p}"] = round(float(100 * (g.none - g[p]).sum() / den), 1)
    x = (g.conventional - g.none).values
    o["conv_minus_none"] = round(float(x.mean()), 1); o["conv_minus_none_ci7"] = mbb(x)
    o["days_conv_worse_than_none"] = int((x > 1e-6).sum())
    out[end] = o
json.dump(out, open("results/exp46_conventional_test_summary.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps(out, indent=1, ensure_ascii=False))
