# 救回網際網路檔案館截斷快照中完整的紀錄（以正規表示式逐筆擷取），合併所有潮流期間
import re,glob,json,pandas as pd
rows=[]; units=[]
pat_f=re.compile(r"\{\"FUEL_TYPE\":\"([^\"]*)\",\"UNIT_NAME\":\"([^\"]*)\",\"DATETIME\":\"([^\"]*)\",\"P\":\"([^\"]*)\"\}")
pat_u=re.compile(r"\{\"FUEL_TYPE\":\"([^\"]*)\",\"UNIT_NAME\":\"([^\"]*)\",\"DATETIME\":\"([^\"]*)\",\"NET_P\":\"([^\"]*)\"\}")
for fn in sorted(glob.glob("data_raw/wayback/*.json"))+["data_raw/taipower_region_flow_10min_001.json"]:
    t=open(fn,encoding="utf-8-sig",errors="ignore").read()
    if "FLOW_P" in t[:200]:
        r=pat_f.findall(t); rows+=r; print(fn.split("/")[-1],"flow records",len(r))
    elif "UNIT_NET_P" in t[:200] and "wayback" in fn:
        r=pat_u.findall(t); units+=r; print(fn.split("/")[-1],"unit records",len(r))
f=pd.DataFrame(rows,columns=["FUEL_TYPE","UNIT_NAME","DATETIME","P"]).drop_duplicates(["UNIT_NAME","DATETIME"])
f["P"]=pd.to_numeric(f.P,errors="coerce"); f["DATETIME"]=pd.to_datetime(f.DATETIME)
F=f.pivot_table(index="DATETIME",columns="UNIT_NAME",values="P").sort_index()
F.to_csv("results/flows_10min_all.csv")
m=F.resample("MS").count().iloc[:,0]; print("months with flow data:",[(str(k.date())[:7],int(v)) for k,v in m.items() if v>0])
u=pd.DataFrame(units,columns=["FUEL_TYPE","UNIT_NAME","DATETIME","NET_P"]).drop_duplicates(["FUEL_TYPE","UNIT_NAME","DATETIME"])
u["DATETIME"]=pd.to_datetime(u.DATETIME); u.to_csv("results/units_wayback_partial.csv",index=False)
print("unit partial: units",u.UNIT_NAME.nunique(),"range",u.DATETIME.min(),u.DATETIME.max())
print(u.groupby(u.DATETIME.dt.to_period("M")).UNIT_NAME.nunique())
