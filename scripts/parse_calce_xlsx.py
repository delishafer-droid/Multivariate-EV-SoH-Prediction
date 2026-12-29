import pandas as pd, glob, os, sys, time
COLS=['Test_Time(s)','Date_Time','Step_Index','Cycle_Index','Current(A)','Voltage(V)','Charge_Capacity(Ah)','Discharge_Capacity(Ah)','Internal_Resistance(Ohm)']
def read(f):
    x=pd.ExcelFile(f); dfs=[]
    for s in [s for s in x.sheet_names if s.lower().startswith('channel')]:
        d=x.parse(s); d=d[[c for c in COLS if c in d.columns]].copy(); d['file']=os.path.basename(f); dfs.append(d)
    return pd.concat(dfs)
if __name__=="__main__":
    os.makedirs("data/interim",exist_ok=True)
    for cell in sys.argv[1:]:
        t=time.time()
        fs=sorted(glob.glob(f"data/raw/calce/{cell}/**/*.xlsx",recursive=True))
        df=pd.concat([read(f) for f in fs],ignore_index=True)
        df.to_pickle(f"data/interim/{cell}_raw.pkl")
        print(cell,len(fs),df.shape,round(time.time()-t),"s",flush=True)
