"""Loaders: raw NASA / CALCE files -> one row per complete discharge cycle (shared schema)."""
import glob, os
import numpy as np, pandas as pd
from scipy.io import loadmat

NASA_CELLS = {"B0005": "1. BatteryAgingARC-FY08Q4", "B0006": "1. BatteryAgingARC-FY08Q4",
              "B0007": "1. BatteryAgingARC-FY08Q4", "B0018": "1. BatteryAgingARC-FY08Q4"}

def _clean_capacity(df, win=11, tol=0.15):
    """Outlier removal: drop cycles whose capacity deviates >tol from a rolling median."""
    med = df["capacity"].rolling(win, center=True, min_periods=3).median()
    keep = (df["capacity"] - med).abs() / med <= tol
    return df[keep].reset_index(drop=True), int((~keep).sum())

def load_nasa_cell(root, name):
    path = os.path.join(root, NASA_CELLS[name], f"{name}.mat")
    cycles = loadmat(path, simplify_cells=True)[name]["cycle"]
    rows, last_chg, last_imp, k = [], {}, (np.nan, np.nan), 0
    for c in cycles:
        t, d = c["type"], c["data"]
        if t == "charge":
            v, tm, T = (np.asarray(d[x], float) for x in ("Voltage_measured", "Time", "Temperature_measured"))
            idx = int(np.argmax(v >= 4.19)) if (v >= 4.19).any() else len(v) - 1
            cc, tot = tm[idx] - tm[0], tm[-1] - tm[0]
            last_chg = dict(chg_cc=cc, chg_cv=tot - cc, chg_time=tot)
        elif t == "impedance":
            last_imp = (float(np.real(d["Re"])), float(np.real(d["Rct"])))
        elif t == "discharge":
            k += 1
            v, i, T, tm = (np.asarray(d[x], float) for x in ("Voltage_measured", "Current_measured", "Temperature_measured", "Time"))
            rows.append(dict(dataset="nasa", cell=name, cycle=k, capacity=float(d["Capacity"]),
                v_mean=v.mean(), v_std=v.std(), i_mean=abs(i.mean()), t_mean=T.mean(), t_max=T.max(),
                t_rise=T.max() - T[0], dur=tm[-1] - tm[0], re=last_imp[0], rct=last_imp[1], **last_chg))
    df = pd.DataFrame(rows)
    df[["re", "rct"]] = df[["re", "rct"]].ffill().bfill()      # impedance is measured only now and then
    df = df.dropna(subset=["chg_cc"]).reset_index(drop=True)    # need a preceding charge cycle
    df, n_out = _clean_capacity(df)
    df.attrs["outliers_removed"] = n_out
    return df

def load_calce_cell(interim_dir, cell, v_cut=2.85, v_full=4.19):
    df = pd.read_pickle(os.path.join(interim_dir, f"{cell}_raw.pkl"))
    df["Date_Time"] = pd.to_datetime(df["Date_Time"])
    order = df.groupby("file")["Date_Time"].min().sort_values().index
    df["fo"] = df["file"].map({f: i for i, f in enumerate(order)})
    df = df.sort_values(["fo", "Test_Time(s)"])
    rows, g_cycle, skipped = [], 0, 0
    for (fo, ci), g in df.groupby(["fo", "Cycle_Index"], sort=True):
        g_cycle += 1                                           # running (approximate) cycle counter
        I, V, tt = g["Current(A)"].values, g["Voltage(V)"].values, g["Test_Time(s)"].values
        dis, chg = I < -0.01, I > 0.01
        if dis.sum() < 20 or chg.sum() < 20 or V[dis][-1] > v_cut or V[chg].max() < v_full:
            skipped += 1; continue                             # incomplete (split across files)
        cc_mask = chg & (V < v_full)
        cc = tt[cc_mask][-1] - tt[cc_mask][0] if cc_mask.sum() > 1 else 0.0
        tot = tt[chg][-1] - tt[chg][0]
        ir = g["Internal_Resistance(Ohm)"].values; ir = ir[ir > 0]
        rows.append(dict(dataset="calce", cell=cell, cycle=g_cycle, capacity=np.trapezoid(np.abs(I[dis]), tt[dis]) / 3600.0,
            v_mean=V[dis].mean(), v_std=V[dis].std(), i_mean=abs(I[dis].mean()),
            dur=tt[dis][-1] - tt[dis][0], ir=ir.mean() if len(ir) else np.nan,
            chg_cc=cc, chg_cv=tot - cc, chg_time=tot))
    out = pd.DataFrame(rows)
    out, n_out = _clean_capacity(out, win=15, tol=0.04)      # tighter filter: removes first-cycle-after-rest dips
    out.attrs["outliers_removed"], out.attrs["incomplete_skipped"] = n_out, skipped
    return out

def add_soh_and_relative(df, n_ref=3):
    """SoH = capacity / initial capacity (median of first n_ref kept cycles of the SAME cell).
    rel_* = feature / its initial value, used for the cross-dataset feature set."""
    out = []
    for cell, g in df.groupby("cell", sort=False):
        g = g.sort_values("cycle").copy()
        q0 = g["capacity"].iloc[:n_ref].median()
        g["soh"] = g["capacity"] / q0
        for f in ["v_mean", "v_std", "chg_cc", "chg_cv", "chg_time"]:
            g[f"rel_{f}"] = g[f] / g[f].iloc[:n_ref].median()
        out.append(g)
    return pd.concat(out, ignore_index=True)


def truncate_at_eol(df, eol=0.70, win=15):
    """Keep each cell only up to its end of life (smoothed SoH first below `eol`)."""
    out = []
    for cell, g in df.groupby("cell", sort=False):
        sm = g["soh"].rolling(win, center=True, min_periods=3).median()
        below = np.where(sm.values < eol)[0]
        out.append(g.iloc[: below[0]] if len(below) else g)
    return pd.concat(out, ignore_index=True)
