import sys; sys.path.insert(0, "src")
import pandas as pd
from loaders import *
NASA_ROOT = "data/raw/nasa/5. Battery Data Set"
INTERIM = "data/interim"
nasa = []
for c in NASA_CELLS:
    d = load_nasa_cell(NASA_ROOT, c); print(c, len(d), "cycles; outliers removed:", d.attrs["outliers_removed"]); nasa.append(d)
nasa = add_soh_and_relative(pd.concat(nasa, ignore_index=True)); nasa.to_csv("data/processed/nasa.csv", index=False)
calce = []
for c in ["CS2_33","CS2_34","CS2_35","CS2_36","CS2_37","CS2_38"]:
    d = load_calce_cell(INTERIM, c); print(c, len(d), "cycles; outliers:", d.attrs["outliers_removed"], "incomplete skipped:", d.attrs["incomplete_skipped"]); calce.append(d)
calce = truncate_at_eol(add_soh_and_relative(pd.concat(calce, ignore_index=True)))
# recompute SoH-relative features is unnecessary: truncation only removes late cycles
calce.to_csv("data/processed/calce.csv", index=False)
for n, d in [("NASA", nasa), ("CALCE", calce)]:
    print(n, d.shape); print(d.groupby("cell").agg(n=("soh","size"), q0=("capacity","first"), soh_min=("soh","min"), soh_last=("soh","last"), cycle_max=("cycle","max")).round(3))
