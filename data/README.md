# Data

Raw datasets are **not** stored in this repository. Download them yourself and place them as shown.
`data/processed/nasa.csv` and `data/processed/calce.csv` (one row per discharge cycle, derived features only) are included,
so the modelling scripts run without the raw files.

## NASA PCoE Li-ion battery aging dataset (cells B0005, B0006, B0007, B0018)
- Download: https://phm-datasets.s3.amazonaws.com/NASA/5.+Battery+Data+Set.zip  (original page: https://c3.nasa.gov/dashlink/resources/133/)
- Unzip into `data/raw/nasa/`, then unzip each nested zip in `5. Battery Data Set/` in place (this creates `1. BatteryAgingARC-FY08Q4/B0005.mat`, ...).
- Cite: B. Saha and K. Goebel (2007), "Battery Data Set", NASA Prognostics Data Repository, NASA Ames Research Center.

## CALCE CS2 prismatic cells (CS2_33 ... CS2_38)
- Download from https://calce.umd.edu/data (CS2 section). Unzip each `CS2_xx.zip` into `data/raw/calce/CS2_xx/` (xlsx files inside).
- Please cite the CALCE articles listed on the data page for the cells you use.

## Expected layout
```
data/raw/nasa/5. Battery Data Set/1. BatteryAgingARC-FY08Q4/B0005.mat ...
data/raw/calce/CS2_33/.../*.xlsx ... CS2_38/
```
